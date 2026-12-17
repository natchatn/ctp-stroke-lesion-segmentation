"""Generalized Dice math, masking, and shuffled trainer integration."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

import test_medsam2_weighted as fixtures
from test_swin_training import assert_same
from dwi_segmentation import engine, train as shared, train_gdl as gdl, train_weighted as weighted
from dwi_segmentation.loss import bce_dice_loss, make_valid_mask
from dwi_segmentation.loss_gdl import bce_gdl_loss
from dwi_segmentation.utils import load_checkpoint


class LossChecks(unittest.TestCase):
    def test_analytic_two_class_score_and_baseline_bce(self):
        probabilities = torch.tensor([[[[0.8, 0.1, 0.3, 0.2]]]])
        logits = probabilities.logit().requires_grad_()
        target = torch.tensor([[[[1.0, 0.0, 0.0, 0.0]]]])
        total, bce, dice = bce_gdl_loss(logits, target)
        # One lesion pixel and three background pixels give weights 1 and 1/9.
        expected = 1 - (2 * (0.8 + 2.4 / 9) + 1) / (2.4 + 5.6 / 9 + 1)
        torch.testing.assert_close(dice, torch.tensor(expected))
        self.assertTrue(torch.equal(bce, bce_dice_loss(logits, target)[1]))
        _, unsmoothed_bce, unsmoothed = bce_gdl_loss(logits, target, smooth=0)
        expected_unsmoothed = 1 - 2 * (0.8 + 2.4 / 9) / (2.4 + 5.6 / 9)
        torch.testing.assert_close(unsmoothed, torch.tensor(expected_unsmoothed))
        self.assertTrue(torch.equal(unsmoothed_bce, bce))
        total.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_padding_and_absent_classes_keep_valid_gradients(self):
        target = torch.tensor([[[[0., 0., 0.]]], [[[1., 1., 1.]]], [[[0., 1., 0.]]]])
        logits = torch.zeros_like(target)
        padded = F.pad(logits, (1, 2), value=100.0).requires_grad_()
        padded_target = F.pad(target, (1, 2), value=1.0)
        valid = make_valid_mask(padded, torch.tensor([[1, 2, 0, 0]] * 3))
        actual = bce_gdl_loss(padded, padded_target, valid)
        for masked, plain in zip(actual, bce_gdl_loss(logits, target)):
            torch.testing.assert_close(masked, plain)
        bce_gradient = torch.autograd.grad(actual[1], padded, retain_graph=True)[0]
        gradient = torch.autograd.grad(actual[0], padded)[0]
        torch.testing.assert_close(gradient[0], bce_gradient[0])
        self.assertEqual(int(gradient[~valid].count_nonzero()), 0)
        self.assertTrue(torch.isfinite(gradient).all())
        torch.testing.assert_close(bce_gdl_loss(logits[1:2], target[1:2])[2],
                                   bce_dice_loss(logits[1:2], target[1:2])[2])

    def test_unsmoothed_empty_slice_with_zero_predicted_mass_uses_only_bce(self):
        logits = torch.tensor([[[[-1000., -1000., 100.]]]], requires_grad=True)
        target = torch.tensor([[[[0., 0., 1.]]]])
        valid = make_valid_mask(logits, torch.tensor([[0, 1, 0, 0]]))
        total, bce, dice = bce_gdl_loss(logits, target, valid, smooth=0)
        self.assertEqual(dice.item(), 0.)
        self.assertTrue(torch.equal(total, bce))
        gradient = torch.autograd.grad(total, logits, retain_graph=True)[0]
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertTrue(torch.equal(gradient, torch.autograd.grad(bce, logits)[0]))


class TrainerChecks(unittest.TestCase):
    setUp = fixtures.TrainerChecks.setUp
    tearDown = fixtures.TrainerChecks.tearDown

    def run_gdl(self, name, epochs, *, resume=False, context=False, smoothing=None):
        config = self.configs["medsam2_dwi_25d.json" if context else "medsam2_dwi_shuffled.json"]
        options = {} if smoothing is None else {"smoothing": smoothing}
        with (patch.object(weighted, "MedSAM2SliceModel", fixtures.TinyAdapter),
              patch.object(weighted, "MedSAM2ContextModel", fixtures.TinyContext),
              redirect_stdout(io.StringIO())):
            gdl.run_training(self.root, config, self.root / name, torch.device("cpu"), epochs, resume,
                               medsam2_repo=self.repo, **options)
        return load_checkpoint(self.root / name / "last.pt")

    def test_objective_used_in_train_validation_and_recorded_for_resume(self):
        original_loss, original_save = engine.bce_dice_loss, shared.save_checkpoint
        full = self.run_gdl("full", 2)
        with patch.object(shared, "validate_patients", side_effect=RuntimeError("validation interrupted")):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.run_gdl("resumed", 1)
        self.assertEqual(load_checkpoint(self.root / "resumed/last.pt")["status"], "validation_pending")
        with patch.object(gdl, "bce_gdl_loss", wraps=bce_gdl_loss) as loss:
            resumed = self.run_gdl("resumed", 2, resume=True)
        self.assertEqual(loss.call_count, 6)  # Two batches per split, including pending validation.
        for key in ("model_state", "optimizer_state", "callback_state"):
            assert_same(self, full[key], resumed[key])
        self.assertEqual(resumed["settings"]["loss"]["name"], gdl.LOSS_NAME)
        self.assertEqual(resumed["settings"]["gdl"], gdl.GDL_SETTINGS)
        self.assertIn("loss_gdl.py", resumed["source_code_hashes"])
        config = json.loads((self.root / "resumed/run_config.json").read_text(encoding="utf-8"))
        self.assertEqual(config["settings"], resumed["settings"])
        self.assertEqual(load_checkpoint(self.root / "resumed/best.pt")["settings"], resumed["settings"])
        self.assertIs(engine.bce_dice_loss, original_loss)
        self.assertIs(shared.save_checkpoint, original_save)

    def test_context_uses_central_targets_and_rejects_weighted_bce_config(self):
        state = self.run_gdl("context", 1, context=True)
        self.assertEqual(state["settings"]["architecture"], "MedSAM2ContextModel")
        self.assertEqual(state["settings"]["loss"]["name"], gdl.LOSS_NAME)
        with self.assertRaisesRegex(ValueError, "unweighted BCE"):
            gdl.load_training_config(self.config)

    def test_cannot_resume_a_weighted_bce_run_as_gdl(self):
        fixtures.TrainerChecks.run_training(self, "weighted")
        checkpoint = self.root / "weighted/last.pt"
        before = checkpoint.read_bytes()
        with self.assertRaisesRegex(ValueError, "requires a BCE \\+ GDL checkpoint"):
            self.run_gdl("weighted", 2, resume=True)
        self.assertEqual(checkpoint.read_bytes(), before)

    def test_smoothing_switch_records_choice_and_rejects_changed_smoothing_on_resume(self):
        original = self.run_gdl("smooth", 1)
        unsmoothed = self.run_gdl("unsmoothed", 1, smoothing=0)
        self.assertEqual(unsmoothed["settings"]["gdl"]["smooth"], 0.)
        self.assertEqual(unsmoothed["source_code_hashes"], original["source_code_hashes"])
        self.assertEqual(original["settings"]["gdl"]["smooth"], 1.)
        checkpoint = self.root / "unsmoothed/last.pt"
        before = checkpoint.read_bytes()
        with self.assertRaisesRegex(ValueError, "Resume settings"):
            self.run_gdl("unsmoothed", 2, resume=True, smoothing=1)
        self.assertEqual(checkpoint.read_bytes(), before)
        self.assertEqual(self.run_gdl("unsmoothed", 2, resume=True, smoothing=0)["epoch"], 2)
        continued = self.run_gdl("smooth", 2, resume=True, smoothing=1)
        self.assertEqual(continued["epoch"], 2)
        self.assertEqual(continued["source_code_hashes"], original["source_code_hashes"])


if __name__ == "__main__":
    unittest.main()
