"""Class-specific loss gradients, baseline equivalence, and isolated resumable runs."""

import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dwi_segmentation import engine, train as original, train_25d as context, train_shuffled as shuffled
from dwi_segmentation import train_weighted as trainer
from dwi_segmentation.loss import bce_dice_loss as baseline_loss, make_valid_mask
from dwi_segmentation.loss_weighted import bce_dice_loss, class_weight_settings
from dwi_segmentation.medsam2 import MODEL_CONFIG
from dwi_segmentation.utils import load_checkpoint
from test_medsam2_training import TinyAdapter
from test_medsam2_25d import TinyContext
import test_swin_training as fixtures


PROJECT = Path(__file__).resolve().parents[1]


class LossChecks(unittest.TestCase):
    def test_matches_independent_pos_weight_bce_values_and_gradients_with_per_image_reduction(self):
        torch.manual_seed(7)
        logits = torch.randn(3, 1, 4, 6, requires_grad=True)
        target = (torch.rand_like(logits) > 0.75).float()
        target[2] = 0
        valid = torch.zeros_like(target, dtype=torch.bool)
        valid[0, :, :2, :3] = True
        valid[1, :, :3, :5] = True
        valid[2] = True
        total, bce, dice = bce_dice_loss(logits, target, valid, lesion_weight=5, empty_target_dice="skip")
        pixels = F.binary_cross_entropy_with_logits(logits, target, pos_weight=torch.tensor(5.), reduction="none")
        expected_bce = ((pixels * valid).flatten(1).sum(1) / valid.flatten(1).sum(1)).mean()
        _, _, expected_dice = baseline_loss(logits, target, valid, empty_target_dice="skip")
        torch.testing.assert_close(bce, expected_bce)
        torch.testing.assert_close(total, expected_bce + expected_dice)
        self.assertTrue(torch.equal(dice, expected_dice))
        actual_grad = torch.autograd.grad(total, logits, retain_graph=True)[0]
        expected_grad = torch.autograd.grad(expected_bce + expected_dice, logits)[0]
        torch.testing.assert_close(actual_grad, expected_grad)
        self.assertEqual(int(actual_grad[~valid].count_nonzero()), 0)

    def test_only_positive_bce_gradients_are_scaled_and_dice_is_unchanged(self):
        logits = torch.tensor([[[[-2., 2., 0., -1.]]]], requires_grad=True)
        target = torch.tensor([[[[1., 0., 1., 0.]]]])
        _, plain, plain_dice = baseline_loss(logits, target)
        _, weighted, weighted_dice = bce_dice_loss(logits, target, lesion_weight=10)
        plain_grad = torch.autograd.grad(plain, logits, retain_graph=True)[0]
        weighted_grad = torch.autograd.grad(weighted, logits)[0]
        torch.testing.assert_close(weighted_grad[target == 1], 10 * plain_grad[target == 1])
        torch.testing.assert_close(weighted_grad[target == 0], plain_grad[target == 0], rtol=0, atol=0)
        self.assertTrue(torch.equal(plain_dice, weighted_dice))

    def test_weight_one_matches_baseline_bit_for_bit_including_gradients(self):
        for mode in ("include", "skip"):
            logits = torch.linspace(-100, 100, 24).reshape(2, 1, 3, 4).requires_grad_()
            target = torch.zeros_like(logits)
            target[0, 0, 0, 0] = 1
            old = baseline_loss(logits, target, empty_target_dice=mode)
            new = bce_dice_loss(logits, target, lesion_weight=1, empty_target_dice=mode)
            for a, b in zip(old, new):
                self.assertTrue(torch.equal(a, b))
            a = torch.autograd.grad(old[0], logits, retain_graph=True)[0]
            b = torch.autograd.grad(new[0], logits)[0]
            self.assertTrue(torch.equal(a, b))

    def test_padding_does_not_change_weighted_loss_and_has_zero_gradient(self):
        logits = torch.zeros(1, 1, 3, 5)
        target = torch.zeros_like(logits)
        target[0, 0, 1, 2] = 1
        padded = F.pad(logits, (1, 2, 2, 1), value=100).requires_grad_()
        padded_target = F.pad(target, (1, 2, 2, 1), value=1)
        valid = make_valid_mask(padded, torch.tensor([[1, 2, 2, 1]]))
        actual = bce_dice_loss(padded, padded_target, valid, lesion_weight=5)
        expected = bce_dice_loss(logits, target, lesion_weight=5)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b)
        actual[0].backward()
        self.assertEqual(int(padded.grad[~valid].count_nonzero()), 0)

    def test_empty_targets_retain_bce_and_the_selected_dice_policy(self):
        for mode in ("include", "skip"):
            logits = torch.full((2, 1, 4, 5), -3., requires_grad=True)
            target = torch.zeros_like(logits)
            old = baseline_loss(logits, target, empty_target_dice=mode)
            new = bce_dice_loss(logits, target, empty_target_dice=mode, lesion_weight=10)
            for a, b in zip(old, new):
                self.assertTrue(torch.equal(a, b))
            grad = torch.autograd.grad(new[0], logits)[0]
            self.assertTrue((grad > 0).all())
            if mode == "skip":
                self.assertEqual(float(new[2].detach()), 0.)

    def test_stability_for_extreme_logits_and_half_precision_targets(self):
        logits = torch.tensor([[[[-1000., 1000.]]]], requires_grad=True)
        total, _, _ = bce_dice_loss(logits, torch.tensor([[[[1., 0.]]]]), lesion_weight=10)
        total.backward()
        self.assertTrue(torch.isfinite(total) and torch.isfinite(logits.grad).all())
        self.assertLess(float(logits.grad[0, 0, 0, 0]), 0)
        self.assertGreater(float(logits.grad[0, 0, 0, 1]), 0)
        large_logits = torch.zeros(1, 1, 512, 512)
        target = torch.zeros_like(large_logits, dtype=torch.float16)
        target[:, :, :10, :10] = 1
        _, actual, _ = bce_dice_loss(large_logits, target, lesion_weight=5)
        expected = F.binary_cross_entropy_with_logits(large_logits, target.float(), pos_weight=torch.tensor(5.))
        torch.testing.assert_close(actual, expected)

    def test_policy_validation_and_disabled_effective_weight(self):
        self.assertEqual(class_weight_settings(), {"enabled": False, "lesion_weight": 1.})
        self.assertEqual(class_weight_settings({"enabled": False, "lesion_weight": 10}),
                         {"enabled": False, "lesion_weight": 1.})
        for value in (True, False, 0, -1, 0.5, float("nan"), float("inf"), 1e100, "5"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                class_weight_settings({"enabled": True, "lesion_weight": value})
        for value in ({}, {"enabled": 1, "lesion_weight": 5}, {"enabled": True, "weight": 5},
                      {"enabled": True, "lesion_weight": 5, "unexpected": True}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                class_weight_settings(value)


class TrainerChecks(unittest.TestCase):
    def setUp(self):
        fixtures.SyntheticTrainingChecks.setUp(self)
        self.configs = {}
        for name in ("medsam2_dwi_shuffled.json", "medsam2_dwi_shuffled_weighted.json",
                     "medsam2_dwi_25d.json", "medsam2_dwi_25d_weighted.json"):
            self.configs[name] = self.root / "configs" / name
            self.configs[name].write_text((PROJECT / "configs" / name).read_text(encoding="utf-8"), encoding="utf-8")
        self.config = self.configs["medsam2_dwi_shuffled_weighted.json"]
        self.repo = self.root / "upstream"
        yaml = self.repo / "sam2" / MODEL_CONFIG
        yaml.parent.mkdir(parents=True)
        yaml.write_text("synthetic upstream config\n", encoding="utf-8")

    def tearDown(self):
        fixtures.SyntheticTrainingChecks.tearDown(self)

    def run_training(self, name, epochs=1, *, config=None, **kwargs):
        with (patch.object(trainer, "MedSAM2SliceModel", TinyAdapter),
              patch.object(trainer, "MedSAM2ContextModel", TinyContext),
              contextlib.redirect_stdout(io.StringIO())):
            trainer.run_training(self.root, config or self.config, self.root / name, torch.device("cpu"),
                                 epochs, medsam2_repo=self.repo, **kwargs)
        return load_checkpoint(self.root / name / "last.pt")

    def legacy(self, name, epochs=1, *, is_context=False, resume=False):
        entry = context if is_context else shuffled
        config = self.configs["medsam2_dwi_25d.json" if is_context else "medsam2_dwi_shuffled.json"]
        owner, attribute, model = ((context, "MedSAM2ContextModel", TinyContext) if is_context
                                   else (original, "MedSAM2SliceModel", TinyAdapter))
        with patch.object(owner, attribute, model), contextlib.redirect_stdout(io.StringIO()):
            entry.run_training(self.root, config, self.root / name, torch.device("cpu"), epochs,
                               resume=resume, medsam2_repo=self.repo)
        return load_checkpoint(self.root / name / "last.pt")

    def assert_training_equal(self, a, b):
        for key in ("model_state", "optimizer_state", "rng_state", "callback_state"):
            fixtures.assert_same(self, a[key], b[key])
        for x, y in zip(a["history"], b["history"]):
            for section in ("training", "validation"):
                for key, value in x[section].items():
                    if key != "elapsed_seconds":
                        self.assertEqual(value, y[section][key], (section, key))

    def test_weighted_training_and_validation_use_the_policy_and_save_it(self):
        observed_splits = []
        original_init = trainer.NativeDwiSliceDataset.__init__

        def record(dataset, *args, **kwargs):
            observed_splits.append(kwargs.get("split", "train"))
            return original_init(dataset, *args, **kwargs)

        with (patch.object(trainer.NativeDwiSliceDataset, "__init__", record),
              patch.object(trainer, "bce_dice_loss", wraps=bce_dice_loss) as loss):
            state = self.run_training("weighted")
        self.assertEqual(observed_splits, ["train", "validation"])
        self.assertEqual(len(loss.call_args_list), 4)  # Two training and two validation batches.
        self.assertTrue(all(call.kwargs["lesion_weight"] == 5 for call in loss.call_args_list))
        self.assertEqual(state["settings"]["class_weight"], {"enabled": True, "lesion_weight": 5.})
        self.assertEqual(state["settings"]["data_order"], shuffled.DATA_ORDER)
        self.assertEqual(state["settings"]["batch_size"], 16)
        self.assertEqual(state["settings"]["loss"]["aggregation"], "mean_per_image")
        for filename in ("loss_weighted.py", "train_weighted.py", "train_shuffled.py"):
            self.assertIn(filename, state["source_code_hashes"])
            self.assertTrue((self.root / "weighted/code_snapshot" / filename).is_file())
        for relative in ("run_config.json", "config_snapshot/effective_training_config.json"):
            saved = json.loads((self.root / "weighted" / relative).read_text())
            self.assertEqual(saved.get("settings", saved)["class_weight"], state["settings"]["class_weight"])

    def test_unweighted_and_unity_weight_match_existing_2d_and_25d_training_exactly(self):
        for is_context in (False, True):
            old = self.legacy(f"old_{is_context}", is_context=is_context)
            config = self.configs["medsam2_dwi_25d_weighted.json"] if is_context else self.config
            for mode, override in (("off", {"enabled": False, "lesion_weight": 5}),
                                   ("one", {"enabled": True, "lesion_weight": 1})):
                new = self.run_training(f"new_{is_context}_{mode}", config=config, class_weight=override)
                self.assert_training_equal(old, new)
            plain_config = self.configs["medsam2_dwi_25d.json" if is_context else "medsam2_dwi_shuffled.json"]
            self.assertFalse(trainer.load_training_config(plain_config)["class_weight"]["enabled"])

    def test_resume_and_pending_validation_match_uninterrupted_weighted_training(self):
        for label, config in (("2d", self.config), ("25d", self.configs["medsam2_dwi_25d_weighted.json"])):
            full = self.run_training(label + "full", 2, config=config)
            self.run_training(label + "split", config=config)
            resumed = self.run_training(label + "split", 2, config=config, resume=True)
            with patch.object(original, "validate_patients", side_effect=RuntimeError("validation interrupted")):
                with self.assertRaisesRegex(RuntimeError, "validation interrupted"):
                    self.run_training(label + "pending", config=config)
            self.assertEqual(load_checkpoint(self.root / (label + "pending/last.pt"))["status"], "validation_pending")
            recovered = self.run_training(label + "pending", 2, config=config, resume=True)
            self.assert_training_equal(full, resumed)
            self.assert_training_equal(full, recovered)

    def test_resume_rejects_changed_loss_batch_architecture_or_source_without_overwriting(self):
        state = self.run_training("run")
        checkpoint = self.root / "run/last.pt"
        before = checkpoint.read_bytes()
        for options in ({"class_weight": {"enabled": True, "lesion_weight": 2}},
                        {"class_weight": {"enabled": False, "lesion_weight": 1}},
                        {"batch_size": 8}, {"config": self.configs["medsam2_dwi_25d_weighted.json"]}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "Resume settings"):
                self.run_training("run", 2, resume=True, **options)
            self.assertEqual(checkpoint.read_bytes(), before)
        changed = copy.deepcopy(state)
        changed["source_code_hashes"]["loss_weighted.py"] = "changed"
        with patch.object(original, "load_checkpoint", return_value=changed):
            with self.assertRaisesRegex(ValueError, "Resume settings"):
                self.run_training("run", 2, resume=True)
        self.assertEqual(checkpoint.read_bytes(), before)
        with self.assertRaises(FileExistsError):
            self.run_training("run")

    def test_cli_weight_override_is_recorded_and_required_on_resume(self):
        override = {"enabled": True, "lesion_weight": 2.}
        state = self.run_training("override", class_weight=override)
        self.assertEqual(state["settings"]["class_weight"], override)
        with self.assertRaisesRegex(ValueError, "Resume settings"):
            self.run_training("override", 2, resume=True)
        state = self.run_training("override", 2, resume=True, class_weight=override)
        self.assertEqual(state["epoch"], 2)

    def test_scoped_bindings_restore_after_success_and_failure_and_legacy_resume_still_works(self):
        def bindings():
            return (original.load_training_config, original.NativeDwiSliceDataset, original.MedSAM2SliceModel,
                    original.train_one_epoch, original.TRAINING_SOURCES, engine.bce_dice_loss,
                    engine.make_valid_mask, engine.make_training_loader)

        before = bindings()
        expected = self.legacy("legacyfull", 2)
        self.legacy("legacy")
        saved_bytes = (self.root / "legacy/last.pt").read_bytes()
        self.run_training("weighted")
        self.assertEqual(bindings(), before)
        with patch.object(TinyContext, "forward", side_effect=RuntimeError("forward interrupted")):
            with self.assertRaisesRegex(RuntimeError, "forward interrupted"):
                self.run_training("failed", config=self.configs["medsam2_dwi_25d_weighted.json"])
        self.assertEqual(bindings(), before)
        self.assertEqual((self.root / "legacy/last.pt").read_bytes(), saved_bytes)
        self.assert_training_equal(expected, self.legacy("legacy", 2, resume=True))
        with self.assertRaisesRegex(ValueError, "Resume settings"):
            self.run_training("legacy", 3, resume=True, class_weight={"enabled": False, "lesion_weight": 1})

    def test_real_dataset_batch_check_with_tiny_models_does_not_write_an_experiment(self):
        for config in (self.config, self.configs["medsam2_dwi_25d_weighted.json"]):
            with (patch.object(trainer, "MedSAM2SliceModel", TinyAdapter),
                  patch.object(trainer, "MedSAM2ContextModel", TinyContext)):
                report = trainer.check_batch(self.root, config, torch.device("cpu"), batch_size=2)
            self.assertEqual(report["status"], "PASS")
            self.assertGreater(report["bce"], report["unweighted_bce"])
            self.assertTrue(report["finite_gradients_and_updated_weights"])
            self.assertFalse(report["experiment_files_written"])
        self.assertEqual(list(self.root.rglob("*.pt")), [])

    def test_invalid_loss_or_input_protocol_fails_before_a_run_is_created(self):
        original_config = json.loads(self.config.read_text())
        for changes in ({"class_weight": {"enabled": True, "lesion_weight": 0}},
                        {"data_order": "patient_then_slice"}, {"patient_window": 4},
                        {"architecture": "SwinUnet2D"}):
            self.config.write_text(json.dumps({**original_config, **changes}))
            with self.assertRaises(ValueError):
                self.run_training("bad")
            self.assertFalse((self.root / "bad").exists())


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
