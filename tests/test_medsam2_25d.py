"""Adjacent-slice inputs, central targets, exact resume and real-adapter parity."""

import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dwi_segmentation import engine, train as ordered, train_shuffled as shuffled, train_25d as trainer
from dwi_segmentation.dataset import NativeDwiSliceDataset, normalize_dwi_slice
from dwi_segmentation.loss import bce_dice_loss, make_valid_mask
from dwi_segmentation.medsam2 import MedSAM2SliceModel, default_repo
from test_medsam2_training import synthetic_medsam_repo
from dwi_segmentation.medsam2_25d import (
    ARCHITECTURE, MedSAM2ContextDataset, MedSAM2ContextModel, context_settings,
    make_center_valid_mask, dataset_for_settings, build_model_for_settings,
)
from dwi_segmentation.spatial import letterbox_pair
from dwi_segmentation.utils import load_checkpoint
from test_medsam2_training import TinyAdapter
import test_swin_training as fixtures


PROJECT = Path(__file__).resolve().parents[1]


class TinyContext(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.dropout = nn.Dropout2d(0.2)
        self.head = nn.Conv2d(3, 1, 1)

    def forward(self, image):
        return self.head(self.dropout(image))

    def parameter_counts(self):
        return {"total": 4, "trainable": 4}


class ContextChecks(unittest.TestCase):
    def setUp(self):
        fixtures.SyntheticTrainingChecks.setUp(self)

    def tearDown(self):
        fixtures.SyntheticTrainingChecks.tearDown(self)

    def test_each_channel_matches_actual_neighbor_and_central_target_is_unchanged(self):
        for split in ("train", "validation"):
            base = NativeDwiSliceDataset(self.root, split=split, spatial="letterbox_512_v1")
            context = MedSAM2ContextDataset(self.root, split=split)
            self.assertEqual(context.slice_index, base.slice_index)
            for i, (subject, z) in enumerate(base.slice_index):
                item, original = context[i], base[i]
                self.assertEqual(item["image"].shape, (3, 512, 512))
                self.assertEqual(item["target"].shape, (1, 512, 512))
                for key in original:
                    if key == "image":
                        torch.testing.assert_close(item["image"][1:2], original[key], rtol=0, atol=0)
                    elif isinstance(original[key], torch.Tensor):
                        torch.testing.assert_close(item[key], original[key], rtol=0, atol=0)
                    else:
                        self.assertEqual(item[key], original[key])
                for channel, neighbor in enumerate(item["context_slice_ids"].tolist()):
                    expected = base[base.slice_index.index((subject, neighbor))]["image"][0]
                    torch.testing.assert_close(item["image"][channel], expected, rtol=0, atol=0)
                expected_ids = [0, 0, 1] if z == 0 else [0, 1, 1]
                self.assertEqual(item["context_slice_ids"].tolist(), expected_ids)
                self.assertEqual(context.ras_slice_steps_mm[subject], 2.0)
                self.assertEqual(item["context_offsets_mm"].tolist(), [0., 0., 2.] if z == 0 else [-2., 0., 0.])

    def test_selected_index_gaps_do_not_change_actual_neighbor_and_neighbor_labels_are_unused(self):
        path = self.root / "configs/dwi_native_training_slices_seed42.json"
        index = json.loads(path.read_text())
        subject = index["training_subject_ids"][0]
        index["slice_ids_by_subject"][subject] = [0]
        index["total_selected_slices"] = 3
        path.write_text(json.dumps(index))
        context = MedSAM2ContextDataset(self.root, split="train")
        self.assertNotIn((subject, 1), context.slice_index)
        before = context[0]
        dwi, reference, limits = context._get_volume(subject)
        copied_reference = reference.copy()
        copied_reference[:, :, 1] = 1
        with patch.object(context, "_get_volume", return_value=(dwi, copied_reference, limits)):
            after = context[0]
        torch.testing.assert_close(before["image"], after["image"], rtol=0, atol=0)
        torch.testing.assert_close(before["target"], after["target"], rtol=0, atol=0)
        expected, _, _ = letterbox_pair(normalize_dwi_slice(dwi[:, :, 1].T, limits), np.zeros(dwi.shape[:2][::-1], dtype=np.uint8))
        torch.testing.assert_close(before["image"][2:3], expected, rtol=0, atol=0)
        self.assertFalse(torch.equal(before["image"][1], before["image"][2]))

    def test_spatial_policy_augmentation_and_context_changes_are_rejected(self):
        for options in ({"spatial": None}, {"augmentation": "intensity_v1"},
                        {"normalization": "brain_mask_v1"}, {"contrast": "smooth_v1"},
                        {"context_input": {**context_settings(), "boundary": "cross_patient"}}):
            with self.assertRaises(ValueError):
                MedSAM2ContextDataset(self.root, **options)

    def test_neighbor_resize_matches_the_reviewed_baseline_image_transform(self):
        context = MedSAM2ContextDataset(self.root, split="train")
        values = np.linspace(0.01, 0.99, 512 * 595 * 2, dtype=np.float32).reshape(512, 595, 2)
        reference = np.zeros_like(values, dtype=np.uint8)
        reference[260:266, 280:285, 0] = 1
        with patch.object(context, "_get_volume", return_value=(values, reference, (0.0, 1.0))):
            item = context[0]
        for channel, z in enumerate((0, 0, 1)):
            expected, target, _ = letterbox_pair(values[:, :, z].T, reference[:, :, z].T)
            torch.testing.assert_close(item["image"][channel:channel + 1], expected, rtol=0, atol=0)
            if channel == 1:
                torch.testing.assert_close(item["target"], target, rtol=0, atol=0)

    def test_valid_loss_area_has_one_channel_and_ordinary_loss_behavior_is_preserved(self):
        image = torch.rand(2, 3, 12, 16)
        padding = torch.tensor([[1, 2, 3, 1], [0, 1, 0, 2]])
        mask = make_center_valid_mask(image, padding)
        self.assertEqual(mask.shape, (2, 1, 12, 16))
        self.assertTrue(torch.equal(mask, make_valid_mask(image[:, 1:2], padding)))
        with self.assertRaises(ValueError):
            make_valid_mask(image, padding)


class TrainerChecks(unittest.TestCase):
    def setUp(self):
        fixtures.SyntheticTrainingChecks.setUp(self)
        self.repo = synthetic_medsam_repo(self.root)
        self.config = self.root / "configs/medsam2_dwi_25d.json"
        self.config.write_text((PROJECT / "configs/medsam2_dwi_25d.json").read_text(), encoding="utf-8")
        self.baseline = self.root / "configs/medsam2_dwi_shuffled.json"
        self.baseline.write_text((PROJECT / "configs/medsam2_dwi_shuffled.json").read_text(), encoding="utf-8")

    def tearDown(self):
        fixtures.SyntheticTrainingChecks.tearDown(self)

    def run_training(self, name, epochs, **kwargs):
        with patch.object(trainer, "MedSAM2ContextModel", TinyContext), contextlib.redirect_stdout(io.StringIO()):
            trainer.run_training(self.root, self.config, self.root / name, torch.device("cpu"),
                                 epochs, medsam2_repo=self.repo, **kwargs)
        return load_checkpoint(self.root / name / "last.pt")

    def test_real_trainer_records_context_and_both_train_and_validation_use_three_channels(self):
        shapes = []
        original = TinyContext.forward

        def record(model, image):
            shapes.append(tuple(image.shape))
            return original(model, image)

        with patch.object(TinyContext, "forward", record):
            state = self.run_training("context", 1)
        self.assertTrue(shapes)
        self.assertTrue(all(shape[1:] == (3, 512, 512) for shape in shapes))
        self.assertEqual(state["settings"]["architecture"], ARCHITECTURE)
        self.assertEqual(state["settings"]["context_input"], context_settings())
        self.assertEqual(state["history"][0]["training"]["slices"], 4)
        self.assertEqual(state["history"][0]["validation"]["slices"], 4)
        self.assertEqual(state["history"][0]["training"]["optimizer_updates"], 2)
        for filename in ("medsam2_25d.py", "train_25d.py", "train_shuffled.py"):
            self.assertIn(filename, state["source_code_hashes"])
            self.assertTrue((self.root / "context/code_snapshot" / filename).is_file())

    def test_resume_and_pending_validation_match_full_training_weights_optimizer_rng_callbacks(self):
        full = self.run_training("full", 2)
        self.run_training("split", 1)
        resumed = self.run_training("split", 2, resume=True)
        with patch.object(ordered, "validate_patients", side_effect=RuntimeError("validation interrupted")):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.run_training("pending", 1)
        self.assertEqual(load_checkpoint(self.root / "pending/last.pt")["status"], "validation_pending")
        recovered = self.run_training("pending", 2, resume=True)
        for result in (resumed, recovered):
            for key in ("model_state", "optimizer_state", "rng_state", "callback_state"):
                fixtures.assert_same(self, full[key], result[key])

    def test_protocol_batch_and_source_changes_cannot_resume_or_overwrite_an_existing_run(self):
        state = self.run_training("context", 1)
        checkpoint = self.root / "context/last.pt"
        before = checkpoint.read_bytes()
        with self.assertRaisesRegex(ValueError, "Resume settings"):
            self.run_training("context", 2, resume=True, batch_size=8)
        with patch.object(ordered, "MedSAM2SliceModel", TinyAdapter), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "Resume settings"):
                shuffled.run_training(self.root, self.baseline, self.root / "context", torch.device("cpu"), 2, True)
        changed = copy.deepcopy(state)
        changed["source_code_hashes"]["medsam2_25d.py"] = "changed"
        with patch.object(ordered, "load_checkpoint", return_value=changed):
            with self.assertRaisesRegex(ValueError, "Resume settings"):
                self.run_training("context", 2, resume=True)
        self.assertEqual(checkpoint.read_bytes(), before)
        with self.assertRaises(FileExistsError):
            self.run_training("context", 1)

    def test_scoped_adapters_restore_even_after_forward_failure(self):
        def globals_now():
            return (ordered.load_training_config, ordered.NativeDwiSliceDataset, ordered.MedSAM2SliceModel,
                    ordered.train_one_epoch, ordered.TRAINING_SOURCES, engine.make_valid_mask, engine.make_training_loader)
        before = globals_now()
        self.run_training("good", 1)
        self.assertEqual(before, globals_now())
        with patch.object(TinyContext, "forward", side_effect=RuntimeError("forward interrupted")):
            with self.assertRaisesRegex(RuntimeError, "forward interrupted"):
                self.run_training("bad", 1)
        self.assertEqual(before, globals_now())

    def test_bad_context_and_changed_baseline_protocol_are_rejected(self):
        original = json.loads(self.config.read_text())
        for key, value in (("context_input", {**context_settings(), "slice_offsets": [-2, 0, 2]}),
                           ("architecture", "MedSAM2SliceModel"), ("patient_window", 4)):
            changed = copy.deepcopy(original)
            changed[key] = value
            self.config.write_text(json.dumps(changed))
            with self.assertRaises(ValueError):
                trainer.load_training_config(self.config)

    def test_context_check_and_single_update_do_not_write_an_experiment(self):
        report = trainer.check_context(self.root, self.config, batch_size=2)
        self.assertEqual(report["input_shape"], [2, 3, 512, 512])
        self.assertEqual(report["target_shape"], [2, 1, 512, 512])
        with patch.object(trainer, "MedSAM2ContextModel", TinyContext):
            result = trainer.check_batch(self.root, self.config, torch.device("cpu"), batch_size=2)
        self.assertTrue(result["finite_gradients_and_updated_weights"])
        self.assertFalse(result["experiment_files_written"])
        self.assertEqual(list(self.root.rglob("*.pt")), [])


@unittest.skipUnless(default_repo().exists() and (PROJECT / "pretrained_ckpt/MedSAM2_2411.pt").exists(),
                     "Official repository and checkpoint required")
class OfficialModelChecks(unittest.TestCase):
    @unittest.skipUnless(hasattr(torch, "xpu") and torch.xpu.is_available(), "Intel XPU required")
    def test_full_context_adapter_cpu_xpu_gradients_with_distinct_channels(self):
        torch.manual_seed(42)
        model = MedSAM2ContextModel(PROJECT / "pretrained_ckpt/MedSAM2_2411.pt").eval()
        image = torch.rand(1, 3, 512, 512)
        target = torch.zeros(1, 1, 512, 512)
        target[:, :, 200:220, 230:245] = 1
        expected_gradients = None
        for device in ("cpu", "xpu"):
            model = model.to(device)
            model.zero_grad(set_to_none=True)
            output = model(image.to(device))
            loss, _, _ = bce_dice_loss(output, target.to(device), empty_target_dice="skip")
            loss.backward()
            gradients = {n: p.grad.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
            if expected_gradients is None:
                expected_output, expected_gradients = output.detach().cpu(), gradients
            else:
                torch.testing.assert_close(output.detach().cpu(), expected_output, rtol=1e-3, atol=2e-4)
                for name, actual in gradients.items():
                    expected = expected_gradients[name]
                    difference = actual - expected
                    norm_limit = 0.002 * expected.norm() + 1e-6 * expected.numel() ** 0.5
                    peak_limit = 0.005 * expected.abs().max() + 5e-5
                    self.assertLessEqual(float(difference.norm()), float(norm_limit), name)
                    self.assertLessEqual(float(difference.abs().max()), float(peak_limit), name)

    def test_repeated_center_matches_baseline_logits_gradients_and_real_neighbors_change_output(self):
        torch.manual_seed(42)
        baseline = MedSAM2SliceModel(PROJECT / "pretrained_ckpt/MedSAM2_2411.pt", spatial_preprocessing="letterbox_512_v1").eval()
        context = MedSAM2ContextModel().eval()
        context.load_state_dict(baseline.state_dict(), strict=True)
        self.assertEqual(context.parameter_counts(), baseline.parameter_counts())
        image = torch.rand(1, 1, 512, 512)
        target = torch.zeros_like(image)
        target[:, :, 200:210, 230:245] = 1
        with torch.no_grad():
            expected = baseline(image)
            actual = context(image.expand(-1, 3, -1, -1).contiguous())
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            neighbors = image.expand(-1, 3, -1, -1).contiguous()
            neighbors[:, 0] = 0
            self.assertFalse(torch.equal(context(neighbors), actual))
        gradients = None
        for model, inputs in ((baseline, image), (context, image.expand(-1, 3, -1, -1).contiguous())):
            output = model(inputs)
            loss, _, _ = bce_dice_loss(output, target, empty_target_dice="skip")
            loss.backward()
            if gradients is None:
                gradients = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.requires_grad}
                model.zero_grad(set_to_none=True)
            else:
                for name, p in model.named_parameters():
                    if p.requires_grad:
                        torch.testing.assert_close(p.grad, gradients[name], rtol=0, atol=0, msg=name)

    def test_viewer_dispatch_and_invalid_input_are_explicit(self):
        settings = {"architecture": ARCHITECTURE, "context_input": context_settings(),
                    "spatial_preprocessing": "letterbox_512_v1"}
        model = build_model_for_settings(settings)
        self.assertIsInstance(model, MedSAM2ContextModel)
        for shape in ((1, 1, 512, 512), (1, 3, 256, 256), (0, 3, 512, 512)):
            with self.assertRaises(ValueError):
                model(torch.zeros(shape))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
