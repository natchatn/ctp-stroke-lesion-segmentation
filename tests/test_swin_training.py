"""Regression checks using synthetic tensors/NIfTI only; no patient data access."""

import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dwi_segmentation import train_baseline as trainer
from dwi_segmentation import normalization as normalizer
from dwi_segmentation.dataset import (
    NativeDwiSliceDataset, adjust_dwi_contrast, contrast_preprocessing_settings,
    dwi_normalization_limits, normalize_dwi_slice, plan_ras_orientation, review_dwi_pair_geometry,
)
from dwi_segmentation.normalization import (
    CACHE_DIRECTORY, BrainNormalization, cohort_digest, config_hashes,
    normalization_settings, sha256_file,
)
from dwi_segmentation.model import SwinUnet2D, WindowAttention, build_model, _grid, _windows
from dwi_segmentation.utils import TrainingCallbacks, load_checkpoint, unpad_prediction

SMALL_SWIN = {"embed_dim": 12, "depths": [1, 1, 2, 1], "num_heads": [3, 3, 6, 12],
              "window_size": 7, "drop_path_rate": 0.1, "use_checkpoint": True}


def assert_same(test, left, right):
    if isinstance(left, torch.Tensor):
        test.assertTrue(torch.equal(left, right))
    elif isinstance(left, dict):
        test.assertEqual(left.keys(), right.keys())
        for key in left:
            assert_same(test, left[key], right[key])
    elif isinstance(left, (tuple, list)):
        test.assertEqual(len(left), len(right))
        for a, b in zip(left, right):
            assert_same(test, a, b)
    else:
        test.assertEqual(left, right)


class SwinChecks(unittest.TestCase):
    def test_window_round_trip_and_attention_oracle(self):
        grid = torch.randn(2, 14, 21, 12)
        self.assertTrue(torch.equal(_grid(_windows(grid, 7), 7, 2, 14, 21), grid))
        attention = WindowAttention(12, 3, 7).eval()
        tokens = _windows(grid, 7)
        mask = torch.zeros(6, 49, 49)
        mask[:, :, -3:] = -100
        q, k, v = attention.qkv(tokens).reshape(12, 49, 3, 3, 4).permute(2, 0, 3, 1, 4).unbind(0)
        bias = attention.relative_position_bias_table[attention.relative_position_index.flatten()].reshape(49, 49, 3).permute(2, 0, 1)
        weights = (q @ k.transpose(-2, -1))/2 + bias + mask.repeat(2, 1, 1).unsqueeze(1)
        expected = attention.proj((weights.softmax(-1) @ v).transpose(1, 2).reshape(12, 49, 12))
        torch.testing.assert_close(attention(tokens, mask), expected, atol=1e-6, rtol=1e-5)

    def test_dynamic_shapes_input_integrity_and_backward(self):
        model = SwinUnet2D(**SMALL_SWIN)
        for shape in ((37, 53), (64, 48), (80, 64)):
            image = torch.rand(1, 1, *shape)
            original = image.clone()
            model.eval()
            with torch.no_grad():
                output = model(image)
            self.assertEqual(output.shape, image.shape)
            self.assertTrue(torch.isfinite(output).all())
            self.assertTrue(torch.equal(image, original))
        model.train()
        model(torch.rand(1, 1, 64, 48)).square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        target = torch.zeros(64, 48)
        target[20, 21:23] = 1
        padded = torch.nn.functional.pad(target, (0, 0, 2, 3))
        self.assertTrue(torch.equal(unpad_prediction(padded, (0, 0, 2, 3), (64, 48)), target))

    def test_pretrained_rgb_sum_decoder_mapping_and_reject_missing(self):
        source_model = SwinUnet2D(**SMALL_SWIN)
        source = {k: v.detach().clone() for k, v in source_model.named_parameters()
                  if k.startswith(("patch_embed.", "layers.", "norm."))}
        source["patch_embed.proj.weight"] = source["patch_embed.proj.weight"].repeat(1, 3, 1, 1)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"synthetic_pretrained.pth"
            torch.save({"model": source}, path)
            model = SwinUnet2D(**SMALL_SWIN)
            head = model.output.weight.detach().clone()
            report = model.load_pretrained(path)
            self.assertIn("user-supplied", report["source"])
            self.assertGreater(report["encoder_parameter_tensors"], 0)
            self.assertGreater(report["decoder_parameter_tensors"], 0)
            self.assertTrue(torch.equal(model.patch_embed.proj.weight, source["patch_embed.proj.weight"].sum(1, keepdim=True)))
            self.assertTrue(torch.equal(model.layers_up[1].blocks[0].attn.qkv.weight, source["layers.2.blocks.0.attn.qkv.weight"]))
            self.assertTrue(torch.equal(model.output.weight, head))
            image = torch.rand(1, 1, 32, 32)
            torch.testing.assert_close(model.patch_embed.proj(image),
                torch.nn.functional.conv2d(image.repeat(1, 3, 1, 1), source["patch_embed.proj.weight"], source["patch_embed.proj.bias"], stride=4))
            source.pop("layers.0.blocks.0.attn.qkv.weight")
            torch.save({"model": source}, path)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                model.load_pretrained(path)
            restored = build_model({"architecture": "SwinUnet2D", "model_config": SMALL_SWIN})
            restored.load_state_dict(model.state_dict())
            assert_same(self, restored.state_dict(), model.state_dict())


class CallbackChecks(unittest.TestCase):
    def make_control(self, stopping=10):
        parameter = torch.nn.Parameter(torch.tensor(0.0))
        optimizer = torch.optim.Adam([parameter], lr=1e-4)
        control = TrainingCallbacks(optimizer, {"factor": 0.5, "patience": 1, "threshold": 1e-4,
                                    "threshold_mode": "abs", "cooldown": 0, "min_lr": 1e-6},
                                    {"patience": stopping, "min_delta": 1e-4})
        return optimizer, control

    def test_plateau_patience_floor_early_stop_and_duplicate_guard(self):
        optimizer, control = self.make_control()
        for epoch in range(1, 12):
            stopped = control.on_validation_end(epoch, 0.5)
            if epoch == 2:
                self.assertEqual(optimizer.param_groups[0]["lr"], 1e-4)
            if epoch == 3:
                self.assertEqual(optimizer.param_groups[0]["lr"], 5e-5)
        self.assertTrue(stopped)
        self.assertEqual(control.last_epoch, 11)
        with self.assertRaises(ValueError):
            control.on_validation_end(11, 0.5)
        optimizer, control = self.make_control(stopping=100)
        for epoch in range(1, 30):
            control.on_validation_end(epoch, 0.5)
        self.assertEqual(optimizer.param_groups[0]["lr"], 1e-6)

    def test_state_resume_equivalence(self):
        first_optimizer, first = self.make_control()
        for epoch in range(1, 4):
            first.on_validation_end(epoch, 0.5)
        second_optimizer, second = self.make_control()
        second_optimizer.load_state_dict(copy.deepcopy(first_optimizer.state_dict()))
        second.load_state_dict(copy.deepcopy(first.state_dict()), completed_epoch=3)
        for epoch in range(4, 9):
            first.on_validation_end(epoch, 0.5)
            second.on_validation_end(epoch, 0.5)
        assert_same(self, first.state_dict(), second.state_dict())
        assert_same(self, first_optimizer.state_dict(), second_optimizer.state_dict())


class ContrastChecks(unittest.TestCase):
    def test_brain_statistics_keep_bright_inside_values_and_complete_image(self):
        data = np.full((10, 10, 2), 5000, dtype=np.float32)
        data[2:8, 2:8] = np.linspace(1, 100, 72, dtype=np.float32).reshape(6, 6, 2)
        data[4, 4, 0] = 900  # Bright tissue inside the mask remains eligible.
        mask = np.zeros_like(data, dtype=np.uint8)
        mask[2:8, 2:8] = 1
        saved = data.copy()
        expected = np.percentile(data[mask.astype(bool)], [1, 99])
        limits = dwi_normalization_limits(data, [1, 99], mask)
        np.testing.assert_array_equal(limits, expected)
        self.assertGreater(limits[1], 100)
        normalized = normalize_dwi_slice(data[:, :, 0], limits)
        self.assertEqual(normalized[0, 0], 1)  # Outside-mask data are not erased.
        np.testing.assert_array_equal(data, saved)
        for bad_mask in (mask[:-1], mask.astype(float)+0.5, np.full_like(mask, 2)):
            with self.assertRaises(ValueError):
                dwi_normalization_limits(data, [1, 99], bad_mask)
        with self.assertRaises(AssertionError):
            dwi_normalization_limits(data, [1, 99], np.zeros_like(mask))

    def test_smooth_curve_preserves_order_endpoints_source_and_geometry(self):
        image = np.zeros((20, 20), dtype=np.float32)
        image[2:18, 2:18] = np.linspace(0.1, 0.3, 256, dtype=np.float32).reshape(16, 16)
        image[3, 3] = 1
        saved = image.copy()
        output = adjust_dwi_contrast(image)
        self.assertTrue(np.array_equal(image, saved))
        self.assertEqual(output.shape, image.shape)
        self.assertEqual(output.dtype, np.float32)
        self.assertTrue(np.isfinite(output).all())
        self.assertTrue(np.all(output[image == 0] == 0))
        self.assertTrue(np.all(output[image == 1] == 1))
        self.assertTrue(np.all((output[(image > 0) & (image < 1)] > 0)
                               & (output[(image > 0) & (image < 1)] < 1)))
        order = np.argsort(image.ravel())
        self.assertTrue(np.all(np.diff(output.ravel()[order]) >= 0))
        before = np.percentile(image[image > 0], [5, 50, 95])
        after = np.percentile(output[image > 0], [5, 50, 95])
        self.assertGreater(after[2] - after[0], before[2] - before[0])
        self.assertAlmostEqual(after[1], before[1], places=5)
        self.assertTrue(np.array_equal(output, adjust_dwi_contrast(image)))  # No RNG.

    def test_unchanged_edge_cases_and_recorded_policy_validation(self):
        for image in (np.zeros((20, 20), dtype=np.float32),
                      np.full((20, 20), 0.2, dtype=np.float32),
                      np.pad(np.array([[0.2, 0.3]], dtype=np.float32), ((5, 5), (5, 5))),
                      np.linspace(0, 1, 400, dtype=np.float32).reshape(20, 20),
                      np.pad(np.ones((18, 18), dtype=np.float32), ((1, 1), (1, 1)))):
            self.assertTrue(np.array_equal(adjust_dwi_contrast(image), image))
            self.assertTrue(np.array_equal(adjust_dwi_contrast(image, "none"), image))
        config = contrast_preprocessing_settings("smooth_v1")
        config["max_gain"] = 3.0
        with self.assertRaisesRegex(ValueError, "changed"):
            contrast_preprocessing_settings(config)
        for invalid in (np.zeros((1, 3, 3)), np.array([[np.nan]]), np.array([[-0.1]])):
            with self.assertRaisesRegex(ValueError, "normalized 2D"):
                adjust_dwi_contrast(invalid)


@unittest.skipUnless(hasattr(torch, "xpu") and torch.xpu.is_available(), "Intel XPU required")
class XpuBackwardChecks(unittest.TestCase):
    def test_cpu_xpu_parameter_gradients_with_and_without_checkpointing(self):
        # Finite gradients alone missed a layout-dependent XPU backward error.
        # CPU is the independent oracle; compare every parameter, not only logits.
        from dwi_segmentation.loss import bce_dice_loss
        torch.manual_seed(42)
        settings = dict(SMALL_SWIN, drop_path_rate=0.0)
        initial = SwinUnet2D(**settings).state_dict()
        for use_checkpoint in (False, True):
            for shape in ((64, 96), (37, 53)):
                image = torch.rand(1, 1, *shape)
                target = torch.zeros_like(image)
                target[:, :, 17:22, 19:26] = 1
                valid = torch.ones_like(target, dtype=torch.bool)
                gradients = None
                for device in ("cpu", "xpu"):
                    model = SwinUnet2D(**dict(settings, use_checkpoint=use_checkpoint)).to(device).train()
                    model.load_state_dict(initial)
                    output = model(image.to(device))
                    loss, _, _ = bce_dice_loss(output, target.to(device), valid.to(device), empty_target_dice="skip")
                    loss.backward()
                    if device == "cpu":
                        expected_output = output.detach()
                        gradients = {name: parameter.grad.detach().clone() for name, parameter in model.named_parameters()}
                    else:
                        torch.testing.assert_close(output.detach().cpu(), expected_output, rtol=1e-4, atol=1e-5)
                        for name, parameter in model.named_parameters():
                            self.assertIsNotNone(parameter.grad, name)
                            torch.testing.assert_close(parameter.grad.cpu(), gradients[name], rtol=2e-3, atol=2e-5,
                                                       msg=lambda text, n=name: n+": "+text)
                    del model, output, loss
                torch.xpu.empty_cache()


class SyntheticTrainingChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        configs = self.root/"configs"
        configs.mkdir()
        project = Path(__file__).resolve().parents[1]
        config = json.loads((project/"configs/dwi_preprocessing_native_baseline.json").read_text())
        train = ["synthetic_train_a", "synthetic_train_b"]
        validation = ["synthetic_val_a", "synthetic_val_b"]
        rows, fingerprints = [], {}
        for number, subject in enumerate(train+validation):
            image = (np.arange(48*64*2, dtype=np.float32).reshape(48, 64, 2)+1+number)/100
            reference = np.zeros_like(image, dtype=np.uint8)
            reference[21:23, 20, 0] = 1
            pairs = []
            for suffix, data in (("dwi", image), ("lesion-msk", reference)):
                path = self.root/f"{subject}_ses-02_space-ncct_{suffix}.nii.gz"
                obj = nib.Nifti1Image(data, np.diag([1., 1., 2., 1.]))
                obj.header.set_xyzt_units("mm")
                nib.save(obj, path)
                stat = path.stat()
                pairs.append({"path": str(path.resolve()), "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns})
            image_obj, mask_obj = [nib.load(row["path"]) for row in pairs]
            review = review_dwi_pair_geometry(subject, image_obj, mask_obj)
            rows.append({**review, "files": pairs})
            plan = plan_ras_orientation(image_obj)
            fingerprints[subject] = {"files": pairs, "ras_shape": list(plan["reoriented_shape"]), "transform": plan["transform"].tolist()}
        records = {
            "dwi_preprocessing_native_baseline.json": config,
            "dwi_patient_split_seed42.json": {"seed": 42, "subject_ids": {"train": train, "validation": validation, "test": []}},
            "dwi_geometry_review.json": {"version": 1, "rows": rows, "issues": []},
            "dwi_native_training_slices_seed42.json": {
                "version": 1, "split_seed": 42, "training_subject_ids": train,
                "selection_rule": config["training_slice_selection"], "slice_ids_by_subject": {s: [0, 1] for s in train},
                "input_audit_rules": {k: config[k] for k in ("orientation", "normalization", "percentiles", "tensor_dtype", "resize", "padding_multiple")},
                "source_fingerprints": {s: fingerprints[s] for s in train}, "total_selected_slices": 4,
            },
        }
        for name, record in records.items():
            (configs/name).write_text(json.dumps(record), encoding="utf-8")

    def tearDown(self):
        self.temporary.cleanup()

    def run_training(self, name, epochs, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            trainer.run_baseline(self.root, torch.device("cpu"), epochs=epochs, run_dir=self.root/name,
                                 learning_rate=1e-4, empty_target_dice="skip", patient_window=2, **kwargs)
        return load_checkpoint(self.root/name/"last.pt")

    def flat_validation(self, *args, **kwargs):
        return {"mean_patient_iou": 0.5, "mean_patient_dice": 2/3, "mean_slice_loss": 1.0, "patients": []}

    def prepare_synthetic_brain_masks(self):
        directory = self.root/CACHE_DIRECTORY
        directory.mkdir(parents=True)
        geometry = json.loads((self.root/"configs/dwi_geometry_review.json").read_text())
        manifest = {"status": "ready", "policy": normalization_settings("brain_mask_v1"),
                    "source_config_hashes": config_hashes(self.root), "patients": {}}
        for row in geometry["rows"]:
            source = Path(row["files"][0]["path"])
            obj = nib.load(source)
            data = obj.get_fdata(dtype=np.float32)
            mask = np.zeros_like(data, dtype=np.uint8)
            mask[8:28, 8:48, :] = 1
            path = directory/f"{row['subject']}_brain_mask.nii.gz"
            nib.save(nib.Nifti1Image(mask, obj.affine, obj.header), path)
            manifest["patients"][row["subject"]] = {
                "source_sha256": sha256_file(source), "mask_sha256": sha256_file(path),
                "limits": list(dwi_normalization_limits(data, [1, 99], mask)),
                "zero_input_slices": [z for z in range(data.shape[2])
                                      if not np.any(normalize_dwi_slice(data[:, :, z], dwi_normalization_limits(data, [1, 99], mask)))],
            }
        manifest["cohort_sha256"] = cohort_digest(manifest)
        (directory/"manifest.json").write_text(json.dumps(manifest))
        return directory, manifest

    def test_brain_normalization_all_splits_keep_selection_geometry_and_targets(self):
        split_path = self.root/"configs/dwi_patient_split_seed42.json"
        splits = json.loads(split_path.read_text())
        splits["subject_ids"]["test"] = [splits["subject_ids"]["validation"].pop()]
        split_path.write_text(json.dumps(splits))
        _, manifest = self.prepare_synthetic_brain_masks()
        images = []
        for split in ("train", "validation", "test"):
            baseline = NativeDwiSliceDataset(self.root, split=split)
            brain = NativeDwiSliceDataset(self.root, split=split, normalization="brain_mask_v1",
                                         normalization_cohort=manifest["cohort_sha256"])
            self.assertEqual(brain.slice_index, baseline.slice_index)
            self.assertEqual(brain.config, baseline.config)
            before, after = baseline[0], brain[0]
            for key in ("target", "padding", "source_hw", "padded_hw"):
                self.assertTrue(torch.equal(before[key], after[key]), key)
            subject, z = brain.slice_index[0]
            volume, _, limits = brain._get_volume(subject)
            actual = unpad_prediction(after["image"][0], after["padding"], after["source_hw"]).numpy()
            expected = np.clip((volume[:, :, z].T-limits[0])/(limits[1]-limits[0]), 0, 1)
            np.testing.assert_array_equal(actual, expected)
            self.assertFalse(torch.equal(before["image"], after["image"]))
            self.assertGreater(actual[40, 40], 0)  # Complete image, including outside mask.
            images.append(after["image"])
        for image in images[1:]:
            torch.testing.assert_close(images[0], image, rtol=2e-6, atol=2e-6)

    def test_reviewed_blank_background_slice_is_retained_and_positive_target_rejected(self):
        geometry_path = self.root/"configs/dwi_geometry_review.json"
        selection_path = self.root/"configs/dwi_native_training_slices_seed42.json"
        geometry = json.loads(geometry_path.read_text())
        selection = json.loads(selection_path.read_text())
        row = geometry["rows"][0]
        path = Path(row["files"][0]["path"])
        obj = nib.load(path)
        data = obj.get_fdata(dtype=np.float32)
        data[:, :, 1] = 0
        nib.save(nib.Nifti1Image(data, obj.affine, obj.header), path)
        row["files"][0].update(size_bytes=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns)
        selection["source_fingerprints"][row["subject"]]["files"] = row["files"]
        geometry_path.write_text(json.dumps(geometry))
        selection_path.write_text(json.dumps(selection))
        self.prepare_synthetic_brain_masks()
        brain = NativeDwiSliceDataset(self.root, normalization="brain_mask_v1")
        self.assertEqual(len(brain), 4)  # No changed selection or skipped optimizer update.
        blank = brain[1]
        self.assertTrue(blank["zero_input"])
        self.assertEqual(blank["reference_pixels"], 0)
        self.assertEqual(int(blank["image"].count_nonzero()), 0)
        volume, reference, limits = brain._get_volume(row["subject"])
        changed = reference.copy()
        changed[0, 0, 1] = 1
        with patch.object(brain, "_get_volume", return_value=(volume, changed, limits)):
            with self.assertRaisesRegex(AssertionError, "Positive reference with zero model input"):
                brain[1]

    def test_brain_manifest_rejects_stale_missing_unreviewed_and_wrong_grid(self):
        directory, manifest = self.prepare_synthetic_brain_masks()
        with self.assertRaisesRegex(ValueError, "cohort differs"):
            BrainNormalization(self.root, "brain_mask_v1", "different")
        subject = next(iter(manifest["patients"]))
        brain = NativeDwiSliceDataset(self.root, normalization="brain_mask_v1")
        mask_path = directory/f"{subject}_brain_mask.nii.gz"
        data = nib.load(mask_path).get_fdata().astype(np.uint8)
        nib.save(nib.Nifti1Image(data, np.diag([2., 1., 2., 1.])), mask_path)
        with self.assertRaisesRegex(ValueError, "Changed DWI or brain mask"):
            brain[0]
        manifest["patients"][subject]["mask_sha256"] = sha256_file(mask_path)
        manifest["cohort_sha256"] = cohort_digest(manifest)
        (directory/"manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "exact source DWI grid"):
            NativeDwiSliceDataset(self.root, normalization="brain_mask_v1")[0]
        mask_path.unlink()
        with self.assertRaises(FileNotFoundError):
            NativeDwiSliceDataset(self.root, normalization="brain_mask_v1")[0]
        manifest["status"] = "awaiting_cohort_review"
        (directory/"manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "unreviewed"):
            BrainNormalization(self.root, "brain_mask_v1")
        manifest["status"] = "ready"
        manifest["patients"][subject]["limits"] = [1, 2]
        (directory/"manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "stale"):
            BrainNormalization(self.root, "brain_mask_v1")

    def test_brain_resume_inherits_version_and_rejects_changing_normalization(self):
        self.prepare_synthetic_brain_masks()
        with patch.object(trainer, "validate_patients", side_effect=self.flat_validation):
            continuous = self.run_training("brain_full", 2, normalization="brain_mask_v1", scheduler="plateau")
            self.run_training("brain_resume", 1, normalization="brain_mask_v1", scheduler="plateau")
            resumed = self.run_training("brain_resume", 2, resume=True)
            for key in ("settings", "model_state", "optimizer_state", "callback_state", "rng_state"):
                assert_same(self, continuous[key], resumed[key])
            self.assertEqual(resumed["settings"]["dwi_normalization"], normalization_settings("brain_mask_v1"))
            self.assertTrue((self.root/"brain_resume/config_snapshot/brain_normalization_manifest.json").exists())
            before = (self.root/"brain_resume/last.pt").read_bytes()
            with self.assertRaisesRegex(ValueError, "Resume settings"):
                self.run_training("brain_resume", 3, resume=True, normalization="none")
            self.assertEqual(before, (self.root/"brain_resume/last.pt").read_bytes())
            legacy = self.run_training("brain_legacy", 1)
            self.assertNotIn("dwi_normalization", legacy["settings"])
            with self.assertRaisesRegex(ValueError, "Resume settings"):
                self.run_training("brain_legacy", 2, resume=True, normalization="brain_mask_v1")

    def test_mask_preparation_reads_dwi_only_and_resumes_without_inference(self):
        tool = self.root/"pretrained_ckpt/synthstrip"
        tool.mkdir(parents=True)
        (tool/"mri_synthstrip").write_text("synthetic tool")
        (tool/"synthstrip.1.pt").write_text("synthetic model")
        load = nib.load
        def generate(command, **kwargs):
            self.assertNotIn("lesion", " ".join(command))
            source, output = command[command.index("-i")+1], command[command.index("-m")+1]
            obj = load(source)
            mask = np.zeros(obj.shape, dtype=np.uint8)
            mask[8:28, 8:48, :] = 1
            nib.save(nib.Nifti1Image(mask, obj.affine, obj.header), output)
        with patch.object(normalizer, "SCRIPT_SHA256", sha256_file(tool/"mri_synthstrip")), \
             patch.object(normalizer, "MODEL_SHA256", sha256_file(tool/"synthstrip.1.pt")), \
             patch.object(normalizer, "version", return_value="0.6.3"), \
             patch.object(normalizer.subprocess, "run", side_effect=generate) as inference, \
             patch.object(normalizer.nib, "load", wraps=load) as reads, \
             contextlib.redirect_stdout(io.StringIO()):
            first = normalizer.prepare_brain_masks(self.root)
            self.assertEqual(inference.call_count, 4)
            for call in reads.call_args_list:
                self.assertNotIn("lesion-msk", str(call.args[0]))
            inference.reset_mock()
            resumed = normalizer.prepare_brain_masks(self.root)
            inference.assert_not_called()
            self.assertEqual(first["cohort_sha256"], resumed["cohort_sha256"])
            self.assertEqual(resumed["status"], "awaiting_cohort_review")
            self.assertEqual(len(resumed["patients"]), 4)
            report = {"status": "complete", "cohort_sha256": resumed["cohort_sha256"], "issues": [],
                      "patients": [{"subject": s} for s in resumed["patients"]]}
            (self.root/CACHE_DIRECTORY/"cohort_review.json").write_text(json.dumps(report))
            normalizer.record_cohort_review(self.root, resumed["patients"], "Synthetic masks inspected.")
            adopted = normalizer.prepare_brain_masks(self.root)
            self.assertEqual(adopted["status"], "ready")
            inference.assert_not_called()

    def test_cohort_adoption_rejects_partial_review_and_positive_zero_input(self):
        directory, manifest = self.prepare_synthetic_brain_masks()
        manifest.update(status="awaiting_cohort_review", issues=[])
        path = directory/"manifest.json"
        path.write_text(json.dumps(manifest))
        cases = list(manifest["patients"])
        report = {"cohort_sha256": manifest["cohort_sha256"], "issues": [], "status": "complete",
                  "patients": [{"subject": s} for s in cases]}
        (directory/"cohort_review.json").write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            normalizer.record_cohort_review(self.root, cases[:-1], "inspected")
        report["issues"] = [{"subject": cases[0], "positive_reference_zero_input_slices": [0]}]
        (directory/"cohort_review.json").write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "zero-input"):
            normalizer.record_cohort_review(self.root, cases, "inspected")
        report["issues"] = []
        (directory/"cohort_review.json").write_text(json.dumps(report))
        ready = normalizer.record_cohort_review(self.root, cases, "Every synthetic mask inspected.")
        self.assertEqual(ready["status"], "ready")
        BrainNormalization(self.root, "brain_mask_v1", ready["cohort_sha256"])

    def use_narrow_training_and_validation_slices(self):
        # A narrow slice next to a wide slice makes volume normalization retain
        # a narrow span. Update only synthetic source fingerprints after writing.
        geometry_path = self.root/"configs/dwi_geometry_review.json"
        manifest_path = self.root/"configs/dwi_native_training_slices_seed42.json"
        geometry = json.loads(geometry_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for row in geometry["rows"]:
            path = Path(row["files"][0]["path"])
            obj = nib.load(path)
            values = obj.get_fdata(dtype=np.float32, caching="unchanged")
            values[:, :, 0] = np.linspace(10, 20, 48*64, dtype=np.float32).reshape(48, 64)
            values[:, :, 1] = np.linspace(1, 60, 48*64, dtype=np.float32).reshape(48, 64)
            nib.save(nib.Nifti1Image(values, obj.affine, obj.header), path)
            row["files"][0].update(size_bytes=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns)
            if row["subject"] in manifest["source_fingerprints"]:
                manifest["source_fingerprints"][row["subject"]]["files"] = row["files"]
        geometry_path.write_text(json.dumps(geometry), encoding="utf-8")
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    def test_contrast_is_identical_across_splits_with_unchanged_targets(self):
        self.use_narrow_training_and_validation_slices()
        split_path = self.root/"configs/dwi_patient_split_seed42.json"
        record = json.loads(split_path.read_text(encoding="utf-8"))
        record["subject_ids"]["test"] = [record["subject_ids"]["validation"].pop()]
        split_path.write_text(json.dumps(record), encoding="utf-8")
        for split in ("train", "validation", "test"):
            baseline = NativeDwiSliceDataset(self.root, split=split)
            enhanced = NativeDwiSliceDataset(self.root, split=split, contrast="smooth_v1")
            self.assertEqual(baseline.slice_index, enhanced.slice_index)
            self.assertEqual(baseline.config, enhanced.config)
            before, after = baseline[0], enhanced[0]
            self.assertTrue(torch.equal(before["target"], after["target"]))
            self.assertTrue(torch.equal(before["padding"], after["padding"]))
            self.assertEqual(before["reference_pixels"], after["reference_pixels"])
            source = unpad_prediction(before["image"][0], before["padding"], before["source_hw"]).numpy()
            actual = unpad_prediction(after["image"][0], after["padding"], after["source_hw"]).numpy()
            self.assertTrue(np.array_equal(actual, adjust_dwi_contrast(source)))
            self.assertFalse(np.array_equal(source, actual))
            self.assertEqual(int(torch.count_nonzero(before["image"])), int(torch.count_nonzero(after["image"])))
            if split == "train":
                training_image = after["image"]
            else:
                self.assertTrue(torch.equal(training_image, after["image"]))

    def test_contrast_resume_inherits_policy_and_rejects_switching(self):
        self.use_narrow_training_and_validation_slices()
        with patch.object(trainer, "validate_patients", side_effect=self.flat_validation):
            continuous = self.run_training("contrast_full", 2, contrast="smooth_v1", scheduler="plateau")
            first = self.run_training("contrast_resume", 1, contrast="smooth_v1", scheduler="plateau")
            resumed = self.run_training("contrast_resume", 2, resume=True)
            self.assertEqual(first["settings"]["contrast_preprocessing"], contrast_preprocessing_settings("smooth_v1"))
            for key in ("settings", "model_state", "optimizer_state", "callback_state", "rng_state"):
                assert_same(self, continuous[key], resumed[key])
            before = (self.root/"contrast_resume/last.pt").read_bytes()
            with self.assertRaisesRegex(ValueError, "Resume settings"):
                self.run_training("contrast_resume", 3, resume=True, contrast="none")
            self.assertEqual(before, (self.root/"contrast_resume/last.pt").read_bytes())
            legacy = self.run_training("contrast_legacy", 1)
            self.assertNotIn("contrast_preprocessing", legacy["settings"])
            with self.assertRaisesRegex(ValueError, "Resume settings"):
                self.run_training("contrast_legacy", 2, resume=True, contrast="smooth_v1")

    def test_uninterrupted_resume_and_pending_validation_are_identical(self):
        self.use_narrow_training_and_validation_slices()
        options = {"scheduler": "plateau", "scheduler_patience": 0, "early_stopping_patience": 10,
                   "contrast": "smooth_v1"}
        with patch.object(trainer, "validate_patients", side_effect=self.flat_validation):
            continuous = self.run_training("continuous", 3, **options)
            self.run_training("resumed", 1, **options)
            resumed = self.run_training("resumed", 3, resume=True, **options)
        for key in ("model_state", "optimizer_state", "callback_state", "rng_state"):
            assert_same(self, continuous[key], resumed[key])
        with patch.object(trainer, "validate_patients", side_effect=RuntimeError("simulated validation interruption")):
            with self.assertRaisesRegex(RuntimeError, "interruption"):
                self.run_training("pending", 1, **options)
        self.assertEqual(load_checkpoint(self.root/"pending/last.pt")["status"], "validation_pending")
        with patch.object(trainer, "validate_patients", side_effect=self.flat_validation):
            recovered = self.run_training("pending", 3, resume=True, **options)
        for key in ("model_state", "optimizer_state", "callback_state", "rng_state"):
            assert_same(self, continuous[key], recovered[key])
        self.assertEqual(continuous["history"][-1]["learning_rate"], 5e-5)
        self.assertEqual(continuous["history"][-1]["next_learning_rate"], 2.5e-5)

    def test_early_stopping_and_legacy_checkpoint_compatibility(self):
        with patch.object(trainer, "validate_patients", side_effect=self.flat_validation):
            stopped = self.run_training("stopped", 10, scheduler="plateau", scheduler_patience=0, early_stopping_patience=2)
            self.assertEqual(stopped["epoch"], 3)
            self.assertTrue(stopped["stopped_early"])
            before = (self.root/"stopped/last.pt").read_bytes()
            self.run_training("stopped", 20, resume=True)
            self.assertEqual(before, (self.root/"stopped/last.pt").read_bytes())
            legacy = self.run_training("legacy", 1)
            self.assertNotIn("scheduler", legacy["settings"])
            self.assertNotIn("callback_state", legacy)
            self.run_training("legacy", 2, resume=True)
            with self.assertRaisesRegex(ValueError, "Resume settings"):
                self.run_training("legacy", 3, resume=True, scheduler="plateau")
        actual = self.run_training("real_synthetic_validation", 1)
        self.assertEqual(actual["history"][-1]["validation"]["subjects"], 2)

    def test_swin_pretrained_training_and_resume(self):
        model = SwinUnet2D(**SMALL_SWIN)
        source = {k: v.detach().clone() for k, v in model.named_parameters()
                  if k.startswith(("patch_embed.", "layers.", "norm."))}
        source["patch_embed.proj.weight"] = source["patch_embed.proj.weight"].repeat(1, 3, 1, 1)/3
        pretrained = self.root/"synthetic_swin.pth"
        torch.save({"model": source}, pretrained)
        with patch.object(trainer, "SWIN_CONFIG", SMALL_SWIN), patch.object(trainer, "validate_patients", side_effect=self.flat_validation):
            options = {"model_choice": "swin", "pretrained": pretrained, "scheduler": "plateau", "scheduler_patience": 0,
                       "activation_checkpoint": "off", "contrast": "smooth_v1"}
            continuous = self.run_training("swin_full", 2, **options)
            self.run_training("swin_resume", 1, **options)
            resumed = self.run_training("swin_resume", 2, resume=True)
        self.assertFalse(resumed["settings"]["model_config"]["use_checkpoint"])
        self.assertEqual(resumed["settings"]["output_head_memory_layout"], "contiguous_nchw")
        for key in ("model_state", "optimizer_state", "callback_state", "rng_state"):
            assert_same(self, continuous[key], resumed[key])
        restored = build_model(resumed["settings"])
        restored.load_state_dict(resumed["model_state"])
        self.assertEqual(restored(torch.rand(1, 1, 64, 48)).shape, (1, 1, 64, 48))
        # A recorded pre-fix XPU run must not silently become the new experiment.
        record_path = self.root/"swin_resume/run_config.json"
        record = json.loads(record_path.read_text())
        record["settings"].pop("output_head_memory_layout")
        record["environment"]["selected_device"] = "xpu:0"
        record_path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "backward fix"):
            self.run_training("swin_resume", 3, resume=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
