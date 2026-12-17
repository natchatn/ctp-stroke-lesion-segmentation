"""Source-grid gradients and resumable training checks; synthetic data only."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dwi_segmentation import engine, train as trainer
from dwi_segmentation.dataset import NativeDwiSliceDataset, PatientSliceSampler
from dwi_segmentation.loss import bce_dice_loss
from dwi_segmentation.medsam2 import MODEL_CONFIG, MedSAM2SliceModel, default_repo
from dwi_segmentation.utils import load_checkpoint, save_checkpoint
from dwi_segmentation.model import build_model
from dwi_segmentation.normalization import CACHE_DIRECTORY, cohort_digest
import test_swin_training as fixtures


PROJECT = Path(__file__).resolve().parents[1]


class TinyAdapter(nn.Module):
    """Cheap stand-in to exercise trainer control flow independently of SAM2."""

    def __init__(self, **kwargs):
        super().__init__()
        self.head = nn.Conv2d(1, 1, 1)

    def forward(self, image):
        return self.head(image)

    def parameter_counts(self):
        return {"total": 2, "trainable": 2}


class SliceMetadataDataset(torch.utils.data.Dataset):
    """Unequal patient lengths and gaps exercise the selected-slice ordering contract."""

    def __init__(self):
        self.split = "train"
        self.subjects = ["patient-b", "patient-a", "patient-c"]
        self.slice_index = [
            ("patient-b", 0), ("patient-b", 2), ("patient-b", 5),
            ("patient-a", 1), ("patient-c", 0), ("patient-c", 3),
        ]
        self.loaded_slices = []

    def __len__(self):
        return len(self.slice_index)

    def __getitem__(self, index):
        subject, z = self.slice_index[index]
        self.loaded_slices.append((subject, z))
        return {"subject": subject, "slice_id": z}


class DataLoaderOrderChecks(unittest.TestCase):
    def test_patient_blocks_and_increasing_selected_slices_repeat_across_epochs(self):
        dataset = SliceMetadataDataset()
        expected = [
            ("patient-b", 0), ("patient-b", 2), ("patient-b", 5),
            ("patient-a", 1), ("patient-c", 0), ("patient-c", 3),
        ]
        for seed in (0, 42, 2026):
            with self.subTest(seed=seed):
                torch.manual_seed(seed)
                loader = engine.make_training_loader(dataset)
                actual = [(batch["subject"][0], int(batch["slice_id"][0])) for batch in loader]
                self.assertEqual(actual, expected)
                self.assertEqual(len(actual), len(set(actual)))

    def test_audit_can_check_indices_without_loading_slices(self):
        dataset = SliceMetadataDataset()
        loader = engine.make_training_loader(dataset)
        self.assertEqual(list(loader.sampler), list(range(6)))
        self.assertEqual(len(loader), 6)
        self.assertEqual(dataset.loaded_slices, [])

    def test_rejects_interleaved_reversed_duplicate_or_missing_selected_slices(self):
        expected = SliceMetadataDataset().slice_index
        invalid_indices = {
            "interleaved_patients": [expected[0], expected[3], expected[1], expected[2], *expected[4:]],
            "wrong_patient_order": [expected[3], *expected[:3], *expected[4:]],
            "descending_slices": [expected[1], expected[0], *expected[2:]],
            "duplicate_slice": [*expected[:2], expected[1], *expected[2:]],
            "missing_patient": expected[:4],
            "unknown_patient": [*expected, ("unknown", 0)],
            "empty_index": [],
        }
        for name, slice_index in invalid_indices.items():
            with self.subTest(name=name):
                dataset = SliceMetadataDataset()
                dataset.slice_index = slice_index
                with self.assertRaises(RuntimeError):
                    engine.make_training_loader(dataset)
                self.assertEqual(dataset.loaded_slices, [])

    def test_explicit_sampler_remains_supported_for_existing_callers(self):
        dataset = SliceMetadataDataset()
        sampler = PatientSliceSampler(dataset, seed=42, patient_window=2)
        sampler.set_epoch(3)
        expected = [dataset.slice_index[index] for index in sampler]
        loader = engine.make_training_loader(dataset, sampler=sampler)
        actual = [(batch["subject"][0], int(batch["slice_id"][0])) for batch in loader]
        self.assertEqual(actual, expected)


def synthetic_medsam_repo(root):
    repo = root / "test_upstream"
    config = repo / "sam2" / MODEL_CONFIG
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text("model: {}\n", encoding="utf-8")
    return repo


class TrainerChecks(unittest.TestCase):
    def setUp(self):
        fixtures.SyntheticTrainingChecks.setUp(self)
        self.repo = synthetic_medsam_repo(self.root)
        self.config = self.root / "configs" / "medsam2_dwi.json"
        self.config.write_text((PROJECT / "configs/medsam2_dwi.json").read_text(), encoding="utf-8")

    def tearDown(self):
        fixtures.SyntheticTrainingChecks.tearDown(self)

    def run_training(self, name, epochs, resume=False, **kwargs):
        with patch.object(trainer, "MedSAM2SliceModel", TinyAdapter), contextlib.redirect_stdout(io.StringIO()):
            trainer.run_training(self.root, self.config, self.root / name, torch.device("cpu"),
                                 epochs=epochs, resume=resume, medsam2_repo=self.repo, **kwargs)
        return load_checkpoint(self.root / name / "last.pt")

    def test_medsam_training_reads_patient_then_slice_each_epoch_and_records_policy(self):
        observed = []
        original_getitem = NativeDwiSliceDataset.__getitem__

        def record_getitem(dataset, index):
            item = original_getitem(dataset, index)
            if dataset.split == "train":
                observed.append((item["subject"], item["slice_id"]))
            return item

        with patch.object(NativeDwiSliceDataset, "__getitem__", record_getitem):
            state = self.run_training("ordered", 2)
        expected_epoch = [
            ("synthetic_train_a", 0), ("synthetic_train_a", 1),
            ("synthetic_train_b", 0), ("synthetic_train_b", 1),
        ]
        self.assertEqual(observed, expected_epoch * 2)
        self.assertEqual(state["settings"]["data_order"], "patient_then_slice")
        self.assertNotIn("patient_window", state["settings"])
        recorded = json.loads((self.root / "ordered/run_config.json").read_text())
        snapshot = json.loads((self.root / "ordered/config_snapshot/medsam2_dwi.json").read_text())
        self.assertEqual(recorded["settings"]["data_order"], "patient_then_slice")
        self.assertEqual(snapshot["data_order"], "patient_then_slice")

    def test_engine_rejects_wrong_batch_order_before_an_optimizer_update(self):
        dataset = NativeDwiSliceDataset(self.root, split="train")
        loader = torch.utils.data.DataLoader(dataset, batch_size=1, sampler=[1, 0, 2, 3], num_workers=0)
        model = TinyAdapter()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        original_parameters = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
        with patch.object(engine, "make_training_loader", return_value=loader), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "Training batch order"):
                engine.train_one_epoch(model, optimizer, dataset, None, torch.device("cpu"), 1)
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter, original_parameters[name], rtol=0, atol=0)
        self.assertEqual(len(optimizer.state), 0)

    def test_config_rejects_shuffled_order_and_legacy_patient_window(self):
        original = json.loads(self.config.read_text())
        shuffled = {**original, "data_order": "shuffle_patients_then_slices"}
        legacy = {key: value for key, value in original.items() if key != "data_order"}
        legacy["patient_window"] = 4
        for candidate in (shuffled, legacy):
            with self.subTest(config=candidate):
                self.config.write_text(json.dumps(candidate))
                with self.assertRaisesRegex(ValueError, "MedSAM2 DWI protocol"):
                    trainer.load_training_config(self.config)

    def test_resume_rejects_previous_shuffled_policy_without_overwriting_checkpoint(self):
        state = self.run_training("previous_order", 1)
        state["settings"].pop("data_order")
        state["settings"].update(patient_window=4, sampler="shuffle_patient_windows_then_interleave_slices")
        checkpoint = self.root / "previous_order/last.pt"
        torch.save(state, checkpoint)
        before = checkpoint.read_bytes()
        with self.assertRaisesRegex(ValueError, "Resume settings"):
            self.run_training("previous_order", 2, resume=True)
        self.assertEqual(checkpoint.read_bytes(), before)

    def test_batch_sixteen_override_is_saved_and_resume_requires_the_same_size(self):
        self.run_training("batch_sixteen", 1, batch_size=16)
        effective = json.loads((self.root / "batch_sixteen/config_snapshot/effective_training_config.json").read_text())
        self.assertEqual(effective["batch_size"], 16)
        state = self.run_training("batch_sixteen", 2, resume=True, batch_size=16)
        self.assertEqual(state["settings"]["batch_size"], 16)
        self.assertEqual(state["history"][-1]["training"]["slices"], 4)
        with self.assertRaisesRegex(ValueError, "Resume settings"):
            self.run_training("batch_sixteen", 3, resume=True, batch_size=2)

    def test_resume_and_pending_validation_match_uninterrupted_training(self):
        full = self.run_training("full", 2)
        self.run_training("split", 1)
        split = self.run_training("split", 2, resume=True)
        with patch.object(trainer, "validate_patients", side_effect=RuntimeError("interrupted validation")):
            with self.assertRaisesRegex(RuntimeError, "interrupted validation"):
                self.run_training("pending", 1)
        pending = load_checkpoint(self.root / "pending/last.pt")
        self.assertEqual(pending["status"], "validation_pending")
        recovered = self.run_training("pending", 2, resume=True)
        for result in (split, recovered):
            fixtures.assert_same(self, full["model_state"], result["model_state"])
            fixtures.assert_same(self, full["optimizer_state"], result["optimizer_state"])
            self.assertEqual(result["callback_state"], full["callback_state"])
            self.assertEqual(result["epoch"], 2)
            for epoch in result["history"]:
                self.assertEqual(epoch["training"]["optimizer_updates"], 2)
                self.assertEqual(epoch["training"]["slices"], 4)
                self.assertEqual(epoch["validation"]["slices"], 4)

    def test_resume_rejects_changed_config_and_new_run_rejects_existing_directory(self):
        self.run_training("run", 1)
        config = json.loads(self.config.read_text())
        config["learning_rate"] = 0.0002
        self.config.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "Resume settings"):
            self.run_training("run", 2, resume=True)
        with self.assertRaises(FileExistsError):
            self.run_training("run", 1)

    def test_brain_normalization_train_resume_and_snapshots(self):
        _, manifest = fixtures.SyntheticTrainingChecks.prepare_synthetic_brain_masks(self)
        full = self.run_training("brain_full", 2, normalization="brain_mask_v1")
        self.run_training("brain_split", 1, normalization="brain_mask_v1")
        resumed = self.run_training("brain_split", 2, resume=True)
        self.assertEqual(resumed["settings"]["dwi_normalization"]["name"], "brain_mask_v1")
        self.assertEqual(resumed["settings"]["normalization_cohort_sha256"], manifest["cohort_sha256"])
        self.assertTrue(resumed["settings"]["input_transform"].startswith("brain_mask_positive_dwi"))
        fixtures.assert_same(self, full["model_state"], resumed["model_state"])
        fixtures.assert_same(self, full["optimizer_state"], resumed["optimizer_state"])
        self.assertEqual(full["callback_state"], resumed["callback_state"])
        snapshot = self.root / "brain_split/config_snapshot/brain_normalization_manifest.json"
        self.assertEqual(json.loads(snapshot.read_text())["cohort_sha256"], manifest["cohort_sha256"])
        for row in resumed["history"]:
            self.assertEqual(row["training"]["optimizer_updates"], 2)
            self.assertEqual(row["training"]["slices"], 4)
            self.assertEqual(row["validation"]["slices"], 4)

    def test_brain_run_rejects_switching_policy_and_changed_cohort(self):
        directory, manifest = fixtures.SyntheticTrainingChecks.prepare_synthetic_brain_masks(self)
        self.run_training("brain", 1, normalization="brain_mask_v1")
        with self.assertRaisesRegex(ValueError, "Resume normalization differs"):
            self.run_training("brain", 2, resume=True, normalization="none")
        self.run_training("baseline", 1)
        with self.assertRaisesRegex(ValueError, "Resume normalization differs"):
            self.run_training("baseline", 2, resume=True, normalization="brain_mask_v1")
        row = next(iter(manifest["patients"].values()))
        row["limits"][0] += 0.01
        manifest["cohort_sha256"] = cohort_digest(manifest)
        (directory / "manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "cohort differs"):
            self.run_training("brain", 2, resume=True)

    def test_unprepared_brain_masks_fail_before_a_run_is_created(self):
        self.assertFalse((self.root / CACHE_DIRECTORY).exists())
        with self.assertRaisesRegex(ValueError, "not prepared"):
            self.run_training("unprepared", 1, normalization="brain_mask_v1")
        self.assertFalse((self.root / "unprepared").exists())


@unittest.skipUnless(default_repo().exists() and (PROJECT / "pretrained_ckpt/MedSAM2_2411.pt").exists(),
                     "Pinned upstream code and official checkpoint required")
class OfficialModelChecks(unittest.TestCase):
    def test_actual_model_checkpoint_round_trip_without_pretrained_file_on_restore(self):
        model = MedSAM2SliceModel(PROJECT / "pretrained_ckpt/MedSAM2_2411.pt").eval()
        image = torch.rand(1, 1, 48, 64)
        with torch.no_grad():
            expected = model(image)
        optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=1e-4)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            save_checkpoint(path, model, optimizer, {"settings": {"architecture": "MedSAM2SliceModel"}})
            state = load_checkpoint(path)
            restored = build_model(state["settings"]).eval()  # No external pretrained file passed.
            restored.load_state_dict(state["model_state"], strict=True)
            with torch.no_grad():
                actual = restored(image)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_tiny_target_source_grid_and_cpu_xpu_parameter_gradients(self):
        torch.manual_seed(42)
        model = MedSAM2SliceModel(PROJECT / "pretrained_ckpt/MedSAM2_2411.pt").eval()
        image = torch.rand(1, 1, 37, 53)
        target = torch.zeros_like(image)
        target[:, :, 17, 19] = 1  # This single source pixel must survive in the loss target.
        saved_target = target.clone()
        devices = ("cpu", "xpu") if hasattr(torch, "xpu") and torch.xpu.is_available() else ("cpu",)
        expected_gradients = None
        for device in devices:
            model = model.to(device)
            model.zero_grad(set_to_none=True)
            output = model(image.to(device))
            self.assertEqual(output.shape, target.shape)
            loss, _, _ = bce_dice_loss(output, target.to(device), empty_target_dice="skip")
            loss.backward()
            self.assertTrue(torch.equal(target, saved_target))
            self.assertEqual(int(target.sum()), 1)
            gradients = {}
            for name, parameter in model.named_parameters():
                if parameter.requires_grad:
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                    gradients[name] = parameter.grad.detach().cpu().clone()
                else:
                    self.assertIsNone(parameter.grad, name)
            if expected_gradients is None:
                expected_output, expected_gradients = output.detach().cpu(), gradients
            else:
                torch.testing.assert_close(output.detach().cpu(), expected_output, rtol=1e-3, atol=2e-4)
                for name, gradient in gradients.items():
                    reference = expected_gradients[name]
                    difference = gradient - reference
                    # FP32 backends accumulate in different orders. Bound each
                    # tensor's norm AND peak error; near-zero gradients use an
                    # absolute floor rather than an unstable relative error.
                    norm_limit = 0.002 * reference.norm() + 1e-6 * reference.numel() ** 0.5
                    peak_limit = 0.005 * reference.abs().max() + 5e-5
                    self.assertLessEqual(float(difference.norm()), float(norm_limit), name)
                    self.assertLessEqual(float(difference.abs().max()), float(peak_limit), name)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
