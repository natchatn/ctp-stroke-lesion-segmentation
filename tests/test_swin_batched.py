"""Swin batch training, geometry and exact resume checks using synthetic data."""

import contextlib
import copy
import hashlib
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
from dwi_segmentation import train_swin_batched as trainer
from dwi_segmentation.dataset import NativeDwiSliceDataset, PatientSliceSampler
from dwi_segmentation.loss import bce_dice_loss
from dwi_segmentation.model import SwinUnet2D
from dwi_segmentation.train_shuffled import make_training_loader
from dwi_segmentation.utils import load_checkpoint
import test_swin_training as fixtures


PROJECT = Path(__file__).resolve().parents[1]


class TinySwin(nn.Module):
    """Exercise real trainer/engine/RNG without a full Swin-T allocation per test."""

    def __init__(self, settings):
        super().__init__()
        self.dropout = nn.Dropout2d(0.2)
        self.output = nn.Conv2d(1, 1, 1)

    def load_pretrained(self, path):
        return {"filename": Path(path).name}

    def forward(self, image):
        return self.output(self.dropout(image))


class ModelBatchChecks(unittest.TestCase):
    def test_swin_batch_sixteen_backward_and_checkpoint_parity(self):
        torch.manual_seed(42)
        options = {**fixtures.SMALL_SWIN, "drop_path_rate": 0.0}
        models = [SwinUnet2D(**{**options, "use_checkpoint": flag}) for flag in (False, True)]
        models[1].load_state_dict(models[0].state_dict())
        image = torch.rand(16, 1, 64, 64)
        target = torch.zeros_like(image)
        target[:8, :, 20:24, 18:25] = 1
        for model in models:
            prediction = model(image)
            self.assertEqual(prediction.shape, target.shape)
            loss, _, _ = bce_dice_loss(prediction, target, empty_target_dice="skip")
            loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        for first, second in zip(models[0].parameters(), models[1].parameters()):
            torch.testing.assert_close(first.grad, second.grad, rtol=0, atol=0)


class TrainerChecks(unittest.TestCase):
    def setUp(self):
        fixtures.SyntheticTrainingChecks.setUp(self)
        # Keep real NIfTI geometry/fingerprint validation and create a full batch
        # plus unequal patient tails: 17 + 3 slices => 16, 1, 3 (three updates).
        geometry_path = self.root / "configs/dwi_geometry_review.json"
        index_path = self.root / "configs/dwi_native_training_slices_seed42.json"
        geometry, index = json.loads(geometry_path.read_text()), json.loads(index_path.read_text())
        for row in geometry["rows"]:
            subject = row["subject"]
            if subject not in index["training_subject_ids"]:
                continue
            count = 17 if subject.endswith("a") else 3
            pairs = []
            for info in row["files"]:
                path = Path(info["path"])
                obj = fixtures.nib.load(path)
                values = np.asanyarray(obj.dataobj)
                values = np.tile(values, (1, 1, (count + 1) // 2))[:, :, :count]
                fixtures.nib.save(fixtures.nib.Nifti1Image(values, obj.affine, obj.header), path)
                stat = path.stat()
                pairs.append({"path": str(path), "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns})
            image, reference = [fixtures.nib.load(info["path"]) for info in pairs]
            row.update(fixtures.review_dwi_pair_geometry(subject, image, reference))
            row["files"] = pairs
            plan = fixtures.plan_ras_orientation(image)
            index["slice_ids_by_subject"][subject] = list(range(count))
            index["source_fingerprints"][subject] = {
                "files": pairs, "ras_shape": list(plan["reoriented_shape"]), "transform": plan["transform"].tolist(),
            }
        index["total_selected_slices"] = 20
        geometry_path.write_text(json.dumps(geometry), encoding="utf-8")
        index_path.write_text(json.dumps(index), encoding="utf-8")
        self.pretrained = self.root / "synthetic_swin.pth"
        self.pretrained.write_bytes(b"synthetic initialization for trainer control-flow tests")
        digest = hashlib.sha256(self.pretrained.read_bytes()).hexdigest()
        self.digest_patch = patch.object(trainer, "CHECKPOINT_SHA256", digest)
        self.digest_patch.start()
        self.addCleanup(self.digest_patch.stop)
        self.config = self.root / "configs/swin_dwi_shuffled.json"
        config = json.loads((PROJECT / "configs/swin_dwi_shuffled.json").read_text())
        config["pretrained_sha256"] = digest
        self.config.write_text(json.dumps(config), encoding="utf-8")

    def tearDown(self):
        fixtures.SyntheticTrainingChecks.tearDown(self)

    def run_training(self, name, epochs, **kwargs):
        with patch.object(trainer, "build_model", side_effect=TinySwin), contextlib.redirect_stdout(io.StringIO()):
            trainer.run_training(self.root, self.config, self.root / name, torch.device("cpu"), epochs=epochs,
                                 pretrained=self.pretrained, **kwargs)
        return load_checkpoint(self.root / name / "last.pt")

    def test_full_batch_and_tails_use_the_same_sampler_as_medsam(self):
        observed = []
        original = NativeDwiSliceDataset.__getitem__

        def record(dataset, index):
            item = original(dataset, index)
            if dataset.split == "train":
                observed.append((item["subject"], item["slice_id"]))
            self.assertEqual(item["image"].shape, (1, 512, 512))
            return item

        with patch.object(NativeDwiSliceDataset, "__getitem__", record):
            state = self.run_training("run", 1)
        dataset = NativeDwiSliceDataset(self.root, split="train", spatial="letterbox_512_v1")
        sampler = PatientSliceSampler(dataset, seed=42, patient_window=1)
        batches = list(make_training_loader(dataset, sampler, batch_size=16).batch_sampler)
        self.assertEqual(observed, [dataset.slice_index[i] for batch in batches for i in batch])
        self.assertEqual(sorted(map(len, batches)), [1, 3, 16])
        self.assertEqual(state["history"][0]["training"]["optimizer_updates"], 3)
        self.assertEqual(state["history"][0]["training"]["slices"], 20)
        self.assertEqual(state["settings"]["architecture"], "SwinUnet2D")
        self.assertEqual(state["settings"]["batch_size"], 16)
        self.assertEqual(state["settings"]["spatial_preprocessing"]["name"], "letterbox_512_v1")
        self.assertEqual(state["settings"]["sampler"], trainer.SAMPLER_NAME)
        snapshot = self.root / "run/config_snapshot/effective_training_config.json"
        self.assertEqual(json.loads(snapshot.read_text())["batch_size"], 16)
        self.assertIn("train_swin_batched.py", state["source_code_hashes"])
        self.assertTrue((self.root / "run/code_snapshot/train_swin_batched.py").is_file())

    def test_resume_and_pending_validation_match_uninterrupted_weights_optimizer_rng_callbacks(self):
        full = self.run_training("full", 2)
        self.run_training("split", 1)
        split = self.run_training("split", 2, resume=True)
        with patch.object(trainer, "validate_patients", side_effect=RuntimeError("validation interrupted")):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.run_training("pending", 1)
        self.assertEqual(load_checkpoint(self.root / "pending/last.pt")["status"], "validation_pending")
        recovered = self.run_training("pending", 2, resume=True)
        for state in (split, recovered):
            for key in ("model_state", "optimizer_state", "rng_state", "callback_state"):
                fixtures.assert_same(self, full[key], state[key])

    def test_resume_rejects_changed_batch_source_or_protocol_without_overwriting_checkpoint(self):
        self.run_training("run", 1)
        checkpoint = self.root / "run/last.pt"
        before = checkpoint.read_bytes()
        for options in ({"batch_size": 8}, {"activation_checkpoint": "off"}):
            with self.assertRaisesRegex(ValueError, "Resume settings"):
                self.run_training("run", 2, resume=True, **options)
        state = load_checkpoint(checkpoint)
        state["settings"]["architecture"] = "MedSAM2SliceModel"
        with patch.object(trainer, "load_checkpoint", return_value=state):
            with self.assertRaisesRegex(ValueError, "Resume settings"):
                self.run_training("run", 2, resume=True)
        state = load_checkpoint(checkpoint)
        state["source_code_hashes"]["model.py"] = "changed"
        with patch.object(trainer, "load_checkpoint", return_value=state):
            with self.assertRaisesRegex(ValueError, "Resume settings"):
                self.run_training("run", 2, resume=True)
        self.assertEqual(checkpoint.read_bytes(), before)
        with self.assertRaises(FileExistsError):
            self.run_training("run", 1)

    def test_iou_scheduler_early_stopping_and_stopped_resume(self):
        config = json.loads(self.config.read_text())
        config["scheduler"]["patience"] = 0
        config["early_stopping"]["patience"] = 2
        self.config.write_text(json.dumps(config))
        result = {"mean_patient_iou": 0.5, "mean_patient_dice": 2 / 3, "mean_slice_loss": 0.3}
        with patch.object(trainer, "validate_patients", return_value=result):
            state = self.run_training("early", 10)
            self.assertEqual(state["epoch"], 3)
            self.assertTrue(state["callback_state"]["stopped"])
            self.assertEqual(state["optimizer_state"]["param_groups"][0]["lr"], 2.5e-5)
            before = (self.root / "early/last.pt").read_bytes()
            self.run_training("early", 100, resume=True)
            self.assertEqual((self.root / "early/last.pt").read_bytes(), before)

    def test_check_batch_uses_full_sixteen_and_does_not_create_an_experiment(self):
        with patch.object(trainer, "build_model", side_effect=TinySwin), contextlib.redirect_stdout(io.StringIO()):
            result = trainer.check_batch(self.root, self.config, torch.device("cpu"), pretrained=self.pretrained)
        self.assertEqual(result["input_shape"], [16, 1, 512, 512])
        self.assertEqual(result["positive_slices"] + result["empty_slices"], 16)
        self.assertGreater(result["positive_slices"], 0)
        self.assertGreater(result["empty_slices"], 0)
        self.assertTrue(result["finite_gradients_and_updated_head"])
        self.assertFalse(result["experiment_files_written"])
        self.assertEqual(list(self.root.rglob("*.pt")), [])

    def test_invalid_batch_and_protocol_are_rejected_before_training(self):
        for size in (True, 0, -1, 1.5):
            with self.assertRaisesRegex(ValueError, "Batch size"):
                trainer.load_training_config(self.config, batch_size=size)
        config = json.loads(self.config.read_text())
        for key, value in (("patient_window", 4), ("spatial_preprocessing", None), ("architecture", "UNet2D")):
            changed = copy.deepcopy(config)
            changed[key] = value
            self.config.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "protocol"):
                trainer.load_training_config(self.config)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
