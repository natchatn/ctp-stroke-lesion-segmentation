"""Ordered 2.5D training: real central-slice order, provenance and exact resume."""

import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dwi_segmentation import engine, train as trainer, train_25d as shuffled, train_25d_ordered as ordered
from dwi_segmentation.dataset import PatientSliceSampler
from dwi_segmentation.medsam2_25d import MedSAM2ContextDataset, context_settings
from dwi_segmentation.utils import load_checkpoint
import test_medsam2_25d as context_fixtures
from test_medsam2_training import synthetic_medsam_repo
import test_swin_training as fixtures


PROJECT = Path(__file__).resolve().parents[1]


class OrderedContextChecks(unittest.TestCase):
    def setUp(self):
        fixtures.SyntheticTrainingChecks.setUp(self)
        self.repo = synthetic_medsam_repo(self.root)
        self.config = self.root / "configs/medsam2_dwi_25d_ordered.json"
        self.config.write_text((PROJECT / "configs/medsam2_dwi_25d_ordered.json").read_text(), encoding="utf-8")
        self.shuffled_config = self.root / "configs/medsam2_dwi_25d.json"
        self.shuffled_config.write_text((PROJECT / "configs/medsam2_dwi_25d.json").read_text(), encoding="utf-8")

    def tearDown(self):
        fixtures.SyntheticTrainingChecks.tearDown(self)

    def run_training(self, name, epochs, *, shuffled_mode=False, **kwargs):
        entry = shuffled if shuffled_mode else ordered
        config = self.shuffled_config if shuffled_mode else self.config
        with patch.object(shuffled, "MedSAM2ContextModel", context_fixtures.TinyContext), contextlib.redirect_stdout(io.StringIO()):
            entry.run_training(self.root, config, self.root / name, torch.device("cpu"),
                               epochs, medsam2_repo=self.repo, **kwargs)
        return load_checkpoint(self.root / name / "last.pt")

    def test_config_preserves_context_controls_and_rejects_shuffled_policy_fields(self):
        sequential = ordered.load_training_config(self.config)
        random = shuffled.load_training_config(self.shuffled_config)
        self.assertEqual({k: v for k, v in sequential.items() if k != "data_order"},
                         {k: v for k, v in random.items() if k not in ("data_order", "sampler", "patient_window")})
        self.assertEqual(sequential["data_order"], "patient_then_slice")
        self.assertEqual(sequential["context_input"], context_settings())
        with self.assertRaisesRegex(ValueError, "Ordered 2.5D"):
            ordered.load_training_config(self.shuffled_config)
        with self.assertRaises(ValueError):
            shuffled.load_training_config(self.config)
        original = json.loads(self.config.read_text())
        for extra in ({"sampler": "anything"}, {"patient_window": 1}, {"context_input": None}):
            self.config.write_text(json.dumps({**original, **extra}))
            with self.assertRaises(ValueError):
                ordered.load_training_config(self.config)

    def test_each_epoch_reads_patient_then_ascending_central_slice_without_a_random_sampler(self):
        observed = []
        original = MedSAM2ContextDataset.__getitem__

        def record(dataset, index):
            item = original(dataset, index)
            if dataset.split == "train":
                observed.append((item["subject"], item["slice_id"]))
                self.assertEqual(item["image"].shape, (3, 512, 512))
                self.assertEqual(item["target"].shape, (1, 512, 512))
            return item

        with patch.object(MedSAM2ContextDataset, "__getitem__", record), \
                patch.object(PatientSliceSampler, "__init__", side_effect=AssertionError("Random sampler constructed")):
            state = self.run_training("ordered", 2)
        expected = [("synthetic_train_a", 0), ("synthetic_train_a", 1),
                    ("synthetic_train_b", 0), ("synthetic_train_b", 1)]
        self.assertEqual(observed, expected * 2)
        self.assertNotIn("sampler", state["settings"])
        self.assertNotIn("patient_window", state["settings"])
        self.assertEqual(state["settings"]["data_order"], "patient_then_slice")
        self.assertIn("train_25d_ordered.py", state["source_code_hashes"])
        self.assertTrue((self.root / "ordered/code_snapshot/train_25d_ordered.py").is_file())
        config = json.loads((self.root / "ordered/config_snapshot/effective_training_config.json").read_text())
        self.assertEqual(config["data_order"], "patient_then_slice")
        self.assertNotIn("sampler", config)
        for row in state["history"]:
            self.assertEqual(row["training"]["slices"], 4)
            self.assertEqual(row["training"]["optimizer_updates"], 2)
            self.assertEqual(row["validation"]["slices"], 4)

    def test_resume_and_validation_pending_match_full_training(self):
        full = self.run_training("full", 2)
        self.run_training("split", 1)
        resumed = self.run_training("split", 2, resume=True)
        with patch.object(trainer, "validate_patients", side_effect=RuntimeError("validation interrupted")):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.run_training("pending", 1)
        self.assertEqual(load_checkpoint(self.root / "pending/last.pt")["status"], "validation_pending")
        recovered = self.run_training("pending", 2, resume=True)
        for result in (resumed, recovered):
            for key in ("model_state", "optimizer_state", "rng_state", "callback_state"):
                fixtures.assert_same(self, full[key], result[key])

    def test_modes_batch_and_source_changes_cannot_resume_or_overwrite_checkpoint(self):
        for shuffled_mode in (False, True):
            name = "random" if shuffled_mode else "ordered"
            self.run_training(name, 1, shuffled_mode=shuffled_mode)
            path = self.root / name / "last.pt"
            before = path.read_bytes()
            with self.assertRaisesRegex(ValueError, "Resume settings"):
                self.run_training(name, 2, shuffled_mode=not shuffled_mode, resume=True)
            self.assertEqual(path.read_bytes(), before)
        checkpoint = self.root / "ordered/last.pt"
        before = checkpoint.read_bytes()
        with self.assertRaisesRegex(ValueError, "Resume settings"):
            self.run_training("ordered", 2, resume=True, batch_size=8)
        changed = copy.deepcopy(load_checkpoint(checkpoint))
        changed["source_code_hashes"]["train_25d_ordered.py"] = "changed"
        with patch.object(trainer, "load_checkpoint", return_value=changed):
            with self.assertRaisesRegex(ValueError, "Resume settings"):
                self.run_training("ordered", 2, resume=True)
        self.assertEqual(checkpoint.read_bytes(), before)

    def test_adapters_restore_after_success_and_failure_and_shuffled_resume_still_works(self):
        def snapshot():
            return (trainer.load_training_config, trainer.NativeDwiSliceDataset, trainer.MedSAM2SliceModel,
                    trainer.train_one_epoch, trainer.TRAINING_SOURCES, engine.make_valid_mask, engine.make_training_loader)
        before = snapshot()
        self.run_training("good", 1)
        self.assertEqual(snapshot(), before)
        with patch.object(context_fixtures.TinyContext, "forward", side_effect=RuntimeError("forward interrupted")):
            with self.assertRaisesRegex(RuntimeError, "forward interrupted"):
                self.run_training("failed", 1)
        self.assertEqual(snapshot(), before)
        self.run_training("random", 1, shuffled_mode=True)
        result = self.run_training("random", 2, resume=True, shuffled_mode=True)
        self.assertEqual(result["settings"]["data_order"], "shuffle_patients_then_slices")

    def test_context_audit_reads_sequential_batch_and_repeats_same_plan_each_epoch(self):
        with patch.object(PatientSliceSampler, "__init__", side_effect=AssertionError("Random sampler constructed")):
            one = ordered.check_context(self.root, self.config, batch_size=16, epoch=1)
            two = ordered.check_context(self.root, self.config, batch_size=16, epoch=2)
        self.assertEqual(one["batches"], two["batches"])
        self.assertEqual(one["central_slice_ids"], [0, 1])
        self.assertEqual(one["context_slice_ids"], [[0, 0, 1], [0, 1, 1]])
        self.assertEqual(one["input_shape"], [2, 3, 512, 512])
        self.assertEqual(one["target_shape"], [2, 1, 512, 512])
        self.assertEqual(one["updates"], 2)
        self.assertEqual(one["partial_batches"], 2)
        self.assertFalse(one["shuffling"])
        self.assertEqual(list(self.root.rglob("*.pt")), [])


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
