"""Shuffled patient batches, complete coverage, and resumable trainer isolation."""

import contextlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dwi_segmentation import engine, train as ordered, train_shuffled as shuffled
from dwi_segmentation.dataset import NativeDwiSliceDataset, PatientSliceSampler
from dwi_segmentation.medsam2 import MODEL_CONFIG
from dwi_segmentation.utils import load_checkpoint
from test_medsam2_training import SliceMetadataDataset, TinyAdapter
import test_swin_training as fixtures

PROJECT = Path(__file__).resolve().parents[1]


class BatchOrderChecks(unittest.TestCase):
    def plan(self, epoch=1, batch_size=2, seed=42):
        dataset = SliceMetadataDataset()
        sampler = PatientSliceSampler(dataset, seed=seed, patient_window=1)
        sampler.set_epoch(epoch - 1)
        loader = shuffled.make_training_loader(dataset, sampler, batch_size=batch_size)
        return dataset, loader, list(loader.batch_sampler)

    def test_full_coverage_reproducible_order_and_kept_partial_batches(self):
        dataset, loader, batches = self.plan()
        self.assertEqual(sorted(i for b in batches for i in b), list(range(len(dataset))))
        self.assertEqual(batches, list(loader.batch_sampler))
        self.assertEqual(batches, self.plan()[2])
        self.assertEqual(len(batches), len(loader))
        self.assertEqual(sum(len(b) < 2 for b in batches), 2)
        seen = []
        for b in batches:
            patients = {dataset.slice_index[i][0] for i in b}
            self.assertEqual(len(patients), 1)
            subject = next(iter(patients))
            if not seen or seen[-1] != subject:
                self.assertNotIn(subject, seen)
                seen.append(subject)
        self.assertEqual(dataset.loaded_slices, [])  # Plans need no image reads.
        actual = [(s, int(z)) for b in loader for s, z in zip(b["subject"], b["slice_id"])]
        self.assertEqual(actual, [dataset.slice_index[i] for b in batches for i in b])

    def test_epoch_changes_the_plan_and_sequential_loader_stays_sequential(self):
        dataset, _, first = self.plan(epoch=1)
        self.assertNotEqual(first, self.plan(epoch=2)[2])
        self.assertEqual(list(engine.make_training_loader(dataset).sampler), list(range(len(dataset))))

    def test_cross_patient_window_and_slice_subsets_are_rejected(self):
        dataset = SliceMetadataDataset()
        for sampler in (PatientSliceSampler(dataset, patient_window=4),
                        PatientSliceSampler(dataset, max_slices_per_subject=1),
                        PatientSliceSampler(dataset, subjects=dataset.subjects[:1])):
            with self.assertRaisesRegex(ValueError, "every training patient"):
                shuffled.make_training_loader(dataset, sampler, batch_size=16)
        for size in (0, -1, True, 1.5):
            with self.assertRaisesRegex(ValueError, "positive integer"):
                self.plan(batch_size=size)


class TrainerChecks(unittest.TestCase):
    def setUp(self):
        fixtures.SyntheticTrainingChecks.setUp(self)
        self.config = self.root / "configs/medsam2_dwi_shuffled.json"
        self.config.write_text((PROJECT / "configs/medsam2_dwi_shuffled.json").read_text(), encoding="utf-8")
        self.ordered_config = self.root / "configs/medsam2_dwi.json"
        self.ordered_config.write_text((PROJECT / "configs/medsam2_dwi.json").read_text(), encoding="utf-8")
        self.repo = self.root / "upstream"
        yaml = self.repo / "sam2" / MODEL_CONFIG
        yaml.parent.mkdir(parents=True)
        yaml.write_text("synthetic upstream model config\n", encoding="utf-8")

    def tearDown(self):
        fixtures.SyntheticTrainingChecks.tearDown(self)

    def run_training(self, name, epochs, resume=False, ordered_mode=False, **kwargs):
        entry = ordered if ordered_mode else shuffled
        config = self.ordered_config if ordered_mode else self.config
        with patch.object(ordered, "MedSAM2SliceModel", TinyAdapter), contextlib.redirect_stdout(io.StringIO()):
            entry.run_training(self.root, config, self.root / name, torch.device("cpu"),
                               epochs=epochs, resume=resume, medsam2_repo=self.repo, **kwargs)
        return load_checkpoint(self.root / name / "last.pt")

    def test_config_requires_explicit_shuffled_policy_and_original_validation(self):
        original = json.loads(self.config.read_text())
        self.assertEqual(shuffled.load_training_config(self.config)["batch_size"], 16)
        for changes in ({"patient_window": 4}, {"patient_window": True}, {"sampler": "random_with_replacement"},
                        {"data_order": engine.TRAINING_DATA_ORDER}, {"batch_size": 0},
                        {"learning_rate": -1.0}, {"spatial_preprocessing": "other"}):
            self.config.write_text(json.dumps({**original, **changes}))
            with self.assertRaises(ValueError):
                shuffled.load_training_config(self.config)

    def test_real_trainer_records_order_and_matches_planned_slice_reads(self):
        observed = []
        original = NativeDwiSliceDataset.__getitem__

        def record(dataset, index):
            item = original(dataset, index)
            if dataset.split == "train":
                observed.append((item["subject"], item["slice_id"]))
            return item

        dataset = NativeDwiSliceDataset(self.root, split="train", spatial="letterbox_512_v1")
        expected = []
        sampler = PatientSliceSampler(dataset, seed=42, patient_window=1)
        for epoch in (0, 1):
            sampler.set_epoch(epoch)
            expected.extend(dataset.slice_index[i] for i in sampler)
        with patch.object(NativeDwiSliceDataset, "__getitem__", record):
            state = self.run_training("shuffled", 2)
        self.assertEqual(observed, expected)
        self.assertEqual(state["settings"]["data_order"], shuffled.DATA_ORDER)
        self.assertEqual(state["settings"]["patient_window"], 1)
        self.assertEqual(state["settings"]["batch_size"], 16)
        self.assertIn("train_shuffled.py", state["source_code_hashes"])
        snap = json.loads((self.root / "shuffled/config_snapshot/effective_training_config.json").read_text())
        self.assertEqual(snap["sampler"], shuffled.SAMPLER_NAME)
        self.assertTrue((self.root / "shuffled/code_snapshot/train_shuffled.py").is_file())
        for row in state["history"]:
            self.assertEqual(row["training"]["slices"], 4)
            self.assertEqual(row["training"]["optimizer_updates"], 2)
            self.assertEqual(row["validation"]["slices"], 4)

    def test_resume_and_pending_validation_match_uninterrupted_training(self):
        full = self.run_training("full", 2)
        self.run_training("resumed", 1)
        resumed = self.run_training("resumed", 2, resume=True)
        with patch.object(ordered, "validate_patients", side_effect=RuntimeError("validation interrupted")):
            with self.assertRaisesRegex(RuntimeError, "validation interrupted"):
                self.run_training("pending", 1)
        self.assertEqual(load_checkpoint(self.root / "pending/last.pt")["status"], "validation_pending")
        pending = self.run_training("pending", 2, resume=True)
        for state in (resumed, pending):
            for key in ("model_state", "optimizer_state", "rng_state", "callback_state"):
                fixtures.assert_same(self, full[key], state[key])
            self.assertEqual([row["epoch"] for row in state["history"]], [1, 2])

    def test_cannot_resume_between_ordered_and_shuffled_or_change_batch(self):
        for source_ordered in (False, True):
            name = "ordered" if source_ordered else "shuffled"
            self.run_training(name, 1, ordered_mode=source_ordered)
            checkpoint = self.root / name / "last.pt"
            before = checkpoint.read_bytes()
            with self.assertRaisesRegex(ValueError, "Resume settings"):
                self.run_training(name, 2, resume=True, ordered_mode=not source_ordered)
            self.assertEqual(checkpoint.read_bytes(), before)
        with self.assertRaisesRegex(ValueError, "Resume settings"):
            self.run_training("shuffled", 2, resume=True, batch_size=8)

    def test_adapters_restore_on_success_and_failure_and_ordered_resume_still_works(self):
        before = ordered.load_training_config, ordered.train_one_epoch, ordered.TRAINING_SOURCES, engine.make_training_loader
        self.run_training("good", 1)
        self.assertEqual(before, (ordered.load_training_config, ordered.train_one_epoch,
                                  ordered.TRAINING_SOURCES, engine.make_training_loader))
        with patch.object(TinyAdapter, "forward", side_effect=RuntimeError("forward interrupted")):
            with self.assertRaisesRegex(RuntimeError, "forward interrupted"):
                self.run_training("bad", 1)
        self.assertEqual(before, (ordered.load_training_config, ordered.train_one_epoch,
                                  ordered.TRAINING_SOURCES, engine.make_training_loader))
        self.run_training("legacy", 1, ordered_mode=True)
        restored = self.run_training("legacy", 2, resume=True, ordered_mode=True)
        self.assertEqual(restored["settings"]["data_order"], engine.TRAINING_DATA_ORDER)

    def test_check_order_does_not_read_images_or_construct_a_model(self):
        with patch.object(NativeDwiSliceDataset, "__getitem__", side_effect=AssertionError("image read")):
            report = shuffled.check_order(self.root, self.config, batch_size=16)
        self.assertEqual(report["slices"], 4)
        self.assertEqual(report["updates"], 2)
        self.assertFalse(report["images_loaded"])


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
