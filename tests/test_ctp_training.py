"""Check shared CTP sampling, full-volume validation, and DWI warm starts."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np
import torch

from test_medsam2_training import TinyAdapter
from dwi_segmentation import train_ctp as trainer
from dwi_segmentation.ctp_dataset import MANIFEST_FILE, SPLIT_FILE, NativeCtpSliceDataset, prepare_manifest
from dwi_segmentation.medsam2 import MODEL_CONFIG
from dwi_segmentation.utils import file_hashes, load_checkpoint


PROJECT = Path(__file__).resolve().parents[1]


class CtpChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.data = self.root / "derivatives"
        self.config = PROJECT / "configs" / trainer.DEFAULT_CONFIG
        configs = self.root / "configs"
        configs.mkdir()
        groups = {"train": ["train_case"], "validation": ["val_case"], "test": ["held_out_case"]}
        split_path = configs / SPLIT_FILE
        split_path.write_text(json.dumps({"seed": 42, "subject_ids": groups}), encoding="utf-8")
        affine = np.diag([-1., 1., -2., 1.])
        for subject in groups["train"] + groups["validation"]:
            maps = self.data / subject / "ses-01" / "perfusion-maps"
            labels = self.data / subject / "ses-02"
            maps.mkdir(parents=True)
            labels.mkdir()
            cbf = np.zeros((16, 20, 3), dtype=np.float32)
            cbv = np.zeros_like(cbf)
            cbf[2:12, 2:15, 2] = 6.
            cbv[2:12, 2:15, 2] = 10.
            cbv[3:10, 3:13, 1] = 2.
            if subject == "train_case":
                cbf[3:10, 3:13, 1] = 5.
                cbv[3:10, 3:13, 0] = 3.
            cbf[0, 0, 0] = np.nan
            cbf[0, 1, 0] = -1.
            for name, values in (("cbf", cbf), ("cbv", cbv)):
                nib.save(nib.Nifti1Image(values, affine), maps / f"{subject}_ses-01_space-ncct_{name}.nii.gz")
            mask = np.zeros_like(cbf, dtype=np.uint8)
            mask[5, 5, (0, 2)] = 1
            nib.save(nib.Nifti1Image(mask, affine), labels / f"{subject}_ses-02_space-ncct_lesion-msk.nii.gz")
        with redirect_stdout(io.StringIO()):
            self.summary = prepare_manifest(self.root, self.data)
        self.repo = self.root / "upstream"
        yaml = self.repo / "sam2" / MODEL_CONFIG
        yaml.parent.mkdir(parents=True)
        yaml.write_text("synthetic upstream config\n", encoding="utf-8")
        self.initial = self.root / "dwi_best.pt"
        cfg = trainer._training_config(self.config)
        model = TinyAdapter()
        torch.save({
            "format_version": 1, "status": "complete", "epoch": 3, "best_epoch": 3, "best_mean_iou": 0.5,
            "settings": {**cfg, "loss": {"name": "BCE_plus_GDL"}},
            "source_config_hashes": file_hashes([split_path]), "model_state": model.state_dict(),
        }, self.initial)

    def dataset(self, modality, split):
        return NativeCtpSliceDataset(self.root, split=split, modality=modality, data_root=self.data)

    def test_same_training_index_and_full_validation_with_zero_input_lesion(self):
        cbf, cbv = (self.dataset(modality, "train") for modality in ("cbf", "cbv"))
        self.assertEqual(cbf.slice_index, [("train_case", 0), ("train_case", 1)])
        self.assertEqual(cbf.slice_index, cbv.slice_index)
        self.assertFalse(torch.equal(cbf[1]["image"], cbv[1]["image"]))
        validation = self.dataset("cbf", "validation")
        self.assertEqual(len(validation), 3)
        self.assertEqual(validation.common_slice_ids["val_case"], [0])
        example = validation[2]
        self.assertEqual(tuple(example["image"].shape), (1, 512, 512))
        self.assertTrue(example["zero_input"])
        self.assertEqual(example["reference_pixels"], 1)
        self.assertEqual(self.summary["validation"]["common_slices"], 1)

    def test_warm_start_full_validation_and_resume_without_dwi_file(self):
        run = self.root / "cbf_run"
        options = {"data_root": self.data, "batch_size": 2, "medsam2_repo": self.repo}
        with patch.object(trainer, "MedSAM2SliceModel", TinyAdapter), redirect_stdout(io.StringIO()):
            trainer.run_training(self.root, self.config, run, torch.device("cpu"), modality="cbf",
                                 dwi_checkpoint=self.initial, epochs=1, **options)
            state = load_checkpoint(run / "last.pt")
            self.assertEqual(state["settings"]["ctp"]["initialization"]["epoch"], 3)
            self.assertEqual(state["settings"]["loss"]["name"], "BCE_plus_GDL")
            self.assertEqual(set(state["source_config_hashes"]), {SPLIT_FILE, MANIFEST_FILE})
            validation = state["history"][0]["validation"]
            self.assertEqual(validation["slices"], 3)
            self.assertEqual(validation["common_coverage"]["slices"], 1)
            self.assertEqual(validation["common_coverage"]["reference_voxels_outside"], 1)
            self.initial.rename(self.root / "moved_dwi.pt")
            with self.assertRaisesRegex(ValueError, "same modality"):
                trainer.run_training(self.root, self.config, run, torch.device("cpu"), modality="cbv",
                                     epochs=2, resume=True, **options)
            trainer.run_training(self.root, self.config, run, torch.device("cpu"), modality="cbf",
                                 epochs=2, resume=True, **options)
        self.assertEqual(load_checkpoint(run / "last.pt")["epoch"], 2)


if __name__ == "__main__":
    unittest.main()
