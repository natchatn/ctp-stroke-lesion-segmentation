"""Check native-grid round trips, coverage, and optional reference alignment."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import nibabel as nib
import numpy as np

from dwi_segmentation.case_export import export_paired_case
from dwi_segmentation.ctp_viewer import PairedCtpCase
from dwi_segmentation.dataset import plan_ras_orientation


class CaseExportTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        # Superior is native axis 0 in reverse order. In-plane axes are non-square.
        self.native_affine = np.array([[0, -1, 0, 12], [0, 0, 1, 20], [-2, 0, 0, 6], [0, 0, 0, 1]])
        self.source = nib.Nifti1Image(np.zeros((3, 4, 5), dtype=np.float32), self.native_affine)
        self.plan = plan_ras_orientation(self.source)

    def test_round_trip_distinguishes_skipped_and_empty_processed_slices(self):
        prediction = np.zeros((4, 5, 3), dtype=np.uint8)
        prediction[3, 1, 0] = prediction[1, 2, 0] = 1
        reference = np.zeros_like(prediction)
        reference[3, 1, 0] = reference[0, 1, 2] = 1
        case = {
            "subject": "sub-stroke0001", "prediction": prediction,
            "source_plan": self.plan, "source_cbv": self.source,
            "processed": np.array([True, True, False]), "shared_slices": [0, 1],
            "reference": reference, "reference_unavailable": None,
            "checkpoint": {"epoch": 25}, "preprocessing": {}, "threshold": 0.5, "split_sha256": "test",
        }
        mask_path, report_path = export_paired_case(self.root, case)
        mask = nib.load(mask_path)
        native = np.asanyarray(mask.dataobj)
        self.assertEqual(mask.shape, self.source.shape)
        np.testing.assert_array_equal(mask.affine, self.source.affine)
        self.assertEqual(native.dtype, np.uint8)
        self.assertEqual(native[2, 0, 1], 1)
        np.testing.assert_array_equal(np.asanyarray(nib.as_closest_canonical(mask).dataobj), prediction)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        coverage = report["coverage"]
        self.assertEqual(coverage["ras_z_axis_in_native_array"], 0)
        self.assertFalse(coverage["ras_z_increases_with_native_index"])
        self.assertEqual(coverage["unprocessed_ras_slices"], [2])
        self.assertEqual(coverage["processed_without_predicted_lesion_ras_slices"], [1])
        self.assertFalse(report["scores"]["full"]["available"])
        self.assertNotIn("dice", report["scores"]["full"])
        self.assertEqual(report["scores"]["shared"]["dice"], 2 / 3)
        self.assertEqual(report["scores"]["shared"]["iou"], 1 / 2)

    def test_reference_can_be_reoriented_but_must_share_the_cbv_grid(self):
        path = self.root / "reference.nii.gz"
        case = PairedCtpCase(self.source, self.plan, (), None, {}, path, [])
        self.assertEqual(case.load_reference(), (None, "MRI reference file is missing."))
        reference = np.zeros(self.plan["reoriented_shape"], dtype=np.uint8)
        reference[1, 2, 0] = 1
        affine = self.plan["reoriented_affine"].copy()
        nib.save(nib.Nifti1Image(reference, affine), path)
        aligned, reason = case.load_reference()
        self.assertIsNone(reason)
        np.testing.assert_array_equal(aligned, reference)
        affine[0, 3] += 1
        nib.save(nib.Nifti1Image(reference, affine), path)
        self.assertEqual(case.load_reference(), (None, "MRI reference is not aligned to the CBV grid."))
