"""MedSAM2 fixed-size geometry, patient batching and source-grid evaluation checks."""

import contextlib
import io
import math
from pathlib import Path
import sys
import unittest

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dwi_segmentation.dataset import NativeDwiSliceDataset
from dwi_segmentation.engine import make_training_loader, validate_patients
from dwi_segmentation.loss import bce_dice_loss, make_valid_mask
from dwi_segmentation.medsam2 import MedSAM2SliceModel, default_repo
from dwi_segmentation.spatial import (
    letterbox_geometry, letterbox_pair, restore_source_grid, spatial_preprocessing_settings,
)
import test_medsam2_training as fixtures


PROJECT = Path(__file__).resolve().parents[1]


class SpatialChecks(unittest.TestCase):
    def test_real_shapes_preserve_aspect_ratio_and_fit_512(self):
        for source, resized in [((595, 512), (512, 441)), ((686, 512), (512, 382)),
                                ((512, 512), (512, 512)), ((400, 300), (400, 300))]:
            with self.subTest(source=source):
                geometry = letterbox_geometry(source)
                self.assertEqual(geometry["resized_hw"], resized)
                left, right, top, bottom = geometry["padding"]
                self.assertEqual(resized[0] + top + bottom, 512)
                self.assertEqual(resized[1] + left + right, 512)
                self.assertLessEqual(abs(top - bottom), 1)
                self.assertLessEqual(abs(left - right), 1)

    def test_small_inputs_are_padded_without_upscaling_or_changing_labels(self):
        image = np.full((400, 300), 0.4, dtype=np.float32)
        target = np.zeros_like(image, dtype=np.uint8)
        target[73, 89] = 1
        saved_image, saved_target = image.copy(), target.copy()
        processed, label, metadata = letterbox_pair(image, target)
        self.assertEqual(tuple(processed.shape), (1, 512, 512))
        self.assertEqual(tuple(label.shape), (1, 512, 512))
        self.assertEqual(metadata["padding"], (106, 106, 56, 56))
        np.testing.assert_array_equal(image, saved_image)
        np.testing.assert_array_equal(target, saved_target)
        np.testing.assert_array_equal(processed[0, 56:456, 106:406].numpy(), image)
        self.assertEqual(int(label.sum()), 1)
        self.assertEqual(float(label[0, 56 + 73, 106 + 89]), 1.0)
        valid = make_valid_mask(processed[None], torch.tensor([metadata["padding"]]))
        self.assertEqual(int(torch.count_nonzero(processed[None][~valid])), 0)

    def test_downscaled_image_and_binary_mask_stay_aligned(self):
        reference = np.zeros((1024, 512), dtype=np.uint8)
        reference[200:400, 100:300] = 1
        image = reference.astype(np.float32)
        processed, target, metadata = letterbox_pair(image, reference)
        self.assertEqual(metadata["resized_hw"], (512, 256))
        self.assertEqual(metadata["padding"], (128, 128, 0, 0))
        self.assertEqual(set(torch.unique(target).tolist()), {0.0, 1.0})
        expected = torch.zeros_like(target)
        expected[:, 100:200, 178:278] = 1
        torch.testing.assert_close(target, expected, rtol=0, atol=0)
        self.assertGreater(float(processed[0, 150, 228]), 0.99)

    def test_inverse_geometry_removes_padding_before_resize_and_threshold(self):
        geometry = letterbox_geometry((686, 512))
        logits = torch.full((512, 512), 100.0, requires_grad=True)
        left, right, top, bottom = geometry["padding"]
        with torch.no_grad():
            logits[top:512-bottom, left:512-right] = -3.0
        restored = restore_source_grid(logits, geometry["padding"], geometry["source_hw"],
                                       geometry["resized_hw"])
        self.assertEqual(tuple(restored.shape), (686, 512))
        torch.testing.assert_close(restored, torch.full_like(restored, -3.0), rtol=0, atol=1e-6)
        restored.sum().backward()
        valid = make_valid_mask(logits[None, None], torch.tensor([geometry["padding"]]))[0, 0]
        self.assertEqual(int(torch.count_nonzero(logits.grad[~valid])), 0)
        self.assertTrue(torch.isfinite(logits.grad).all())


class BatchedLossChecks(unittest.TestCase):
    def test_mixed_empty_and_positive_slices_use_mean_per_image_and_ignore_padding(self):
        logits = torch.zeros(2, 1, 4, 4, requires_grad=True)
        target = torch.zeros_like(logits)
        target[0, 0, 1, 1:3] = 1
        valid = make_valid_mask(logits, torch.tensor([[1, 1, 1, 1], [0, 0, 0, 0]]))
        total, bce, dice = bce_dice_loss(logits, target, valid, empty_target_dice="skip")
        self.assertAlmostEqual(float(bce.detach()), math.log(2), places=6)
        self.assertAlmostEqual(float(dice.detach()), 0.2, places=6)
        self.assertAlmostEqual(float(total.detach()), math.log(2) + 0.2, places=6)
        total.backward()
        self.assertEqual(int(torch.count_nonzero(logits.grad[~valid])), 0)
        self.assertTrue((logits.grad[1] > 0).all())

    def test_all_empty_batch_retains_bce_gradients(self):
        logits = torch.zeros(2, 1, 8, 8, requires_grad=True)
        total, bce, dice = bce_dice_loss(logits, torch.zeros_like(logits), empty_target_dice="skip")
        self.assertEqual(float(dice.detach()), 0.0)
        self.assertGreater(float(bce.detach()), 0.0)
        total.backward()
        self.assertTrue((logits.grad > 0).all())


class PatientBatchChecks(unittest.TestCase):
    def test_batch_two_keeps_patient_boundaries_and_partial_batches(self):
        dataset = fixtures.SliceMetadataDataset()
        loader = make_training_loader(dataset, batch_size=2)
        batches = list(loader)
        self.assertEqual([len(batch["subject"]) for batch in batches], [2, 1, 1, 2])
        self.assertTrue(all(len(set(batch["subject"])) == 1 for batch in batches))
        actual = [(subject, int(z)) for batch in batches
                  for subject, z in zip(batch["subject"], batch["slice_id"])]
        self.assertEqual(actual, dataset.slice_index)

    def test_batch_sixteen_is_supported_without_dropping_short_patients(self):
        dataset = fixtures.SliceMetadataDataset()
        dataset.slice_index = ([("patient-b", z) for z in range(17)]
                               + [("patient-a", 1), ("patient-c", 0), ("patient-c", 3)])
        loader = make_training_loader(dataset, batch_size=16)
        self.assertEqual([len(batch["subject"]) for batch in loader], [16, 1, 1, 2])

    def test_invalid_batch_sizes_are_rejected(self):
        for size in (0, -1, True, 1.5):
            with self.subTest(size=size), self.assertRaises(ValueError):
                make_training_loader(fixtures.SliceMetadataDataset(), batch_size=size)


class SourceReferenceDataset(torch.utils.data.Dataset):
    def __init__(self):
        self.split, self.subjects = "validation", ["synthetic"]
        self.slice_index = [("synthetic", 0), ("synthetic", 1)]
        self.config = {"prediction_probability_threshold": 0.5}
        self.spatial_config = spatial_preprocessing_settings("letterbox_512_v1")
        self.reference = np.zeros((512, 686, 2), dtype=np.uint8)
        self.reference[1, 1, 0] = 1  # This pixel is omitted by nearest-exact downsampling.
        self.image = np.full(self.reference.shape, 0.4, dtype=np.float32)
        self.plans = {"synthetic": {"native_shape": self.reference.shape,
                                     "reoriented_shape": self.reference.shape,
                                     "inverse_transform": np.array([[0, 1], [1, 1], [2, 1]])}}
        self.volume_cache = {}

    def __len__(self):
        return len(self.slice_index)

    def _get_volume(self, subject):
        return self.image, self.reference, (0.0, 1.0)

    def __getitem__(self, index):
        subject, z = self.slice_index[index]
        image, target, geometry = letterbox_pair(self.image[:, :, z].T, self.reference[:, :, z].T)
        return {"subject": subject, "slice_id": z, "image": image, "target": target,
                **{key: torch.tensor(geometry[key], dtype=torch.int64)
                   for key in ("source_hw", "resized_hw", "padding")}}


class SourceGridValidationChecks(unittest.TestCase):
    def test_metrics_use_original_reference_even_when_resized_target_loses_a_pixel(self):
        dataset = SourceReferenceDataset()
        self.assertEqual(int(dataset[0]["target"].sum()), 0)
        self.assertEqual(int(dataset.reference.sum()), 1)
        model = fixtures.TinyAdapter()
        with torch.no_grad():
            model.head.weight.zero_()
            model.head.bias.fill_(-20)
        with contextlib.redirect_stdout(io.StringIO()):
            result = validate_patients(model, dataset, torch.device("cpu"), "skip", batch_size=2)
        self.assertEqual(result["slices"], 2)
        self.assertEqual(result["mean_patient_iou"], 0.0)
        self.assertEqual(result["mean_patient_dice"], 0.0)
        self.assertFalse(result["patients"][0]["empty_reference"])


@unittest.skipUnless(default_repo().exists() and (PROJECT / "pretrained_ckpt/MedSAM2_2411.pt").exists(),
                     "Pinned upstream code and official checkpoint required")
class OfficialBatchChecks(unittest.TestCase):
    def test_batch_two_matches_individual_predictions_and_has_finite_gradients(self):
        torch.manual_seed(42)
        model = MedSAM2SliceModel(PROJECT / "pretrained_ckpt/MedSAM2_2411.pt",
                                  spatial_preprocessing="letterbox_512_v1").eval()
        image = torch.rand(2, 1, 512, 512)
        with torch.no_grad():
            batched = model(image)
            individual = torch.cat([model(image[index:index + 1]) for index in range(2)])
        self.assertEqual(tuple(batched.shape), (2, 1, 512, 512))
        torch.testing.assert_close(batched, individual, rtol=1e-4, atol=2e-4)
        target = torch.zeros_like(image)
        target[0, 0, 250:260, 250:260] = 1
        loss, _, _ = bce_dice_loss(model(image), target, empty_target_dice="skip")
        loss.backward()
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        with self.assertRaisesRegex(ValueError, "512 x 512"):
            model(torch.zeros(2, 1, 48, 64))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
