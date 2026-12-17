"""Source-resolution DWI slices with separate follow-up infarct targets."""

import json
from collections import OrderedDict
from itertools import product, zip_longest
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler, Subset

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dwi_segmentation.normalization import BrainNormalization, normalization_settings
from dwi_segmentation.spatial import letterbox_pair, spatial_preprocessing_settings


def review_dwi_pair_geometry(case_id, image_obj, reference_obj):
    """Apply the geometry rules and two exceptions reviewed in the notebook."""
    assert image_obj.ndim == reference_obj.ndim == 3, "Expected two 3D volumes."
    assert image_obj.shape == reference_obj.shape, "Different DWI/reference shapes."
    assert np.isfinite(image_obj.affine).all() and np.isfinite(reference_obj.affine).all()
    dwi_orientation = nib.orientations.io_orientation(image_obj.affine)
    mask_orientation = nib.orientations.io_orientation(reference_obj.affine)
    assert np.isfinite(dwi_orientation).all()
    assert np.array_equal(dwi_orientation, mask_orientation), "Different axis orientations."

    image_unit = image_obj.header.get_xyzt_units()[0]
    reference_unit = reference_obj.header.get_xyzt_units()[0]
    strict_match = np.allclose(image_obj.affine, reference_obj.affine, rtol=0, atol=1e-5)
    notes = []
    assert image_unit == "mm", "DWI spatial unit requires review."
    if reference_unit != "mm":
        assert case_id == "sub-stroke0016" and reference_unit == "unknown", "Unexpected mask unit."
        assert np.array_equal(image_obj.affine, reference_obj.affine), "Changed unit-inference geometry."
        notes.append("Mask mm inferred from exactly identical paired DWI geometry; source header is unchanged.")

    corners = np.array(list(product(*[(0, n - 1) for n in image_obj.shape])), dtype=float)
    dwi_points = nib.affines.apply_affine(image_obj.affine, corners)
    mask_points = nib.affines.apply_affine(reference_obj.affine, corners)
    displacement = float(np.linalg.norm(dwi_points - mask_points, axis=1).max())
    assert displacement <= 0.01, "Paired corner displacement exceeds 0.01 mm."
    if not strict_match:
        assert case_id == "sub-stroke0162", "Unexpected affine mismatch."
        assert reference_unit == "mm"
        notes.append("Known qform/sform discrepancy accepted within 0.01 mm; no mask resampling.")

    return {
        "subject": case_id,
        "shape": list(image_obj.shape),
        "dwi_unit": image_unit,
        "reference_unit": reference_unit,
        "strict_affine_match": bool(strict_match),
        "max_corner_displacement_mm": displacement,
        "dwi_qform_sform_codes": [int(image_obj.header["qform_code"]), int(image_obj.header["sform_code"])],
        "reference_qform_sform_codes": [int(reference_obj.header["qform_code"]), int(reference_obj.header["sform_code"])],
        "notes": notes,
    }


def plan_ras_orientation(image_obj):
    """Reorder/flip axes without interpolation and record the inverse transform."""
    native_orientation = nib.orientations.io_orientation(image_obj.affine)
    target_orientation = nib.orientations.axcodes2ornt(("R", "A", "S"))
    transform = nib.orientations.ornt_transform(native_orientation, target_orientation)
    return {
        "native_shape": image_obj.shape,
        "native_affine": image_obj.affine.copy(),
        "transform": transform,
        "inverse_transform": nib.orientations.ornt_transform(target_orientation, native_orientation),
        "reoriented_shape": tuple(image_obj.shape[int(axis)] for axis in np.argsort(transform[:, 0])),
        "reoriented_affine": image_obj.affine @ nib.orientations.inv_ornt_aff(transform, image_obj.shape),
    }


def dwi_normalization_limits(volume, percentiles, support_mask=None):
    """Estimate DWI limits, optionally within a reviewed binary support mask.

    The mask selects statistics only; normalization still receives the complete
    source slice. Existing callers retain the all-positive-voxel baseline.
    """
    assert volume.ndim == 3 and np.isfinite(volume).all()
    support = volume > 0
    if support_mask is not None:
        mask = np.asarray(support_mask)
        if (mask.shape != volume.shape or not np.isfinite(mask).all()
                or not ((mask == 0) | (mask == 1)).all()):
            raise ValueError("Normalization support must be a binary mask on the exact DWI grid.")
        support &= mask.astype(bool)
    positive = volume[support]
    assert positive.size, "DWI has no positive values."
    low, high = np.percentile(positive, percentiles)
    assert high > low, "Review a constant DWI normalization range."
    return float(low), float(high)


def normalize_dwi_slice(image_slice, limits):
    """Normalize a copy; the source medical array is unchanged."""
    low, high = limits
    values = np.array(image_slice, dtype=np.float32, copy=True)
    values = (values - low) / (high - low)
    return np.clip(values, 0.0, 1.0).astype(np.float32, copy=False)


def contrast_preprocessing_settings(policy=None):
    """Versioned deterministic preprocessing, shared by every data split."""
    if policy is None or isinstance(policy, str) and policy == "none":
        return None
    config = {
        "name": "smooth_v1", "target_span": 0.60, "max_gain": 1.50,
        "percentiles": [5, 50, 95], "min_positive_pixels": 64,
        "min_span": 1e-6, "median_endpoint_margin": 1e-6,
        "support": "positive_normalized_source_slice",
        "curve": "median_anchored_log_odds_expansion",
        "order": "after_volume_normalization_before_padding_and_augmentation",
        "precision": "float64_curve_then_float32_interior_bounds",
        "preserve_zero_and_one": True, "target_unchanged": True,
        "scope": "train_validation_inference",
    }
    if policy == "smooth_v1" or isinstance(policy, dict) and policy == config:
        return config
    raise ValueError("Unknown or changed contrast preprocessing policy; expected smooth_v1.")


def adjust_dwi_contrast(image_slice, policy="smooth_v1"):
    """Expand narrow intensity spans without using a reference or changing geometry."""
    config = contrast_preprocessing_settings(policy)
    source = np.array(image_slice, dtype=np.float32, copy=True)
    if (source.ndim != 2 or not np.isfinite(source).all()
            or not ((source >= 0) & (source <= 1)).all()):
        raise ValueError("Expected a finite normalized 2D image in [0, 1].")
    if config is None:
        return source
    values = source[source > 0]
    if values.size < config["min_positive_pixels"]:
        return source
    p05, center, p95 = np.percentile(values, config["percentiles"])
    span = p95 - p05
    margin = config["median_endpoint_margin"]
    if (span <= config["min_span"] or span >= config["target_span"]
            or center <= margin or center >= 1 - margin):
        return source
    gain = min(config["max_gain"], config["target_span"] / span)
    interior = (source > 0) & (source < 1)
    values = source[interior].astype(np.float64)
    anchor = np.log(center) - np.log1p(-center)
    expanded = anchor + gain * (np.log(values) - np.log1p(-values) - anchor)
    changed = 1 / (1 + np.exp(-expanded))
    low = np.nextafter(np.float32(0), np.float32(1))
    high = np.nextafter(np.float32(1), np.float32(0))
    source[interior] = np.clip(changed.astype(np.float32), low, high)
    return source


def intensity_augmentation_settings(policy=None):
    """Keep the optional training transform separate from frozen preprocessing."""
    if policy in (None, "none"):
        return None
    if policy != "intensity_v1":
        raise ValueError("Unknown intensity augmentation policy.")
    return {
        "name": "intensity_v1", "probability": 0.5,
        "brightness_range": [0.9, 1.1], "contrast_range": [0.9, 1.1],
        "contrast_center": "mean_positive_normalized_dwi",
        "order": "contrast_then_brightness_then_clip_0_1",
        "preserve_zero_background": True, "target_unchanged": True,
        "randomness": "cpu_generator_seed_plus_epoch_times_dataset_length_plus_index",
    }


def adjust_dwi_intensity(image, brightness=1.0, contrast=1.0):
    """Transform a normalized image copy; never use the reference mask."""
    if image.dtype != torch.float32 or image.ndim != 3 or image.shape[0] != 1:
        raise ValueError("Expected a float32 image with shape (1, H, W).")
    if not torch.isfinite(image).all() or not ((image >= 0) & (image <= 1)).all():
        raise ValueError("Expected finite normalized values in [0, 1].")
    if not all(np.isfinite(v) and v > 0 for v in (brightness, contrast)):
        raise ValueError("Brightness and contrast factors must be finite and positive.")
    if brightness == contrast == 1.0:
        return image.clone()
    support = image > 0
    if not support.any():
        return image.clone()
    center = image[support].mean()
    changed = ((image - center) * contrast + center) * brightness
    return torch.where(support, changed.clamp(0.0, 1.0), torch.zeros_like(image))


def pad_pair_without_resize(image_slice, reference_slice, multiple=16):
    """Apply identical centered zero padding to image and target."""
    assert image_slice.ndim == reference_slice.ndim == 2
    assert image_slice.shape == reference_slice.shape
    assert np.isfinite(image_slice).all() and np.isfinite(reference_slice).all()
    assert ((image_slice >= 0) & (image_slice <= 1)).all()
    assert ((reference_slice == 0) | (reference_slice == 1)).all()
    assert isinstance(multiple, int) and multiple > 0

    h, w = image_slice.shape
    padded_h = ((h + multiple - 1) // multiple) * multiple
    padded_w = ((w + multiple - 1) // multiple) * multiple
    top = (padded_h - h) // 2
    bottom = padded_h - h - top
    left = (padded_w - w) // 2
    right = padded_w - w - left
    padding = (left, right, top, bottom)
    image = torch.from_numpy(np.array(image_slice, dtype=np.float32, copy=True))[None]
    target = torch.from_numpy(np.array(reference_slice, dtype=np.float32, copy=True))[None]
    padded_image = F.pad(image, padding)
    padded_target = F.pad(target, padding)
    torch.testing.assert_close(padded_image[:, top:top+h, left:left+w], image, rtol=0, atol=0)
    torch.testing.assert_close(padded_target[:, top:top+h, left:left+w], target, rtol=0, atol=0)
    assert int(torch.count_nonzero(padded_target)) == int(np.count_nonzero(reference_slice))
    metadata = {"source_hw": (h, w), "padded_hw": (padded_h, padded_w), "padding": padding}
    return padded_image, padded_target, metadata


class NativeDwiSliceDataset(Dataset):
    """Load one source-resolution slice using the recorded patient split."""

    def __init__(self, project_root, split="train", cache_size=1, augmentation=None,
                 contrast=None, normalization=None, normalization_cohort=None, spatial=None):
        self.spatial_config = spatial_preprocessing_settings(spatial)
        self.normalization_config = normalization_settings(normalization)
        if self.normalization_config is None and normalization_cohort is not None:
            raise ValueError("A brain mask cohort requires an explicit brain normalization policy.")
        self.brain_normalization = (BrainNormalization(project_root, self.normalization_config, normalization_cohort)
                                    if self.normalization_config is not None else None)
        self.contrast_config = contrast_preprocessing_settings(contrast)
        self.augmentation_config = intensity_augmentation_settings(augmentation)
        if self.augmentation_config is not None and split != "train":
            raise ValueError("Intensity augmentation is restricted to the training split.")
        self.augmentation_epoch = 0
        self.augmentation_seed = 42
        configs = Path(project_root) / "configs"
        self.config = json.loads((configs / "dwi_preprocessing_native_baseline.json").read_text(encoding="utf-8"))
        split_record = json.loads((configs / "dwi_patient_split_seed42.json").read_text(encoding="utf-8"))
        geometry = json.loads((configs / "dwi_geometry_review.json").read_text(encoding="utf-8"))
        self._check_config()
        assert split in ("train", "validation", "test")
        assert cache_size > 0
        assert geometry["version"] == 1 and not geometry["issues"]
        groups = split_record["subject_ids"]
        assert set(groups) == {"train", "validation", "test"}
        all_subjects = [case_id for subjects in groups.values() for case_id in subjects]
        assert len(all_subjects) == len(set(all_subjects)), "Patient split overlaps."
        self.split = split
        self.subjects = list(groups[split])
        assert self.subjects, "Empty patient split."
        self.geometry_reviews = {row["subject"]: row for row in geometry["rows"]}
        self.pairs = {}
        self.plans = {}
        self.cache_size = cache_size
        self.volume_cache = OrderedDict()

        # Read headers and file metadata, not complete medical arrays.
        for case_id in self.subjects:
            reviewed = self.geometry_reviews[case_id]
            assert len(reviewed["files"]) == 2
            image_path, reference_path = [Path(row["path"]) for row in reviewed["files"]]
            assert image_path.name == f"{case_id}_ses-02_space-ncct_dwi.nii.gz"
            assert reference_path.name == f"{case_id}_ses-02_space-ncct_lesion-msk.nii.gz"
            self.pairs[case_id] = (image_path, reference_path)
            self._check_files(case_id)
            image_obj = nib.load(image_path)
            reference_obj = nib.load(reference_path)
            self._check_geometry(case_id, image_obj, reference_obj)
            self.plans[case_id] = plan_ras_orientation(image_obj)

        if split == "train":
            manifest = json.loads((configs / "dwi_native_training_slices_seed42.json").read_text(encoding="utf-8"))
            assert manifest["version"] == 1
            assert manifest["split_seed"] == split_record["seed"]
            assert manifest["training_subject_ids"] == self.subjects
            assert manifest["selection_rule"] == self.config["training_slice_selection"]
            rules = {key: self.config[key] for key in (
                "orientation", "normalization", "percentiles", "tensor_dtype", "resize", "padding_multiple"
            )}
            assert manifest["input_audit_rules"] == rules, "Training slice audit used different preprocessing."
            assert set(manifest["slice_ids_by_subject"]) == set(self.subjects)
            for case_id in self.subjects:
                plan = self.plans[case_id]
                fingerprint = manifest["source_fingerprints"][case_id]
                assert fingerprint["files"] == self.geometry_reviews[case_id]["files"]
                assert fingerprint["ras_shape"] == list(plan["reoriented_shape"])
                assert fingerprint["transform"] == plan["transform"].tolist()
                slice_ids = manifest["slice_ids_by_subject"][case_id]
                assert slice_ids and slice_ids == sorted(set(slice_ids))
                assert all(type(z) is int and 0 <= z < plan["reoriented_shape"][2] for z in slice_ids)
            # Reuse the audited DWI-only selection; never filter by target labels.
            self.slice_index = [
                (case_id, z) for case_id in self.subjects
                for z in manifest["slice_ids_by_subject"][case_id]
            ]
            assert len(self.slice_index) == manifest["total_selected_slices"]
        else:
            self.slice_index = [
                (case_id, z) for case_id in self.subjects
                for z in range(self.plans[case_id]["reoriented_shape"][2])
            ]

    def _check_config(self):
        expected = {
            "orientation": ["R", "A", "S"],
            "normalization": "per_volume_positive_dwi_percentiles",
            "percentiles": [1.0, 99.0], "input_range": [0.0, 1.0],
            "resize": None, "padding": "centered_zero_to_multiple", "padding_multiple": 16,
            "tensor_dtype": "float32", "planned_batch_size": 1, "status": "baseline_rules_recorded",
            "training_slice_selection": "normalized_dwi_has_nonzero_pixel",
            "validation_test_slice_selection": "all_source_slices",
            "evaluation_grid": "paired_source_grid_after_unpadding_and_inverse_orientation",
            "reference": "binary_follow_up_infarct_reference", "prediction_probability_threshold": 0.5,
        }
        assert self.config == expected, "Review changes to the recorded baseline rules before use."

    def _check_files(self, case_id):
        for path, recorded in zip(self.pairs[case_id], self.geometry_reviews[case_id]["files"]):
            stat = path.stat()
            current = {"path": str(path.resolve()), "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
            assert current == recorded, f"Stale geometry review for {case_id}; review the changed source files."

    def _check_geometry(self, case_id, image_obj, reference_obj):
        current = review_dwi_pair_geometry(case_id, image_obj, reference_obj)
        recorded = self.geometry_reviews[case_id]
        for key in ("shape", "dwi_unit", "reference_unit", "strict_affine_match", "notes"):
            assert current[key] == recorded[key], f"Geometry review differs for {case_id}: {key}"

    def __len__(self):
        return len(self.slice_index)

    def set_augmentation_epoch(self, epoch, seed):
        """Use a separate per-slice RNG without changing model or sampler randomness."""
        if type(epoch) is not int or epoch < 0 or type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Expected a non-negative epoch and a valid integer seed.")
        self.augmentation_epoch, self.augmentation_seed = epoch, seed

    def _augment_image(self, image, index):
        config = self.augmentation_config
        if config is None:
            return image
        generator = torch.Generator().manual_seed(
            self.augmentation_seed + self.augmentation_epoch * len(self) + index
        )
        if torch.rand((), generator=generator).item() >= config["probability"]:
            return image
        brightness = torch.empty(()).uniform_(*config["brightness_range"], generator=generator).item()
        contrast = torch.empty(()).uniform_(*config["contrast_range"], generator=generator).item()
        return adjust_dwi_intensity(image, brightness, contrast)

    def _get_volume(self, case_id):
        if case_id in self.volume_cache:
            self.volume_cache.move_to_end(case_id)
            return self.volume_cache[case_id]
        self._check_files(case_id)
        image_path, reference_path = self.pairs[case_id]
        image_obj, reference_obj = nib.load(image_path), nib.load(reference_path)
        self._check_geometry(case_id, image_obj, reference_obj)
        plan = self.plans[case_id]
        assert image_obj.shape == plan["native_shape"]
        assert np.allclose(image_obj.affine, plan["native_affine"], rtol=0, atol=1e-5)
        native_dwi = image_obj.get_fdata(dtype=np.float32, caching="unchanged")
        native_reference = np.asanyarray(reference_obj.dataobj)
        assert np.isfinite(native_reference).all()
        assert ((native_reference == 0) | (native_reference == 1)).all(), "Reference must be binary."
        ras_dwi = nib.orientations.apply_orientation(native_dwi, plan["transform"])
        ras_reference = nib.orientations.apply_orientation(native_reference.astype(np.uint8), plan["transform"])
        assert ras_dwi.shape == ras_reference.shape == plan["reoriented_shape"]
        limits = (self.brain_normalization.limits(case_id, image_path, image_obj, native_dwi)
                  if self.brain_normalization is not None
                  else dwi_normalization_limits(ras_dwi, self.config["percentiles"]))
        self._check_files(case_id)
        self.volume_cache[case_id] = (ras_dwi, ras_reference, limits)
        if len(self.volume_cache) > self.cache_size:
            self.volume_cache.popitem(last=False)
        return self.volume_cache[case_id]

    def __getitem__(self, index):
        case_id, slice_id = self.slice_index[index]
        dwi, reference, limits = self._get_volume(case_id)
        source_slice = dwi[:, :, slice_id].T
        reference_slice = reference[:, :, slice_id].T
        normalized = normalize_dwi_slice(source_slice, limits)
        if self.contrast_config is not None:
            normalized = adjust_dwi_contrast(normalized, self.contrast_config)
        if self.spatial_config is None:
            image, target, metadata = pad_pair_without_resize(
                normalized, reference_slice, self.config["padding_multiple"]
            )
        else:
            image, target, metadata = letterbox_pair(normalized, reference_slice)
        zero_input = int(torch.count_nonzero(image)) == 0
        reference_pixels = int(np.count_nonzero(reference_slice))
        assert not (zero_input and reference_pixels > 0), "Positive reference with zero model input; review preprocessing."
        if self.split == "train":
            audited_empty = (self.brain_normalization is not None and reference_pixels == 0
                             and slice_id in self.brain_normalization.manifest["patients"][case_id]["zero_input_slices"])
            assert not zero_input or audited_empty, "Selected training slice became zero without a reviewed empty target."
        image = self._augment_image(image, index)
        assert int(torch.count_nonzero(image)) > 0 or zero_input, "Augmentation erased the complete input."
        target_pixels = int(torch.count_nonzero(target))
        return {
            "image": image, "target": target, "subject": case_id, "slice_id": slice_id,
            "source_hw": torch.tensor(metadata["source_hw"], dtype=torch.int64),
            "resized_hw": torch.tensor(metadata.get("resized_hw", metadata["source_hw"]), dtype=torch.int64),
            "padded_hw": torch.tensor(metadata["padded_hw"], dtype=torch.int64),
            "padding": torch.tensor(metadata["padding"], dtype=torch.int64),
            "source_nonzero_pixels": int(np.count_nonzero(source_slice)),
            "reference_pixels": reference_pixels, "zero_input": zero_input,
            "target_pixels": target_pixels,
            "target_lost_after_resize": reference_pixels > 0 and target_pixels == 0,
        }


class PatientSliceSampler(Sampler):
    """Shuffle patients and slices; optionally interleave a bounded patient window."""

    def __init__(self, dataset, seed=42, subjects=None, max_slices_per_subject=None,
                 patient_window=1):
        if dataset.split != "train":
            raise ValueError("PatientSliceSampler is for the training split only.")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Seed must be an integer in [0, 2**32).")
        if type(patient_window) is not int or not 1 <= patient_window <= 8:
            raise ValueError("Patient window must be an integer from 1 to 8.")
        if max_slices_per_subject is not None and (
            type(max_slices_per_subject) is not int or max_slices_per_subject <= 0
        ):
            raise ValueError("The optional per-patient slice limit must be a positive integer.")
        self.subjects = list(dataset.subjects if subjects is None else subjects)
        if not self.subjects or len(self.subjects) != len(set(self.subjects)):
            raise ValueError("Expected unique, non-empty training subjects.")
        if not set(self.subjects) <= set(dataset.subjects):
            raise ValueError("Requested subjects are outside the training split.")
        self.groups = {subject: [] for subject in self.subjects}
        for index, (subject, _) in enumerate(dataset.slice_index):
            if subject in self.groups:
                self.groups[subject].append(index)
        if any(not indices for indices in self.groups.values()):
            raise ValueError("Every sampled patient must have selected training slices.")
        self.seed = seed
        self.epoch = 0
        self.max_slices_per_subject = max_slices_per_subject
        self.patient_window = patient_window

    def set_epoch(self, epoch):
        if type(epoch) is not int or epoch < 0:
            raise ValueError("Epoch index must be a non-negative integer.")
        self.epoch = epoch

    def __len__(self):
        return sum(
            len(indices) if self.max_slices_per_subject is None
            else min(len(indices), self.max_slices_per_subject)
            for indices in self.groups.values()
        )

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        patient_order = torch.randperm(len(self.subjects), generator=generator).tolist()
        for start in range(0, len(patient_order), self.patient_window):
            window = []
            for patient_index in patient_order[start:start+self.patient_window]:
                indices = self.groups[self.subjects[patient_index]]
                slice_order = torch.randperm(len(indices), generator=generator).tolist()
                if self.max_slices_per_subject is not None:
                    slice_order = slice_order[:self.max_slices_per_subject]
                window.append([indices[index] for index in slice_order])
            # Exhaust every patient without dropping slices from shorter/longer volumes.
            for round_indices in zip_longest(*window):
                for index in round_indices:
                    if index is not None:
                        yield index


def _preview():
    """Read five training slices without running a model or writing files."""
    project_root = Path(__file__).resolve().parents[2]
    print("Building the training Dataset from recorded configs...", flush=True)
    dataset = NativeDwiSliceDataset(project_root, split="train")
    print("Training subjects:", len(dataset.subjects), flush=True)
    print("Selected training slices:", len(dataset), flush=True)
    requested = [
        ("sub-stroke0001", 51), ("sub-stroke0001", 21), ("sub-stroke0133", 26),
        ("sub-stroke0141", 21), ("sub-stroke0162", 22),
    ]
    index_lookup = {key: index for index, key in enumerate(dataset.slice_index)}
    for key in requested:
        print(f"Reading {key[0]} | RAS slice {key[1]}...", flush=True)
        loader = DataLoader(Subset(dataset, [index_lookup[key]]), batch_size=1, shuffle=False, num_workers=0)
        batch = next(iter(loader))
        assert batch["image"].shape == batch["target"].shape
        assert batch["image"].dtype == batch["target"].dtype == torch.float32
        assert int(batch["target"].sum()) == int(batch["reference_pixels"][0])
        print("  Batch shape / dtype:", tuple(batch["image"].shape), batch["image"].dtype)
        print("  Input range:", float(batch["image"].min()), "to", float(batch["image"].max()))
        print("  Reference pixels before -> after:", int(batch["reference_pixels"][0]), "->", int(batch["target"].sum()))
        print("  Input and target devices:", batch["image"].device, batch["target"].device)
    print("Dataset/DataLoader preview: passed (five training slices; no training)")


if __name__ == "__main__":
    _preview()
