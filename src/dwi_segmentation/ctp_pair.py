"""Four aligned CTP channels from paired CBV/CBF and their mirrored counterparts."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize
import torch

from dwi_segmentation.ctp_dataset import (
    MANIFEST_FILE, NativeCtpSliceDataset, _case_paths, _check_grid, _fingerprint, _patient_split,
    _signature,
)
from dwi_segmentation.dataset import plan_ras_orientation
from dwi_segmentation.spatial import letterbox_pair
from dwi_segmentation.utils import write_json


MODALITY = "cbv_cbf"
CHANNELS = ("CBV", "CBF", "CBV mirrored", "CBF mirrored")
WINDOWS = {"cbv": [0.0, 10.0], "cbf": [0.0, 35.0]}
MANIFEST = "ctp_pair_fixed_window_seed42.json"
CACHE = "outputs/ctp_pair_fixed_window_v1"
PREPROCESSING = {
    "normalization": "fixed_window_minmax_per_map",
    "windows": WINDOWS,
    "input_channels": list(CHANNELS),
    "brain_mask": "ncct_0_to_120_largest_component_3d_opening_and_fill",
    "mirror": "ncct_fitted_axial_symmetry_plane_shared_across_maps_masked_to_original_brain",
}


def brain_mask_from_ncct(ct):
    """Extract intracranial support from the acute CT on the source grid."""
    inside = np.isfinite(ct) & (ct > 0) & (ct < 120)
    eroded = ndi.binary_erosion(inside, iterations=3)
    regions, count = ndi.label(eroded)
    if not count:
        raise ValueError("Could not extract a brain mask from the acute NCCT.")
    sizes = np.bincount(regions.ravel())
    sizes[0] = 0
    brain = ndi.binary_dilation(regions == sizes.argmax(), iterations=5)
    # Fill intracranial holes, including on slices where a 3D cavity reaches the boundary.
    for z in range(brain.shape[2]):
        brain[:, :, z] = ndi.binary_fill_holes(brain[:, :, z])
    return brain


def reflection(center, spacing, shift_mm, angle_degrees):
    """Return the inverse sampling transform for reflection in an axial plane."""
    angle = np.deg2rad(angle_degrees)
    normal = np.array([np.cos(angle), np.sin(angle)])
    transform = np.eye(2) - 2 * np.outer(normal, normal)
    spacing = np.asarray(spacing)
    matrix = transform * spacing[None, :] / spacing[:, None]
    origin = np.asarray(center) + np.array([shift_mm / spacing[0], 0])
    return matrix, origin - matrix @ origin


def fit_reflection(ct, brain, spacing):
    """Fit one left-right reflection to the masked NCCT, on a coarser 3D grid."""
    step = np.array([4, 4])
    ct = ct[::4, ::4, ::3]
    brain = brain[::4, ::4, ::3]
    coords = np.argwhere(brain)
    if not coords.size:
        raise ValueError("NCCT brain mask is empty on the registration grid.")
    center = coords[:, :2].mean(axis=0)
    spacing = np.asarray(spacing) * step
    fixed = np.where(brain, np.clip(np.nan_to_num(ct), 0, 80) / 80, 0)
    mask_volume = brain.astype(np.float32)

    def score(params):
        matrix, offset = reflection(center, spacing, *params)
        transform = np.eye(3)
        transform[:2, :2] = matrix
        offset = (*offset, 0)
        moved = ndi.affine_transform(mask_volume, transform, offset, order=1, prefilter=False)
        overlap = brain & (moved >= 0.5)
        dice = 2 * overlap.sum() / (brain.sum() + np.count_nonzero(moved >= 0.5))
        if not overlap.any():
            return 2.0, 0.0
        moved_ct = ndi.affine_transform(fixed, transform, offset, order=1, prefilter=False)
        error = np.abs(fixed[overlap] - moved_ct[overlap]).mean()
        return float(1 - dice + 0.15 * error), float(dice)

    initial = np.zeros(2)
    result = minimize(lambda p: score(p)[0], initial, method="Powell",
                      bounds=((-15, 15), (-12, 12)), options={"maxiter": 12})
    params = result.x if np.isfinite(result.fun) and result.fun < score(initial)[0] else initial
    matrix, offset = reflection(center * step, spacing / step, *params)
    return matrix, offset, {
        "axial_shift_mm": float(params[0]), "axial_angle_degrees": float(params[1]),
        "mask_dice_centered": score(initial)[1], "mask_dice_registered": score(params)[1],
    }


def window_slice(values, brain, modality):
    low, high = WINDOWS[modality]
    return np.where(brain & np.isfinite(values), (np.clip(values, low, high) - low) / (high - low),
                    0).astype(np.float32)


def _read_ras(image, transform):
    return nib.orientations.apply_orientation(image.get_fdata(dtype=np.float32, caching="unchanged"), transform)


def _prepare_case(data_root, ncct_root, subject, cache):
    paths = _case_paths(Path(data_root), subject)
    ncct_path = Path(ncct_root) / subject / "ses-01" / f"{subject}_ses-01_ncct.nii.gz"
    images = {name: nib.load(paths[name]) for name in ("cbv", "cbf")}
    ncct = nib.load(ncct_path)
    _check_grid(subject, images["cbv"], (images["cbf"], ncct))
    transform = plan_ras_orientation(ncct)["transform"]
    spacing = nib.as_closest_canonical(ncct).header.get_zooms()[:2]
    ct = _read_ras(ncct, transform)
    brain = brain_mask_from_ncct(ct)
    matrix, offset, alignment = fit_reflection(ct, brain, spacing)
    maps = {}
    nonempty = np.zeros(brain.shape[2], dtype=bool)
    for name, image in images.items():
        values = _read_ras(image, transform)
        valid = np.isfinite(values) & (values > 0)
        inside = valid & brain
        nonempty |= inside.any(axis=(0, 1))
        positive = values[inside]
        if not positive.size:
            raise ValueError(f"No positive {name.upper()} voxels inside the brain mask for {subject}.")
        maps[name] = {
            "positive_voxels": int(positive.size),
            "fraction_positive_inside_brain": float(positive.size / valid.sum()),
            "positive_p50_p95_p99": np.percentile(positive, [50, 95, 99]).tolist(),
            "fraction_positive_above_window": float(np.mean(positive > WINDOWS[name][1])),
        }
    mask_path = cache / f"{subject}.npz"
    with NamedTemporaryFile(dir=cache, suffix=".npz", delete=False) as temporary:
        np.savez_compressed(temporary, mask=np.packbits(brain.ravel()), shape=brain.shape)
    Path(temporary.name).replace(mask_path)
    return {
        "ncct": _fingerprint(ncct_path), "brain_mask": _fingerprint(mask_path),
        "matrix": matrix.tolist(), "offset": offset.tolist(), "alignment": alignment, "maps": maps,
        "nonempty_after_mask": np.flatnonzero(nonempty).tolist(),
    }


def prepare_pair(project_root, data_root, ncct_root, *, workers=4):
    root = Path(project_root)
    cache = root / CACHE
    cache.mkdir(parents=True, exist_ok=True)
    groups, split_hash = _patient_split(root)
    patients = {}
    def prepare(subject):
        return _prepare_case(data_root, ncct_root, subject, cache)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for split in ("train", "validation"):
            subjects = groups[split]
            for number, (subject, record) in enumerate(zip(subjects, pool.map(prepare, subjects)), 1):
                patients[subject] = record
                if number % 10 == 0 or number == len(subjects):
                    print(f"CTP pair preprocessing {split}: {number}/{len(subjects)}", flush=True)
    manifest = {"policy": PREPROCESSING, "split_sha256": split_hash, "patients": patients}
    write_json(root / "configs" / MANIFEST, manifest)
    return manifest


class CtpPairDataset(NativeCtpSliceDataset):
    """Preserve the shared CTP slice index and untouched validation references."""

    def __init__(self, project_root, split="train", cache_size=1, *, data_root, **options):
        root = Path(project_root)
        super().__init__(root, split=split, cache_size=cache_size, data_root=data_root, modality="cbv", **options)
        groups, split_hash = _patient_split(root)
        prepared = json.loads((root / "configs" / MANIFEST).read_text(encoding="utf-8"))
        if (prepared["policy"] != PREPROCESSING or prepared["split_sha256"] != split_hash
                or set(prepared["patients"]) != set(groups["train"] + groups["validation"])):
            raise ValueError("CTP pair preprocessing does not match this patient split. Run --prepare.")
        sources = json.loads((root / "configs" / MANIFEST_FILE).read_text(encoding="utf-8"))
        self.config.pop("percentile")
        self.config.update(PREPROCESSING)
        self.config["training_slice_selection"] += "_and_nonempty_after_brain_mask"
        self.modality = MODALITY
        self.prepared = prepared["patients"]
        self.extra_paths = {}
        for subject in self.subjects:
            cbf = _case_paths(Path(data_root), subject)["cbf"]
            brain_path = root / CACHE / f"{subject}.npz"
            for path, recorded in ((cbf, sources["patients"][subject]["files"]["cbf"]),
                                   (brain_path, self.prepared[subject]["brain_mask"])):
                before = _signature(path)
                if _fingerprint(path) != recorded:
                    raise ValueError(f"Paired CTP source differs from the manifest: {path}")
                self.signatures[path] = before
            _check_grid(subject, nib.load(self.pairs[subject][0]), (nib.load(cbf),))
            self.extra_paths[subject] = cbf, brain_path
        if split == "train":
            retained = {subject: set(self.prepared[subject]["nonempty_after_mask"]) for subject in self.subjects}
            self.slice_index = [(subject, z) for subject, z in self.slice_index if z in retained[subject]]
            if {subject for subject, _ in self.slice_index} != set(self.subjects):
                raise ValueError("Brain masking removed all training slices for at least one patient.")

    def _check_files(self, subject):
        super()._check_files(subject)
        for path in self.extra_paths[subject]:
            if _signature(path) != self.signatures[path]:
                raise ValueError(f"Paired CTP source changed during this run: {path}")

    def _get_volume(self, subject):
        if subject in self.volume_cache:
            return super()._get_volume(subject)
        cbv, target, _ = super()._get_volume(subject)
        self.volume_cache.pop(subject)
        cbf_path, brain_path = self.extra_paths[subject]
        cbf = _read_ras(nib.load(cbf_path), self.plans[subject]["transform"])
        with np.load(brain_path, allow_pickle=False) as record:
            shape = tuple(record["shape"])
            brain = np.unpackbits(record["mask"], count=cbv.size).reshape(shape).view(bool)
        if brain.shape != cbv.shape:
            raise ValueError(f"Prepared brain mask shape differs from CTP for {subject}.")
        self._check_files(subject)
        entry = ((cbv, cbf), target, brain)
        self.volume_cache[subject] = entry
        return entry

    def source_slice(self, subject, z):
        volumes, reference, brain = self._get_volume(subject)
        mask = brain[:, :, z]
        maps = [window_slice(volume[:, :, z], mask, name) for volume, name in zip(volumes, WINDOWS)]
        row = self.prepared[subject]
        mirrored = [ndi.affine_transform(image, row["matrix"], row["offset"], order=1, prefilter=False) * mask
                    for image in maps]
        return np.stack([image.T for image in maps + mirrored]), reference[:, :, z].T

    def __getitem__(self, index):
        subject, z = self.slice_index[index]
        channels, target = self.source_slice(subject, z)
        parts = [letterbox_pair(channel, target) for channel in channels]
        image = torch.cat([part[0] for part in parts])
        _, mask, geometry = parts[0]
        zero_input = not bool(image[:2].any())
        if self.split == "train" and zero_input:
            raise ValueError(f"Paired CTP training slice is empty after masking: {subject}, RAS slice {z}.")
        reference_pixels, target_pixels = int(np.count_nonzero(target)), int(torch.count_nonzero(mask))
        return {
            "image": image, "target": mask, "subject": subject, "slice_id": z,
            **{key: torch.tensor(geometry[key], dtype=torch.int64)
               for key in ("source_hw", "resized_hw", "padded_hw", "padding")},
            "source_nonzero_pixels": int(np.count_nonzero(np.any(channels[:2] > 0, axis=0))),
            "reference_pixels": reference_pixels, "zero_input": zero_input, "target_pixels": target_pixels,
            "target_lost_after_resize": reference_pixels > 0 and target_pixels == 0,
        }
