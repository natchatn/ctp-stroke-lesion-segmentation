"""Single-map CTP slices with a shared CBV/CBF training index and full validation."""

from collections import OrderedDict
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset

from dwi_segmentation.dataset import plan_ras_orientation
from dwi_segmentation.spatial import letterbox_pair, spatial_preprocessing_settings
from dwi_segmentation.utils import write_json


SPLIT_FILE = "dwi_patient_split_seed42.json"
MANIFEST_FILE = "ctp_single_map_slices_seed42.json"
MODALITIES = ("cbv", "cbf")
SELECTION = "shared_slices_with_finite_positive_values_in_each_map"
PERCENTILE = 99.0


def _case_paths(root, subject):
    case = root / subject
    return {
        **{name: case / "ses-01" / "perfusion-maps" / f"{subject}_ses-01_space-ncct_{name}.nii.gz"
           for name in MODALITIES},
        "mask": case / "ses-02" / f"{subject}_ses-02_space-ncct_lesion-msk.nii.gz",
    }


def _signature(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def _fingerprint(path):
    before = _signature(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if _signature(path) != before:
        raise ValueError(f"CTP source changed while reading: {path}")
    return {"size_bytes": before[0], "sha256": digest}


def _patient_split(project_root):
    payload = (Path(project_root) / "configs" / SPLIT_FILE).read_bytes()
    record = json.loads(payload)
    groups = record["subject_ids"]
    subjects = [subject for group in groups.values() for subject in group]
    if (record["seed"] != 42 or set(groups) != {"train", "validation", "test"}
            or len(subjects) != len(set(subjects)) or not all(groups.values())):
        raise ValueError("Expected the frozen, patient-disjoint seed-42 split.")
    return groups, hashlib.sha256(payload).hexdigest()


def _check_grid(subject, reference, images):
    if reference.ndim != 3 or not all(reference.shape) or not np.isfinite(reference.affine).all():
        raise ValueError(f"Invalid 3D CTP grid for {subject}.")
    for image in images:
        if image.shape != reference.shape or not np.allclose(image.affine, reference.affine, rtol=0, atol=1e-4):
            raise ValueError(f"CTP/lesion reference grids differ for {subject}. Review registration.")


def prepare_manifest(project_root, data_root):
    """Freeze input-derived slice IDs and normalization for both maps, without reading test cases."""
    groups, split_hash = _patient_split(project_root)
    root = Path(data_root)
    patients = {}
    for split in ("train", "validation"):
        for number, subject in enumerate(groups[split], 1):
            paths = _case_paths(root, subject)
            images = {name: nib.load(path) for name, path in paths.items()}
            _check_grid(subject, images["cbf"], (images["cbv"], images["mask"]))
            plan = plan_ras_orientation(images["cbf"])
            common = np.ones(plan["reoriented_shape"][2], dtype=bool)
            limits = {}
            for name in MODALITIES:
                native = images[name].get_fdata(dtype=np.float32, caching="unchanged")
                ras = nib.orientations.apply_orientation(native, plan["transform"])
                positive = np.isfinite(ras) & (ras > 0)
                common &= positive.any(axis=(0, 1))
                limits[name] = float(np.percentile(ras[positive], PERCENTILE)) if positive.any() else 1.0
                del native, ras, positive
            common_ids = np.flatnonzero(common).tolist()
            if split == "train" and not common_ids:
                raise ValueError(f"No shared CBV/CBF training slices for {subject}.")
            patients[subject] = {
                "files": {name: _fingerprint(path) for name, path in paths.items()},
                "ras_shape": list(plan["reoriented_shape"]),
                "ras_transform": plan["transform"].tolist(),
                "common_slices": common_ids,
                "positive_p99": limits,
            }
            if number % 25 == 0 or number == len(groups[split]):
                print(f"CTP manifest {split}: {number}/{len(groups[split])} patients", flush=True)
    manifest = {"version": 1, "split_sha256": split_hash, "selection": SELECTION,
                "percentile": PERCENTILE, "patients": patients}
    write_json(Path(project_root) / "configs" / MANIFEST_FILE, manifest)
    return {split: {"patients": len(groups[split]),
                    "source_slices": sum(patients[s]["ras_shape"][2] for s in groups[split]),
                    "common_slices": sum(len(patients[s]["common_slices"]) for s in groups[split])}
            for split in ("train", "validation")}


class NativeCtpSliceDataset(Dataset):
    """Expose one CTP map using the same slice/geometry contract as the DWI engine."""

    brain_normalization = None

    def __init__(self, project_root, split="train", cache_size=1, *, data_root, modality,
                 spatial="letterbox_512_v1", normalization=None, normalization_cohort=None):
        if split not in ("train", "validation") or modality not in MODALITIES or cache_size < 1:
            raise ValueError("Expected CBV or CBF with the train/validation split and a positive cache size.")
        self.spatial_config = spatial_preprocessing_settings(spatial)
        if self.spatial_config is None or normalization is not None or normalization_cohort is not None:
            raise ValueError("CTP uses letterbox_512_v1 and its own per-volume normalization.")
        self.config = {
            "orientation": ["R", "A", "S"],
            "normalization": "finite_positive_ctp_zero_to_per_volume_p99",
            "percentile": PERCENTILE,
            "input_range": [0.0, 1.0],
            "tensor_dtype": "float32",
            "training_slice_selection": SELECTION,
            "validation_slice_selection": "all_source_slices",
            "prediction_probability_threshold": 0.5,
            "reference": "binary_follow_up_infarct_reference",
        }
        groups, split_hash = _patient_split(project_root)
        path = Path(project_root) / "configs" / MANIFEST_FILE
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if (manifest["version"] != 1 or manifest["split_sha256"] != split_hash
                or manifest["selection"] != SELECTION or manifest["percentile"] != PERCENTILE
                or set(manifest["patients"]) != set(groups["train"] + groups["validation"])):
            raise ValueError("CTP manifest does not match this split/protocol. Run --prepare-manifest.")
        self.split, self.modality = split, modality
        self.subjects = list(groups[split])
        self.cache_size = cache_size
        self.volume_cache = OrderedDict()
        self.plans, self.pairs, self.common_slice_ids, self.scales = {}, {}, {}, {}
        self.signatures = {}
        self.slice_index = []
        for subject in self.subjects:
            record = manifest["patients"][subject]
            paths = _case_paths(Path(data_root), subject)
            pair = (paths[modality], paths["mask"])
            self.pairs[subject] = pair
            for name, path in zip((modality, "mask"), pair):
                signature = _signature(path)
                if _fingerprint(path) != record["files"][name] or _signature(path) != signature:
                    raise ValueError(f"CTP source differs from the recorded manifest: {path}")
                self.signatures[path] = signature
            image, mask = map(nib.load, pair)
            _check_grid(subject, image, (mask,))
            plan = plan_ras_orientation(image)
            if (list(plan["reoriented_shape"]) != record["ras_shape"]
                    or plan["transform"].tolist() != record["ras_transform"]):
                raise ValueError(f"CTP orientation differs from the manifest for {subject}.")
            self.plans[subject] = plan
            count = plan["reoriented_shape"][2]
            common = record["common_slices"]
            if (not all(type(z) is int and 0 <= z < count for z in common)
                    or common != sorted(set(common)) or (split == "train" and not common)):
                raise ValueError(f"Invalid common CTP slice index for {subject}.")
            scale = float(record["positive_p99"][modality])
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError(f"Invalid CTP p99 for {subject}.")
            self.scales[subject] = scale
            self.common_slice_ids[subject] = common
            self.slice_index.extend((subject, z) for z in (common if split == "train" else range(count)))

    def __len__(self):
        return len(self.slice_index)

    def set_augmentation_epoch(self, epoch, seed):
        """The shared training engine calls this each epoch; CTP uses no augmentation."""

    def _check_files(self, subject):
        for path in self.pairs[subject]:
            if _signature(path) != self.signatures[path]:
                raise ValueError(f"CTP source changed during this run: {path}")

    def _get_volume(self, subject):
        if subject in self.volume_cache:
            self.volume_cache.move_to_end(subject)
            return self.volume_cache[subject]
        self._check_files(subject)
        image, mask = map(nib.load, self.pairs[subject])
        reference = np.asanyarray(mask.dataobj)
        if not ((reference == 0) | (reference == 1)).all():
            raise ValueError(f"Expected a binary infarct mask for {subject}.")
        transform = self.plans[subject]["transform"]
        volume = nib.orientations.apply_orientation(image.get_fdata(dtype=np.float32, caching="unchanged"), transform)
        reference = nib.orientations.apply_orientation(reference.astype(np.uint8, copy=False), transform)
        self._check_files(subject)
        entry = (volume, reference, self.scales[subject])
        self.volume_cache[subject] = entry
        if len(self.volume_cache) > self.cache_size:
            self.volume_cache.popitem(last=False)
        return entry

    def __getitem__(self, index):
        subject, z = self.slice_index[index]
        volume, reference, scale = self._get_volume(subject)
        values, target = volume[:, :, z].T, reference[:, :, z].T
        positive = np.isfinite(values) & (values > 0)
        normalized = np.zeros(values.shape, dtype=np.float32)
        normalized[positive] = np.minimum(values[positive], scale) / scale
        image, mask, geometry = letterbox_pair(normalized, target)
        zero_input = not bool(image.any())
        if self.split == "train" and zero_input:
            raise ValueError(f"CTP training input is empty after preprocessing: {subject}, RAS slice {z}.")
        reference_pixels = int(np.count_nonzero(target))
        target_pixels = int(torch.count_nonzero(mask))
        return {
            "image": image, "target": mask, "subject": subject, "slice_id": z,
            **{key: torch.tensor(geometry[key], dtype=torch.int64)
               for key in ("source_hw", "resized_hw", "padded_hw", "padding")},
            "source_nonzero_pixels": int(np.count_nonzero(positive)),
            "reference_pixels": reference_pixels, "zero_input": zero_input,
            "target_pixels": target_pixels,
            "target_lost_after_resize": reference_pixels > 0 and target_pixels == 0,
        }
