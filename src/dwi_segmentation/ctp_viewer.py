"""Read paired CTP inputs for the viewer without requiring a lesion reference."""

from dataclasses import dataclass
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform
import torch

from dwi_segmentation.ctp_dataset import (
    MANIFEST_FILE, SELECTION, _case_paths, _check_grid, _fingerprint, _patient_split, _signature,
)
from dwi_segmentation.ctp_pair import CACHE, MANIFEST, PREPROCESSING, WINDOWS, _read_ras, window_slice
from dwi_segmentation.dataset import plan_ras_orientation
from dwi_segmentation.spatial import letterbox_pair, spatial_preprocessing_settings


class PairedCtpViewer:
    """Open one validation case at a time using its recorded CT preprocessing."""

    def __init__(self, root, data_root, settings):
        self.root, self.data_root = Path(root), Path(data_root)
        groups, split_hash = _patient_split(self.root)
        self.subjects = groups["validation"]
        self.split_hash = split_hash
        self.spatial_config = spatial_preprocessing_settings(settings["spatial_preprocessing"])
        self.config = settings["preprocessing"]
        if (self.spatial_config is None or any(self.config.get(key) != value for key, value in PREPROCESSING.items())
                or self.config.get("orientation") != ["R", "A", "S"]
                or self.config.get("validation_slice_selection") != "all_source_slices"):
            raise ValueError("Checkpoint preprocessing differs from paired CTP viewer preprocessing.")
        self.source = json.loads((self.root / "configs" / MANIFEST_FILE).read_text(encoding="utf-8"))
        self.prepared = json.loads((self.root / "configs" / MANIFEST).read_text(encoding="utf-8"))
        if (self.source["split_sha256"] != split_hash or self.source["selection"] != SELECTION
                or self.prepared["split_sha256"] != split_hash or self.prepared["policy"] != PREPROCESSING):
            raise ValueError("Paired CTP manifests do not match the viewer split or preprocessing.")

    def open_case(self, subject):
        if subject not in self.subjects:
            raise ValueError("Select a validation patient.")
        paths = _case_paths(self.data_root, subject)
        source, prepared = self.source["patients"][subject], self.prepared["patients"][subject]
        brain_path = self.root / CACHE / f"{subject}.npz"
        expected = {paths[name]: source["files"][name] for name in WINDOWS}
        expected[brain_path] = prepared["brain_mask"]
        signatures = {path: _signature(path) for path in expected}
        for path, fingerprint in expected.items():
            if _fingerprint(path) != fingerprint:
                raise ValueError(f"CT input differs from the recorded preprocessing: {path.name}")

        cbv, cbf = (nib.load(paths[name]) for name in WINDOWS)
        _check_grid(subject, cbv, (cbf,))
        plan = plan_ras_orientation(cbv)
        shape = plan["reoriented_shape"]
        if list(shape) != source["ras_shape"] or plan["transform"].tolist() != source["ras_transform"]:
            raise ValueError(f"CT orientation differs from the recorded grid for {subject}.")
        maps = tuple(_read_ras(image, plan["transform"]) for image in (cbv, cbf))
        with np.load(brain_path, allow_pickle=False) as packed:
            if tuple(packed["shape"]) != shape:
                raise ValueError(f"Prepared NCCT brain mask does not match the CBV grid for {subject}.")
            brain = np.unpackbits(packed["mask"], count=np.prod(shape)).reshape(shape).view(bool)
        if any(_signature(path) != signature for path, signature in signatures.items()):
            raise ValueError(f"The CT inputs changed while loading {subject}. Try loading it again.")

        common = np.ones(shape[2], dtype=bool)
        for volume in maps:
            common &= (np.isfinite(volume) & (volume > 0)).any(axis=(0, 1))
        shared = np.flatnonzero(common).tolist()
        if shared != source["common_slices"]:
            raise ValueError(f"CBV/CBF shared coverage differs from the recorded slice index for {subject}.")
        return PairedCtpCase(cbv, plan, maps, brain, prepared, paths["mask"], shared)


@dataclass
class PairedCtpCase:
    cbv: nib.spatialimages.SpatialImage
    plan: dict
    maps: tuple
    brain: np.ndarray
    prepared: dict
    reference_path: Path
    shared_slices: list

    def __len__(self):
        return self.brain.shape[2]

    def __getitem__(self, z):
        mask = self.brain[:, :, z]
        channels = [window_slice(volume[:, :, z], mask, name) for volume, name in zip(self.maps, WINDOWS)]
        channels += [affine_transform(channel, self.prepared["matrix"], self.prepared["offset"],
                                      order=1, prefilter=False) * mask for channel in channels]
        # Letterboxing only needs the CT plane's shape. No MRI data reaches model preprocessing.
        placeholder = np.zeros(mask.T.shape, dtype=np.uint8)
        parts = [letterbox_pair(channel.T, placeholder) for channel in channels]
        return {
            "image": torch.cat([part[0] for part in parts]), "slice_id": z,
            **{key: torch.tensor(parts[0][2][key]) for key in ("padding", "source_hw", "resized_hw")},
        }

    def load_reference(self):
        """Load the follow-up mask on the same grid, with lossless axis reordering if needed."""
        try:
            image = nib.load(self.reference_path)
            if image.ndim != 3 or not np.isfinite(image.affine).all():
                return None, "MRI reference has invalid geometry."
            plan = plan_ras_orientation(image)
            if (plan["reoriented_shape"] != self.plan["reoriented_shape"]
                    or not np.allclose(plan["reoriented_affine"], self.plan["reoriented_affine"], rtol=0, atol=1e-4)):
                return None, "MRI reference is not aligned to the CBV grid."
            values = np.asanyarray(image.dataobj)
        except FileNotFoundError:
            return None, "MRI reference file is missing."
        except (OSError, EOFError, ValueError, nib.filebasedimages.ImageFileError, nib.spatialimages.HeaderDataError):
            return None, "MRI reference could not be read."
        if not ((values == 0) | (values == 1)).all():
            return None, "MRI reference is not a binary mask."
        return nib.orientations.apply_orientation(values.astype(np.uint8, copy=False), plan["transform"]), None
