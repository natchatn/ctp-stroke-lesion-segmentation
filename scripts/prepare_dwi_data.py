"""Recreate the study's local DWI records from the ISLES'24 v7 derivatives."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dwi_segmentation.dataset import (
    dwi_normalization_limits,
    normalize_dwi_slice,
    plan_ras_orientation,
    review_dwi_pair_geometry,
)
from dwi_segmentation.utils import write_json


SPLIT_HASH = "6ff6fe737ba51b5ef27aa64dcf4c0975375334f5fb36f283b443515adbe8df3f"
KNOWN_GEOMETRY_EXCEPTIONS = ["sub-stroke0016", "sub-stroke0162"]


def case_paths(derivatives):
    pairs = {}
    for case in sorted(derivatives.glob("sub-stroke*")):
        subject = case.name
        prefix = case / "ses-02" / f"{subject}_ses-02_space-ncct"
        image = prefix.with_name(prefix.name + "_dwi.nii.gz")
        reference = prefix.with_name(prefix.name + "_lesion-msk.nii.gz")
        if not image.is_file() or not reference.is_file():
            raise FileNotFoundError(f"Expected aligned DWI and lesion reference under {prefix.parent}")
        pairs[subject] = (image, reference)
    if len(pairs) != 149:
        raise ValueError(f"Expected 149 ISLES'24 v7 DWI pairs under {derivatives}; found {len(pairs)}.")
    return pairs


def recorded_split(subjects):
    shuffled = np.random.default_rng(42).permutation(sorted(subjects)).tolist()
    groups = {
        "train": sorted(shuffled[:105]),
        "validation": sorted(shuffled[105:127]),
        "test": sorted(shuffled[127:]),
    }
    record = {
        "seed": 42, "shuffle": "numpy.default_rng",
        "validation_fraction": 0.15, "test_fraction": 0.15, "subject_ids": groups,
    }
    # Checkpoints contain the SHA-256 of the original Windows split file.
    payload = (json.dumps(record, indent=2) + "\n").replace("\n", "\r\n").encode("utf-8")
    if hashlib.sha256(payload).hexdigest() != SPLIT_HASH:
        raise ValueError("The discovered subjects do not reconstruct the split used in the report.")
    return groups, payload


def signature(path):
    stat = path.stat()
    return {"path": str(path.resolve()), "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def prepare(derivatives, split_only=False):
    configs = ROOT / "configs"
    pairs = case_paths(derivatives.resolve())
    groups, split_payload = recorded_split(pairs)
    split_file = configs / "dwi_patient_split_seed42.json"
    if split_file.exists() and split_file.read_bytes() != split_payload:
        raise ValueError(f"Existing split differs from the report. Preserve it elsewhere: {split_file}")
    split_file.write_bytes(split_payload)
    print("Verified seed-42 split: 105 train, 22 validation, 22 test.", flush=True)
    if split_only:
        return

    config = json.loads((configs / "dwi_preprocessing_native_baseline.json").read_bytes())
    rules = {k: config[k] for k in ("orientation", "normalization", "percentiles",
                                  "tensor_dtype", "resize", "padding_multiple")}
    train = set(groups["train"])
    reviews, slices, fingerprints = [], {}, {}
    positive_count = 0
    for index, (subject, (dwi_path, mask_path)) in enumerate(pairs.items(), 1):
        files = [signature(dwi_path), signature(mask_path)]
        dwi, mask = nib.load(dwi_path), nib.load(mask_path)
        review = review_dwi_pair_geometry(subject, dwi, mask)
        review["files"] = files
        reviews.append(review)
        if subject in train:
            plan = plan_ras_orientation(dwi)
            transform = plan["transform"]
            volume = nib.orientations.apply_orientation(
                dwi.get_fdata(dtype=np.float32, caching="unchanged"), transform)
            reference = nib.orientations.apply_orientation(np.asanyarray(mask.dataobj), transform)
            if not np.isin(reference, (0, 1)).all():
                raise ValueError(f"{subject}: expected a binary follow-up infarct reference.")
            limits = dwi_normalization_limits(volume, rules["percentiles"])
            selected = [
                z for z in range(volume.shape[2])
                if np.any(normalize_dwi_slice(volume[:, :, z].T, limits))
            ]
            positive_slices = np.flatnonzero(reference.any(axis=(0, 1))).tolist()
            if not selected or not set(positive_slices).issubset(selected):
                raise ValueError(f"{subject}: slice selection removed a positive reference or all inputs.")
            slices[subject] = selected
            positive_count += len(positive_slices)
            fingerprints[subject] = {
                "files": files, "ras_shape": list(plan["reoriented_shape"]),
                "transform": transform.astype(int).tolist(),
            }
            del volume, reference
        if files != [signature(dwi_path), signature(mask_path)]:
            raise ValueError(f"{subject}: a source file changed during preparation.")
        if index % 25 == 0 or index == len(pairs):
            print(f"Reviewed {index}/{len(pairs)} DWI/reference pairs.", flush=True)

    total = sum(map(len, slices.values()))
    if (total, positive_count) != (6185, 2766):
        raise ValueError(f"Training slice counts differ from the report: {total} total, {positive_count} positive.")
    write_json(configs / "dwi_geometry_review.json", {
        "version": 1, "ordinary_affine_atol": 1e-5, "max_corner_displacement_mm": 0.01,
        "known_exceptions": KNOWN_GEOMETRY_EXCEPTIONS, "rows": reviews, "issues": [],
    })
    write_json(configs / "dwi_native_training_slices_seed42.json", {
        "version": 1, "split_seed": 42, "training_subject_ids": groups["train"],
        "selection_rule": config["training_slice_selection"], "slice_ids_by_subject": slices,
        "input_audit_rules": rules, "source_fingerprints": fingerprints,
        "total_selected_slices": total, "selected_lesion_positive_slices": positive_count,
        "selected_lesion_negative_slices": total - positive_count,
    })
    print(f"Recorded {total} selected DWI training slices ({positive_count} lesion-positive).", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--derivatives", type=Path, default=ROOT.parent / "train" / "derivatives")
    parser.add_argument("--split-only", action="store_true", help="Verify and write the split without loading images.")
    args = parser.parse_args()
    prepare(args.derivatives, split_only=args.split_only)


if __name__ == "__main__":
    main()
