"""Verify brain normalization on training volumes and export six training previews.

Read no validation/test voxel arrays. Masks select intensity statistics only;
the original training slice index and binary targets remain unchanged.
"""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dwi_segmentation.dataset import NativeDwiSliceDataset, dwi_normalization_limits, normalize_dwi_slice
from dwi_segmentation.normalization import config_hashes, sha256_file


PREVIEW_SUBJECTS = (
    "sub-stroke0001", "sub-stroke0079", "sub-stroke0102",
    "sub-stroke0188", "sub-stroke0133", "sub-stroke0141",
)


def audit_training(root, output_dir):
    """Check every frozen training slice; labels audit coverage, never select samples."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    original_hashes = config_hashes(root)
    baseline = NativeDwiSliceDataset(root, split="train")
    brain = NativeDwiSliceDataset(root, split="train", normalization="brain_mask_v1")
    validation = NativeDwiSliceDataset(root, split="validation", normalization="brain_mask_v1")
    if baseline.slice_index != brain.slice_index or baseline.subjects != brain.subjects:
        raise ValueError("Normalization changed the training index or patient split.")
    if brain.brain_normalization.cohort_sha256 != validation.brain_normalization.cohort_sha256:
        raise ValueError("Train/validation normalization cohorts differ.")
    manifest_path = brain.brain_normalization.manifest_path
    manifest_hash = sha256_file(manifest_path)
    selected = {subject: [] for subject in brain.subjects}
    for subject, z in brain.slice_index:
        selected[subject].append(z)
    if not set(PREVIEW_SUBJECTS) <= set(brain.subjects):
        raise ValueError("Previews must belong to training only.")
    rows, previews = [], {}
    for number, subject in enumerate(brain.subjects, start=1):
        dwi, reference, limits = brain._get_volume(subject)
        old_limits = dwi_normalization_limits(dwi, baseline.config["percentiles"])
        blank, positive, lesion_zero, lesion_one, lesion_pixels = 0, 0, 0, 0, 0
        reviewed_blanks = brain.brain_normalization.manifest["patients"][subject]["zero_input_slices"]
        for z in selected[subject]:
            normalized = normalize_dwi_slice(dwi[:, :, z].T, limits)
            target = reference[:, :, z].T > 0
            has_lesion = bool(target.any())
            positive += has_lesion
            if not np.any(normalized):
                blank += 1
                if has_lesion or z not in reviewed_blanks:
                    raise ValueError(f"Unreviewed/positive blank input: {subject}, RAS z={z}.")
            values = normalized[target]
            lesion_pixels += int(values.size)
            lesion_zero += int(np.count_nonzero(values == 0))
            lesion_one += int(np.count_nonzero(values == 1))
        row = {
            "subject": subject, "selected_slices": len(selected[subject]),
            "lesion_positive_slices": positive, "reviewed_blank_slices_retained": blank,
            "baseline_p1": old_limits[0], "baseline_p99": old_limits[1],
            "brain_p1": limits[0], "brain_p99": limits[1],
            "selected_reference_voxels": lesion_pixels,
            "reference_voxels_clipped_zero": lesion_zero, "reference_voxels_clipped_one": lesion_one,
        }
        rows.append(row)
        if subject in PREVIEW_SUBJECTS:
            reference_counts = np.count_nonzero(reference, axis=(0, 1))
            z = int(reference_counts.argmax()) if reference_counts.any() else dwi.shape[2] // 2
            sample = brain[brain.slice_index.index((subject, z))] if z in selected[subject] else None
            if sample is None or sample["reference_pixels"] != int(reference_counts[z]):
                raise ValueError(f"Preview target count/index changed for {subject}.")
            target_sum = int(sample["target"].sum())
            if target_sum != int(reference_counts[z]):
                raise ValueError(f"Padding changed target pixels for {subject}.")
            previews[subject] = (z, normalize_dwi_slice(dwi[:, :, z].T, old_limits),
                                 normalize_dwi_slice(dwi[:, :, z].T, limits), reference[:, :, z].T.copy())
        brain.volume_cache.clear()
        if number % 10 == 0 or number == len(brain.subjects):
            print(f"Verified training patients: {number}/{len(brain.subjects)}", flush=True)
    if config_hashes(root) != original_hashes or sha256_file(manifest_path) != manifest_hash:
        raise ValueError("Frozen configs or mask manifest changed during audit.")
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "patients.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    figure, axes = plt.subplots(len(PREVIEW_SUBJECTS), 3, figsize=(11, 3 * len(PREVIEW_SUBJECTS)),
                                layout="constrained")
    for i, subject in enumerate(PREVIEW_SUBJECTS):
        z, old_image, new_image, reference = previews[subject]
        for j, (image, title) in enumerate(((old_image, "Baseline P1-P99"),
                                          (new_image, "Brain-support P1-P99"),
                                          (new_image, "Brain-support + reference"))):
            axes[i, j].imshow(image, cmap="gray", origin="lower", vmin=0, vmax=1)
            if j == 2 and reference.any():
                axes[i, j].contour(reference, levels=[0.5], colors=["#ff6b6b"], linewidths=0.7)
            axes[i, j].set_title(f"{subject} | RAS z={z}\n{title}", fontsize=9)
            axes[i, j].axis("off")
    figure.savefig(output_dir / "training_previews.png", dpi=110)
    plt.close(figure)
    report = {
        "policy": brain.normalization_config,
        "normalization_cohort_sha256": brain.brain_normalization.cohort_sha256,
        "manifest_sha256": manifest_hash, "source_config_hashes": original_hashes,
        "training_patients_verified": len(rows), "training_slices": len(brain),
        "validation_patients_headers_only": len(validation.subjects), "validation_slices": len(validation),
        "training_index_unchanged": True, "target_transform": "unchanged; no resize or masking",
        "training_reference_voxels": sum(row["selected_reference_voxels"] for row in rows),
        "reviewed_blank_slices_retained": sum(row["reviewed_blank_slices_retained"] for row in rows),
        "positive_reference_slices_with_zero_input": 0,
        "validation_test_arrays_read": False, "training_started": False,
        "preview_selection": "largest training reference slice; middle slice for empty references; display only",
    }
    (output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    root = args.project_root.resolve()
    audit_training(root, args.output_dir or root / "outputs/medsam2_brainnorm_audit")


if __name__ == "__main__":
    main()
