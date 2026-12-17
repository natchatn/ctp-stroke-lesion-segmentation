"""Count the actual DWI slice indices without training or evaluating a model."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dwi_segmentation.dataset import (
    NativeDwiSliceDataset, normalize_dwi_slice,
)
from dwi_segmentation.engine import TRAINING_DATA_ORDER, make_training_loader
from dwi_segmentation.train import load_training_config


CONFIG_NAMES = (
    "dwi_patient_split_seed42.json", "dwi_preprocessing_native_baseline.json",
    "dwi_geometry_review.json", "dwi_native_training_slices_seed42.json",
)


def verify_training_inputs(dataset, manifest):
    """Recompute the frozen selection from DWI; read training labels for counts only."""
    positive = negative = source_zero = normalized_zero = 0
    empty_subjects = []
    for number, subject in enumerate(dataset.subjects, start=1):
        dwi, reference, limits = dataset._get_volume(subject)
        selected = []
        for z in range(dwi.shape[2]):
            image = normalize_dwi_slice(dwi[:, :, z].T, limits)
            has_input = bool(np.any(image))
            has_lesion = bool(np.any(reference[:, :, z]))
            source_zero += not np.any(dwi[:, :, z])
            normalized_zero += not has_input
            if has_input:
                selected.append(z)
                positive += has_lesion
                negative += not has_lesion
            elif has_lesion:
                raise ValueError(f"Excluded lesion-positive slice: {subject}, RAS z={z}.")
        if selected != manifest["slice_ids_by_subject"][subject]:
            raise ValueError(f"Recomputed DWI selection differs for {subject}.")
        if not np.any(reference):
            empty_subjects.append(subject)
        dataset.volume_cache.clear()
        if number % 10 == 0 or number == len(dataset.subjects):
            print(f"Verified training volumes: {number}/{len(dataset.subjects)}", flush=True)
    if (positive != manifest["selected_lesion_positive_slices"]
            or negative != manifest["selected_lesion_negative_slices"]):
        raise ValueError("Recomputed training label counts differ from the manifest.")
    return {
        "subjects_verified": len(dataset.subjects),
        "selected_lesion_positive_slices": int(positive),
        "selected_lesion_negative_slices": int(negative),
        "excluded_lesion_positive_slices": 0,
        "source_zero_slices": int(source_zero),
        "normalized_zero_slices": int(normalized_zero),
        "empty_reference_subjects_retained": empty_subjects,
        "normalization": "original_baseline_used_to_freeze_training_selection",
    }


def check_recorded_runs(project_root, splits, hashes, training_counts):
    """Check saved epoch coverage against the current frozen dataset records."""
    rows = []
    for path in sorted((project_root / "experiments").glob("*/run_config.json")):
        config = json.loads(path.read_text(encoding="utf-8"))
        settings = config["settings"]
        expected = {
            "training_subjects": splits["train"]["subjects"],
            "training_slices": splits["train"]["dataset_slices"],
            "validation_subjects": splits["validation"]["subjects"],
            "validation_slices": splits["validation"]["dataset_slices"],
        }
        if (any(settings.get(k) != v for k, v in expected.items())
                or config["source_config_hashes"] != hashes
                or type(settings["batch_size"]) is not int or settings["batch_size"] < 1
                or settings["test_usage"] != "held_out"):
            raise ValueError(f"Recorded run uses a different dataset/protocol: {path.parent.name}.")
        history_path = path.with_name("history.json")
        history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []
        validations = 0
        batch_size = settings["batch_size"]
        expected_updates = (sum((count + batch_size - 1) // batch_size for count in training_counts.values())
                            if settings.get("batching") == "within_patient_keep_last"
                            else (expected["training_slices"] + batch_size - 1) // batch_size)
        for epoch in history:
            training = epoch["training"]
            if (training["optimizer_updates"] != expected_updates
                    or training["subjects"] != expected["training_subjects"]):
                raise ValueError(
                    f"Incomplete training coverage: {path.parent.name}, epoch {epoch['epoch']}."
                )
            validation = epoch.get("validation")
            if validation is not None:
                if (validation["slices"] != expected["validation_slices"]
                        or validation["subjects"] != expected["validation_subjects"]):
                    raise ValueError(
                        f"Incomplete validation coverage: {path.parent.name}, epoch {epoch['epoch']}."
                    )
                validations += 1
        rows.append({
            "run": path.parent.name, "completed_training_epochs": len(history),
            "completed_validations": validations,
            "total_training_slice_presentations": len(history) * expected["training_slices"],
            "normalization": (settings.get("dwi_normalization") or {}).get("name", "baseline"),
            "augmentation": settings.get("augmentation"),
            "data_order": settings.get("data_order", settings.get("sampler", "unknown")),
            "batch_size": batch_size, "expected_updates_per_epoch": expected_updates,
            "matches_current_dataset": True,
        })
    return rows


def audit_dataset(project_root, verify_inputs=False):
    """Count train/validation/test through the same Dataset class used by train.py."""
    configs = project_root / "configs"
    hashes = {name: hashlib.sha256((configs / name).read_bytes()).hexdigest() for name in CONFIG_NAMES}
    manifest = json.loads((configs / CONFIG_NAMES[-1]).read_text(encoding="utf-8"))
    training_config = load_training_config(configs / "medsam2_dwi.json")
    summary, patients, subject_sets = {}, [], {}
    verification = None
    for split in ("train", "validation", "test"):
        dataset = NativeDwiSliceDataset(project_root, split=split, cache_size=1,
                                        spatial=training_config["spatial_preprocessing"])
        subject_sets[split] = set(dataset.subjects)
        counts = Counter(subject for subject, _ in dataset.slice_index)
        if len(dataset.slice_index) != len(set(dataset.slice_index)):
            raise ValueError(f"Duplicate image indices in {split}.")
        for subject in dataset.subjects:
            source_slices = int(dataset.plans[subject]["reoriented_shape"][2])
            image_path, label_path = dataset.pairs[subject]
            patients.append({
                "split": split, "subject": subject, "source_slices": source_slices,
                "dataset_slices": counts[subject], "excluded_slices": source_slices - counts[subject],
                "dwi_path": str(image_path), "label_path": str(label_path),
            })
        source_total = sum(row["source_slices"] for row in patients if row["split"] == split)
        summary[split] = {
            "subjects": len(dataset.subjects), "paired_volumes": len(dataset.pairs),
            "source_slices": source_total, "dataset_slices": len(dataset),
            "excluded_slices": source_total - len(dataset),
            "selection_rule": (dataset.config["training_slice_selection"] if split == "train"
                               else dataset.config["validation_test_slice_selection"]),
        }
        if split == "train":
            loader = make_training_loader(dataset, batch_size=training_config["batch_size"])
            batches = list(loader.batch_sampler)
            indices = [index for batch in batches for index in batch]
            if indices != list(range(len(dataset))):
                raise ValueError("Training loader does not visit every selected slice exactly once in order.")
            summary[split].update(
                data_order=TRAINING_DATA_ORDER,
                patient_slice_order_verified=True,
                batch_size=training_config["batch_size"],
                batching=training_config["batching"],
                partial_batches=sum(len(batch) < training_config["batch_size"] for batch in batches),
                sampler_visits_per_epoch=len(indices),
                optimizer_updates_per_epoch=len(loader),
                recorded_lesion_positive_slices=manifest["selected_lesion_positive_slices"],
                recorded_lesion_negative_slices=manifest["selected_lesion_negative_slices"],
            )
            if verify_inputs:
                verification = verify_training_inputs(dataset, manifest)
        print(f"{split}: {len(dataset.subjects)} subjects, {len(dataset)} images", flush=True)
    all_subjects = [subject for subjects in subject_sets.values() for subject in subjects]
    if len(all_subjects) != len(set(all_subjects)):
        raise ValueError("Patient overlap between splits.")
    geometry = json.loads((configs / "dwi_geometry_review.json").read_text(encoding="utf-8"))
    if {row["subject"] for row in geometry["rows"]} != set(all_subjects):
        raise ValueError("The reviewed cohort is not fully represented in the patient split.")
    if hashes != {name: hashlib.sha256((configs / name).read_bytes()).hexdigest() for name in CONFIG_NAMES}:
        raise ValueError("Dataset configuration changed during the audit.")
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "sample_unit": "one paired 2D axial RAS DWI slice and binary lesion mask",
        "source": "ses-02 DWI and lesion-msk in space-ncct; no CBV/CBF input",
        "split_seed": manifest["split_seed"], "splits": summary,
        "patient_overlap_between_splits": 0, "source_config_sha256": hashes,
        "training_array_verification": verification,
        "validation_test_arrays_read": False,
        "recorded_runs": check_recorded_runs(project_root, summary, hashes,
                                             {subject: len(ids) for subject, ids in manifest["slice_ids_by_subject"].items()}),
    }
    return report, patients


def save_report(report, patients, output_dir):
    """Save machine-readable counts, one row per patient and a short review note."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (output_dir / "patients.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(patients[0]))
        writer.writeheader()
        writer.writerows(patients)
    lines = [
        "# DWI dataset audit", "", f"Generated (UTC): {report['created_at_utc']}", "",
        "An image means one paired 2D axial RAS slice, not one patient or one NIfTI file.", "",
        "| Split | Patients / volume pairs | Source slices | Dataset images | Excluded |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for split, row in report["splits"].items():
        lines.append(f"| {split} | {row['subjects']:,} | {row['source_slices']:,} | "
                     f"{row['dataset_slices']:,} | {row['excluded_slices']:,} |")
    train = report["splits"]["train"]
    lines += [
        "", f"Training uses {train['dataset_slices']:,} distinct images once per complete epoch.",
        "The current MedSAM2 loader follows recorded patient order and increasing selected slice IDs. "
        "It finishes each patient before the next, using the same order every epoch.",
        f"Batch size {train['batch_size']} within each patient gives {train['optimizer_updates_per_epoch']:,} "
        f"optimizer updates per epoch, including {train['partial_batches']} partial final batches.",
        f"25 complete epochs give {25 * train['dataset_slices']:,} image presentations; "
        "the number of distinct training images stays the same.", "",
        "Training selection is frozen from the original positive-DWI percentile normalization. "
        "It removes all-zero normalized inputs and does not select by lesion labels. "
        "Validation and test retain every source slice. Patient IDs do not overlap.", "",
        f"Recorded selected training labels: {train['recorded_lesion_positive_slices']:,} lesion-positive "
        f"and {train['recorded_lesion_negative_slices']:,} lesion-negative slices.",
        "Recorded label counts refer to untouched source masks, before letterbox resizing. "
        "The empty-target Dice policy changes the loss term, not the sample count. "
        "Intensity augmentation changes images in place and does not multiply the dataset. "
        "Brain-mask normalization retains the original frozen training index.", "",
        "All pairs passed the Dataset's source metadata and header/geometry checks. "
        "Validation/test voxel arrays were not read; no model was trained or evaluated.",
        "These inputs are ses-02 DWI already in space-ncct, paired with lesion-msk. "
        "They are not native acquisition-space MRI volumes.", "",
    ]
    verified = report["training_array_verification"]
    lines.append(
        "Training DWI selection and label counts were recomputed from all training volumes."
        if verified else
        "Training label counts above come from the frozen manifest; training arrays were not reread."
    )
    if verified:
        empty_subjects = ", ".join(verified["empty_reference_subjects_retained"])
        lines.append(f"Excluded lesion-positive slices: {verified['excluded_lesion_positive_slices']}. "
                     f"Retained patients with empty reference volumes: {empty_subjects}.")
    lines += ["", "## Saved experiment coverage", "",
              "| Run | Training epochs | Validation passes | Data order | Matches dataset |",
              "| --- | ---: | ---: | --- | --- |"]
    for row in report["recorded_runs"]:
        lines.append(f"| {row['run']} | {row['completed_training_epochs']} | "
                     f"{row['completed_validations']} | {row['data_order']} | yes |")
    (output_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output-dir", type=Path, help="Default: <project-root>/outputs/dataset_audit")
    parser.add_argument("--verify-training-inputs", action="store_true",
                        help="Reread all training DWI/labels and verify the original frozen slice selection.")
    args = parser.parse_args()
    root = args.project_root.resolve()
    report, patients = audit_dataset(root, verify_inputs=args.verify_training_inputs)
    output_dir = args.output_dir or root / "outputs" / "dataset_audit"
    save_report(report, patients, output_dir)
    print(f"Report: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
