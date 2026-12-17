"""Audit letterbox geometry and small-label retention on training data only."""

import argparse
import csv
import json
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dwi_segmentation.dataset import NativeDwiSliceDataset, normalize_dwi_slice
from dwi_segmentation.engine import make_training_loader
from dwi_segmentation.spatial import letterbox_geometry
from dwi_segmentation.train import load_training_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--normalization", choices=("none", "brain_mask_v1"), default="none")
    args = parser.parse_args()
    root = args.project_root.resolve()
    config = load_training_config(root / "configs/medsam2_dwi.json")
    torch.set_num_threads(2)
    dataset = NativeDwiSliceDataset(root, split="train", cache_size=1,
                                    normalization=args.normalization, spatial=config["spatial_preprocessing"])
    output = args.output_dir or root / "outputs/medsam2_letterbox_spatial_audit"
    output.mkdir(parents=True, exist_ok=True)
    rows, previews = [], []
    indices = {subject: [] for subject in dataset.subjects}
    for subject, z in dataset.slice_index:
        indices[subject].append(z)
    largest = max(dataset.subjects, key=lambda subject: dataset.plans[subject]["reoriented_shape"][1])
    square = next((subject for subject in dataset.subjects
                   if tuple(dataset.plans[subject]["reoriented_shape"][:2]) == (512, 512)), None)
    for number, subject in enumerate(dataset.subjects, 1):
        plan = dataset.plans[subject]
        reference = np.asanyarray(nib.load(dataset.pairs[subject][1]).dataobj)
        if not ((reference == 0) | (reference == 1)).all():
            raise ValueError("The source reference must remain binary.")
        reference = nib.orientations.apply_orientation(reference, plan["transform"])
        selected = np.array(reference[:, :, indices[subject]].transpose(2, 1, 0),
                            dtype=np.float32, copy=True)
        geometry = letterbox_geometry(selected.shape[1:])
        labels = torch.from_numpy(selected)[:, None]
        source_counts = labels.sum((1, 2, 3)).to(torch.int64).tolist()
        if geometry["source_hw"] != geometry["resized_hw"]:
            labels = F.interpolate(labels, size=geometry["resized_hw"], mode="nearest-exact")
        target_counts = labels.sum((1, 2, 3)).to(torch.int64).tolist()
        for z, source_count, target_count in zip(indices[subject], source_counts, target_counts):
            rows.append({"subject": subject, "slice_id": z, "source_h": geometry["source_hw"][0],
                         "source_w": geometry["source_hw"][1], "resized_h": geometry["resized_hw"][0],
                         "resized_w": geometry["resized_hw"][1], "source_reference_pixels": source_count,
                         "model_target_pixels": target_count,
                         "positive_target_lost": source_count > 0 and target_count == 0})
        lost_ids = [z for z, before, after in zip(indices[subject], source_counts, target_counts)
                    if before > 0 and after == 0]
        if subject in (dataset.subjects[0], largest, square):
            previews.append((subject, indices[subject][int(np.argmax(source_counts))]))
        if lost_ids and len(previews) < 6:
            previews.append((subject, lost_ids[0]))
        if number % 10 == 0 or number == len(dataset.subjects):
            print(f"Training masks checked: {number}/{len(dataset.subjects)}", flush=True)
    if len(rows) != len(dataset):
        raise RuntimeError("The spatial audit did not cover the selected training slices.")
    with (output / "training_slices.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    batching = {}
    for size in sorted({config["batch_size"], 16}):
        loader = make_training_loader(dataset, batch_size=size)
        batches = list(loader.batch_sampler)
        if [index for batch in batches for index in batch] != list(range(len(dataset))):
            raise RuntimeError("A batch-size choice changed training coverage/order.")
        if not all(len({dataset.slice_index[index][0] for index in batch}) == 1 for batch in batches):
            raise RuntimeError("A batch crosses a patient boundary.")
        batching[str(size)] = {"updates_per_epoch": len(batches),
                               "partial_batches": sum(len(batch) < size for batch in batches),
                               "selected_slices": len(dataset), "order_and_patient_boundaries_verified": True}
    lost = [row for row in rows if row["positive_target_lost"]]
    summary = {"scope": "all selected training masks; training-only image previews; no model updates",
               "spatial_preprocessing": dataset.spatial_config, "patients": len(dataset.subjects),
               "selected_slices": len(rows),
               "source_positive_slices": sum(row["source_reference_pixels"] > 0 for row in rows),
               "model_positive_slices": sum(row["model_target_pixels"] > 0 for row in rows),
               "positive_slices_lost_after_nearest_resize": len(lost), "lost_slices": lost,
               "batching": batching, "validation_test_arrays_read": False,
               "evaluation_reference": "untouched source masks; resized masks are used for training loss only"}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    previews = list(dict.fromkeys(previews))[:6]
    figure, axes = plt.subplots(len(previews), 4, figsize=(14, 4 * len(previews)), squeeze=False,
                                constrained_layout=True)
    lookup = {key: index for index, key in enumerate(dataset.slice_index)}
    audited_counts = {(row["subject"], row["slice_id"]): row["model_target_pixels"] for row in rows}
    for row_number, key in enumerate(previews):
        subject, z = key
        sample = dataset[lookup[key]]
        dwi, reference, limits = dataset._get_volume(subject)
        source_image = normalize_dwi_slice(dwi[:, :, z].T, limits)
        source_target = reference[:, :, z].T
        if int(sample["target"].sum()) != audited_counts[key]:
            raise RuntimeError("Vectorized mask audit differs from actual Dataset preprocessing.")
        values = [source_image, sample["image"][0].numpy(), source_target, sample["target"][0].numpy()]
        titles = [f"Source {source_image.shape}", "Model input (512, 512)",
                  f"Source mask: {int(source_target.sum())} pixels",
                  f"Model mask: {int(sample['target'].sum())} pixels"]
        for axis, values_array, title in zip(axes[row_number], values, titles):
            axis.imshow(values_array, cmap="gray", vmin=0, vmax=1, origin="lower")
            axis.set_title(f"{subject} slice {z}\n{title}", fontsize=9)
            axis.set_xticks([])
            axis.set_yticks([])
    dataset.volume_cache.clear()
    figure.savefig(output / "preprocessing_preview.png", dpi=120)
    plt.close(figure)
    print(json.dumps({key: value for key, value in summary.items() if key != "lost_slices"}, indent=2))
    print(f"Report: {output}", flush=True)


if __name__ == "__main__":
    main()
