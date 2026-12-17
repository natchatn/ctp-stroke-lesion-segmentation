"""Review learning curves and selected validation slices from the best checkpoint."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dwi_segmentation.dataset import NativeDwiSliceDataset
from dwi_segmentation.diagnostics import _plot_inspection
from dwi_segmentation.metrics import foreground_overlap
from dwi_segmentation.model import build_model
from dwi_segmentation.spatial import restore_source_grid
from dwi_segmentation.utils import file_hashes, load_checkpoint, select_device, unpad_prediction, write_json


def plot_history(history, output_path):
    """Plot recorded metrics only; no medical images or model inference."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    completed = [row for row in history if row.get("validation") is not None]
    if not completed:
        raise ValueError("No completed validation epochs to review.")
    epochs = [row["epoch"] for row in completed]
    best = max(completed, key=lambda row: row["validation"]["mean_patient_iou"])
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    axes[0].plot(epochs, [r["training"]["mean_loss"] for r in completed], "o-", label="Train (during updates)")
    axes[0].plot(epochs, [r["validation"]["mean_slice_loss"] for r in completed], "o-", label="Validation (fixed weights)")
    axes[0].set(title="BCE + soft-Dice loss", ylabel="Mean slice loss")
    axes[1].plot(epochs, [r["validation"]["mean_patient_iou"] for r in completed], "o-", label="IoU")
    axes[1].plot(epochs, [r["validation"]["mean_patient_dice"] for r in completed], "o-", label="Dice")
    axes[1].set(title="Validation: mean foreground score per patient", ylabel="Score", ylim=(0, 1))
    for axis in axes:
        axis.axvline(best["epoch"], color="gray", linestyle="--", label=f"Best IoU: epoch {best['epoch']}")
        axis.set(xlabel="Epoch", xticks=epochs)
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return best["epoch"]


@torch.inference_mode()
def review_checkpoint(project_root, run_dir, device, subjects, best_epoch):
    """Reference selects display slices only; model input contains DWI alone."""
    checkpoint_path = run_dir / "best.pt"
    checkpoint = load_checkpoint(checkpoint_path)
    if checkpoint["status"] != "complete" or checkpoint["epoch"] != best_epoch:
        raise ValueError("best.pt does not match the best completed epoch in history.json.")
    config_paths = [project_root / "configs" / name for name in (
        "dwi_patient_split_seed42.json", "dwi_preprocessing_native_baseline.json",
        "dwi_native_training_slices_seed42.json", "dwi_geometry_review.json",
    )]
    if checkpoint["source_config_hashes"] != file_hashes(config_paths):
        raise ValueError("Frozen dataset configs differ from the checkpoint.")
    dataset = NativeDwiSliceDataset(project_root, split="validation", cache_size=1,
                                    contrast=checkpoint["settings"].get("contrast_preprocessing"),
                                    normalization=checkpoint["settings"].get("dwi_normalization"),
                                    normalization_cohort=checkpoint["settings"].get("normalization_cohort_sha256"),
                                    spatial=checkpoint["settings"].get("spatial_preprocessing"))
    if dataset.config != checkpoint["settings"]["preprocessing"]:
        raise ValueError("Dataset and checkpoint preprocessing differ.")
    if not subjects or len(subjects) != len(set(subjects)) or not set(subjects) <= set(dataset.subjects):
        raise ValueError("Review subjects must be unique members of the validation split.")
    model = build_model(checkpoint["settings"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Checkpoint contains non-finite weights.")
    validation = checkpoint["history"][-1]["validation"]
    patient_rows = {row["subject"]: row for row in validation["patients"]}
    lookup = {key: index for index, key in enumerate(dataset.slice_index)}
    threshold = dataset.config["prediction_probability_threshold"]
    rows, examples = [], []
    print(f"Checkpoint: {checkpoint_path} | epoch: {best_epoch} | device: {device}")
    print("Slice scores below are display examples; patient scores use the existing full-volume validation.")
    for subject in subjects:
        print(f"Reading validation subject: {subject}...", flush=True)
        _, reference_volume, _ = dataset._get_volume(subject)
        counts = np.count_nonzero(reference_volume, axis=(0, 1))
        z = int(np.argmax(counts)) if counts.any() else reference_volume.shape[2] // 2
        batch = next(iter(DataLoader(Subset(dataset, [lookup[(subject, z)]]),
                                    batch_size=1, shuffle=False, num_workers=0)))
        logits = model(batch["image"].to(device))
        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite review prediction.")
        padding, hw = batch["padding"][0], batch["source_hw"][0]
        resized_hw = batch.get("resized_hw", batch["source_hw"])[0]
        image = restore_source_grid(batch["image"][0, 0], padding, hw, resized_hw).numpy()
        reference = reference_volume[:, :, z].T
        if dataset.spatial_config is None:
            original_target = unpad_prediction(batch["target"][0, 0], padding, hw).numpy()
            if not np.array_equal(original_target, reference):
                raise RuntimeError("Review target is not aligned with the source reference.")
        probability = torch.sigmoid(restore_source_grid(logits[0, 0], padding, hw, resized_hw)).cpu().numpy()
        prediction = (probability >= threshold).astype(np.uint8)
        scores = foreground_overlap(prediction, reference)
        patient = patient_rows[subject]
        rows.append({"subject": subject, "ras_slice_id": z,
                     "slice_selection": "largest reference slice; middle slice if reference is empty",
                     "reference_pixels": int(reference.sum()), "predicted_pixels": int(prediction.sum()),
                     "display_slice_scores": scores, "recorded_full_patient_scores": patient})
        examples.append({"subject": subject, "slice_id": z, "image": image,
                         "reference": reference, "probability": probability, "prediction": prediction})
        print(f"  Full patient: IoU={patient['iou']:.6f}, Dice={patient['dice']:.6f}")
        print(f"  Display slice {z}: reference={int(reference.sum())}, prediction={int(prediction.sum())} pixels")
        print(f"  Display slice only: IoU={scores['iou']:.6f}, Dice={scores['dice']:.6f}")
    dataset.volume_cache.clear()
    return {"checkpoint": str(checkpoint_path), "epoch": best_epoch, "split": "validation",
            "threshold": threshold, "scope": "Selected slices only; full-patient scores copied from completed validation.",
            "examples": rows}, examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--device", choices=("cpu", "xpu", "cuda", "auto"), default="xpu")
    parser.add_argument("--subjects", nargs="+", default=["sub-stroke0167", "sub-stroke0084", "sub-stroke0043"])
    parser.add_argument("--curves-only", action="store_true", help="Plot saved history without model inference.")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
    output_dir = run_dir / "review"
    output_dir.mkdir(exist_ok=True)
    best_epoch = plot_history(history, output_dir / "learning_curves.png")
    print("Learning curves:", output_dir / "learning_curves.png")
    if args.curves_only:
        print("History-only review; no medical image arrays were loaded.")
        return
    report, examples = review_checkpoint(args.project_root.resolve(), run_dir,
                                         select_device(args.device), args.subjects, best_epoch)
    report_path = output_dir / f"validation_examples_epoch{best_epoch:03d}.json"
    figure_path = output_dir / f"validation_examples_epoch{best_epoch:03d}.png"
    write_json(report_path, report)
    _plot_inspection(examples, figure_path, best_epoch, report["threshold"],
                     heading=f"Validation examples: best epoch {best_epoch} | reference-selected slices | radiological display")
    print("Review report:", report_path)
    print("Review figure:", figure_path)
    print("No optimizer updates or checkpoint changes; test arrays were not read.")


if __name__ == "__main__":
    main()
