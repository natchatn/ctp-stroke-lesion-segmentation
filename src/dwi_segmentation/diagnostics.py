"""Bounded DWI learning checks and checkpoint previews; not full-cohort training."""

import math
import time
from pathlib import Path
from statistics import median

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from dwi_segmentation.dataset import NativeDwiSliceDataset, PatientSliceSampler
from dwi_segmentation.loss import bce_dice_loss, make_valid_mask
from dwi_segmentation.metrics import ForegroundOverlapAccumulator, foreground_overlap
from dwi_segmentation.model import UNet2D, build_model
from dwi_segmentation.utils import (
    file_hashes as _file_hashes, load_checkpoint, seed_everything,
    synchronize_device, unpad_prediction, write_json,
)


def run_one_update_check(project_root, device, subject="sub-stroke0001", slice_id=21, seed=42):
    """Connect the modules on one training slice; no checkpoint or full run."""
    seed_everything(seed)
    print("Mode: one-update integration check (train only)", flush=True)
    print("Selected device:", device, flush=True)
    started = time.perf_counter()
    dataset = NativeDwiSliceDataset(project_root, split="train", cache_size=1)
    if subject not in dataset.subjects:
        raise ValueError("The diagnostic subject must belong to the recorded training split.")
    index_lookup = {key: index for index, key in enumerate(dataset.slice_index)}
    key = (subject, slice_id)
    if key not in index_lookup:
        raise ValueError("The requested RAS slice is not in the selected training index.")
    loader = DataLoader(
        Subset(dataset, [index_lookup[key]]), batch_size=1, shuffle=False,
        num_workers=0, pin_memory=False,
    )
    print(f"Reading {subject} | RAS slice {slice_id}...", flush=True)
    batch = next(iter(loader))
    loading_seconds = time.perf_counter() - started
    source_pixels = int(batch["reference_pixels"][0])
    if batch["image"].shape != batch["target"].shape or batch["image"].shape[:2] != (1, 1):
        raise ValueError("Expected one paired single-channel slice.")
    if int(batch["target"].sum()) != source_pixels:
        raise ValueError("Padding changed the reference pixel count.")
    image = batch["image"].to(device)
    target = batch["target"].to(device)
    valid = make_valid_mask(image, batch["padding"])
    print("Input / target shape:", tuple(image.shape), tuple(target.shape), flush=True)
    print("Input / target devices:", image.device, target.device, flush=True)
    print("Source pixels used by loss:", int(valid.sum()), flush=True)

    # Create a fresh model; previous diagnostic weights are not reused.
    model = UNet2D(base_channels=16).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    print("Trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad), flush=True)
    model.train()
    initial_head_bias = model.head.bias.detach().clone()
    synchronize_device(device)
    started = time.perf_counter()
    print("Running forward, backward and one optimizer update...", flush=True)

    optimizer.zero_grad(set_to_none=True)
    logits = model(image)
    loss, bce, dice_loss = bce_dice_loss(logits, target, valid)
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite integration loss.")
    loss.backward()
    for name, parameter in model.named_parameters():
        if parameter.grad is None or not torch.isfinite(parameter.grad).all():
            raise RuntimeError(f"Missing or non-finite gradient: {name}")
    optimizer.step()
    synchronize_device(device)
    update_seconds = time.perf_counter() - started
    if torch.equal(initial_head_bias, model.head.bias.detach()):
        raise RuntimeError("The diagnostic optimizer update did not change the output bias.")
    if not all(torch.isfinite(parameter).all() for parameter in model.parameters()):
        raise RuntimeError("Non-finite model parameters after the update.")

    # Remove padding before evaluating the updated model's diagnostic slice.
    model.eval()
    with torch.no_grad():
        updated_logits = model(image)
        updated_loss, _, _ = bce_dice_loss(updated_logits, target, valid)
        if not torch.isfinite(updated_loss):
            raise RuntimeError("Non-finite loss after the diagnostic update.")
        prediction = torch.sigmoid(updated_logits) >= dataset.config["prediction_probability_threshold"]
        source_prediction = unpad_prediction(prediction, batch["padding"][0], batch["source_hw"][0])
        source_target = unpad_prediction(target, batch["padding"][0], batch["source_hw"][0])
    prediction_array = source_prediction[0, 0].cpu().numpy()
    target_array = source_target[0, 0].cpu().numpy()
    if int(source_target.sum()) != source_pixels:
        raise RuntimeError("Unpadding changed the reference pixel count.")
    scores = foreground_overlap(prediction_array, target_array)
    report = {
        "subject": subject, "slice_id": slice_id, "seed": seed,
        "device": str(device), "optimizer_updates": 1,
        "loss_before": float(loss.detach()), "loss_after": float(updated_loss),
        "bce_before": float(bce.detach()), "dice_loss_before": float(dice_loss.detach()),
        "reference_pixels": source_pixels, "iou": scores["iou"], "dice": scores["dice"],
        "loading_seconds": loading_seconds, "update_seconds": update_seconds,
    }
    print(f"Loss before: {report['loss_before']:.6f} "
          f"(BCE={report['bce_before']:.6f}, soft-Dice loss={report['dice_loss_before']:.6f})")
    print(f"Loss after one update: {report['loss_after']:.6f}")
    print("Output logits shape:", tuple(updated_logits.shape))
    print("Unpadded prediction shape:", prediction_array.shape)
    print("Reference pixels before -> after unpadding:", source_pixels, "->", int(source_target.sum()))
    print(f"Diagnostic slice IoU={scores['iou']:.6f}, Dice={scores['dice']:.6f} (not validation)")
    print(f"Data loading: {loading_seconds:.2f}s | first optimizer update: {update_seconds:.2f}s")
    print("Model gradient and parameter-update checks: passed")
    print("Integration check: passed (one training slice; one optimizer update)")
    print("No checkpoint was saved; validation/test arrays were not read.")
    return report


def run_timing_benchmark(project_root, device, updates_per_subject=5, seed=42):
    """Time a fresh model on two training patients; the result is not validation."""
    if type(updates_per_subject) is not int or not 2 <= updates_per_subject <= 20:
        raise ValueError("Use 2 to 20 diagnostic updates per patient.")
    seed_everything(seed)
    print("Mode: bounded timing benchmark (train only)", flush=True)
    print("Selected device:", device, flush=True)
    dataset = NativeDwiSliceDataset(project_root, split="train", cache_size=1)
    subjects = ["sub-stroke0001", "sub-stroke0133"]
    sampler = PatientSliceSampler(
        dataset, seed=seed, subjects=subjects, max_slices_per_subject=updates_per_subject,
    )
    if len(sampler) != len(subjects) * updates_per_subject:
        raise ValueError("Not enough selected training slices for the requested benchmark.")
    loader = DataLoader(dataset, batch_size=1, sampler=sampler, num_workers=0, pin_memory=False)
    model = UNet2D(base_channels=16).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    print("Benchmark patients:", subjects, flush=True)
    print("Planned optimizer updates:", len(sampler), flush=True)
    print("Patient and slice order are shuffled; each patient's slices stay together.", flush=True)
    synchronize_device(device)
    started = time.perf_counter()
    iterator = iter(loader)
    rows = []
    visited_subjects = set()
    previous_subject = None

    for step in range(1, len(sampler) + 1):
        loading_started = time.perf_counter()
        batch = next(iterator)
        loading_seconds = time.perf_counter() - loading_started
        subject = batch["subject"][0]
        first_for_subject = subject not in visited_subjects
        if subject != previous_subject and not first_for_subject:
            raise RuntimeError("Sampler revisited a patient after leaving its block.")
        visited_subjects.add(subject)
        previous_subject = subject
        reference_pixels = int(batch["reference_pixels"][0])
        if int(batch["target"].sum()) != reference_pixels:
            raise RuntimeError("Padding changed the reference pixel count.")

        synchronize_device(device)
        update_started = time.perf_counter()
        image = batch["image"].to(device)
        target = batch["target"].to(device)
        valid = make_valid_mask(image, batch["padding"])
        optimizer.zero_grad(set_to_none=True)
        logits = model(image)
        loss, _, _ = bce_dice_loss(logits, target, valid)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite benchmark loss.")
        loss.backward()
        optimizer.step()
        synchronize_device(device)
        update_seconds = time.perf_counter() - update_started

        if first_for_subject:
            for name, parameter in model.named_parameters():
                if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                    raise RuntimeError(f"Missing or non-finite benchmark gradient: {name}")
        row = {
            "step": step, "subject": subject, "slice_id": int(batch["slice_id"][0]),
            "shape": tuple(image.shape), "first_for_subject": first_for_subject,
            "reference_pixels": reference_pixels, "loss": float(loss.detach()),
            "loading_seconds": loading_seconds, "update_seconds": update_seconds,
        }
        rows.append(row)
        print(f"Step {step:2d}/{len(sampler)} | {subject} slice {row['slice_id']} | "
              f"shape={row['shape']} | loss={row['loss']:.4f} | "
              f"load={loading_seconds:.3f}s | update={update_seconds:.3f}s", flush=True)

    synchronize_device(device)
    elapsed = time.perf_counter() - started
    if not all(torch.isfinite(parameter).all() for parameter in model.parameters()):
        raise RuntimeError("Non-finite parameters after the timing benchmark.")
    if visited_subjects != set(subjects):
        raise RuntimeError("The benchmark did not visit both selected training patients.")
    subsequent_times = [row["update_seconds"] for row in rows if not row["first_for_subject"]]
    print("\nCompleted optimizer updates:", len(rows))
    print(f"Total loading time: {sum(row['loading_seconds'] for row in rows):.3f}s")
    print(f"Median subsequent-update time: {median(subsequent_times):.3f}s")
    print("The median excludes the first update for each patient.")
    print(f"Measured loop time: {elapsed:.3f}s (imports, model setup and header indexing excluded)")
    print("Timing benchmark: passed")
    print("No checkpoint was saved; validation/test arrays were not read.")
    return rows


def _probability_stats(values):
    if values.size == 0:
        return None
    return {"count": int(values.size), "min": float(values.min()), "max": float(values.max()),
            "mean": float(values.mean()), "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95))}


def _plot_inspection(examples, output_path, epoch, threshold, heading=None):
    """Radiological display only; source/model arrays are not modified."""
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(len(examples), 4, figsize=(14, 3.4*len(examples)),
                                constrained_layout=True, squeeze=False)
    for row, example in enumerate(examples):
        image, reference = example["image"], example["reference"]
        probability, prediction = example["probability"], example["prediction"]
        axes[row, 0].imshow(image, cmap="gray", origin="lower", vmin=0, vmax=1)
        if reference.any():
            axes[row, 0].contour(reference, levels=[0.5], colors="red", linewidths=0.8)
        axes[row, 1].imshow(reference, cmap="gray", origin="lower", vmin=0, vmax=1)
        probability_image = axes[row, 2].imshow(probability, cmap="viridis", origin="lower", vmin=0, vmax=1)
        axes[row, 3].imshow(prediction, cmap="gray", origin="lower", vmin=0, vmax=1)
        titles = [f"{example['subject']} | slice {example['slice_id']}\nDWI + reference (display only)",
                  "Follow-up infarct reference", "Sigmoid output (fixed 0-1)",
                  f"Binary prediction >= {threshold}"]
        for axis, title in zip(axes[row], titles):
            axis.set_title(title, fontsize=9)
            axis.invert_xaxis()
            axis.set_xticks([])
            axis.set_yticks([])
            for x, y, label in ((.03,.5,"R"),(.97,.5,"L"),(.5,.97,"A"),(.5,.03,"P")):
                axis.text(x, y, label, transform=axis.transAxes, color="white",
                          fontsize=8, ha="center", va="center")
    figure.colorbar(probability_image, ax=axes[:, 2].tolist(), shrink=.7, label="Model sigmoid output")
    figure.suptitle(heading or f"Checkpoint epoch {epoch}: training examples only")
    figure.savefig(output_path, dpi=130)
    plt.close(figure)


@torch.inference_mode()
def inspect_checkpoint(project_root, device, run_dir=None, checkpoint_path=None):
    """Inspect four fixed training slices without changing weights or thresholds."""
    project_root = Path(project_root).resolve()
    if run_dir is None:
        run_dir = Path(checkpoint_path).resolve().parent if checkpoint_path is not None else (
            project_root/"experiments"/"dwi_unet_native_seed42"
        )
    run_dir = Path(run_dir).resolve()
    checkpoint_path = Path(checkpoint_path).resolve() if checkpoint_path is not None else run_dir/"last.pt"
    checkpoint = load_checkpoint(checkpoint_path)
    config_paths = [project_root/"configs"/name for name in (
        "dwi_patient_split_seed42.json", "dwi_preprocessing_native_baseline.json",
        "dwi_native_training_slices_seed42.json", "dwi_geometry_review.json",
    )]
    if checkpoint["source_config_hashes"] != _file_hashes(config_paths):
        raise ValueError("The checkpoint's frozen dataset manifests differ from current files.")
    dataset = NativeDwiSliceDataset(project_root, split="train", cache_size=1,
                                    contrast=checkpoint["settings"].get("contrast_preprocessing"),
                                    normalization=checkpoint["settings"].get("dwi_normalization"),
                                    normalization_cohort=checkpoint["settings"].get("normalization_cohort_sha256"))
    if dataset.config != checkpoint["settings"]["preprocessing"]:
        raise ValueError("Checkpoint and Dataset preprocessing differ.")
    model = build_model(checkpoint["settings"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    if not all(torch.isfinite(parameter).all() for parameter in model.parameters()):
        raise RuntimeError("Checkpoint contains non-finite weights.")
    requested = [("sub-stroke0001", 21), ("sub-stroke0001", 29),
                 ("sub-stroke0133", 26), ("sub-stroke0133", 34)]
    index_lookup = {key: index for index, key in enumerate(dataset.slice_index)}
    threshold = dataset.config["prediction_probability_threshold"]
    rows, examples = [], []
    print("Mode: checkpoint inspection (four training slices only)", flush=True)
    print("Checkpoint:", checkpoint_path, "| epoch:", checkpoint["epoch"], flush=True)
    print("Device:", device, "| fixed probability threshold:", threshold, flush=True)
    print("Contrast preprocessing:", dataset.contrast_config, flush=True)
    print("DWI normalization:", dataset.normalization_config, flush=True)
    for subject, z in requested:
        if (subject, z) not in index_lookup:
            raise ValueError("An inspection example is outside the selected training index.")
        print(f"Reading {subject} | RAS slice {z}...", flush=True)
        loader = DataLoader(Subset(dataset, [index_lookup[(subject, z)]]), batch_size=1,
                            shuffle=False, num_workers=0, pin_memory=False)
        batch = next(iter(loader))
        logits = model(batch["image"].to(device))
        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite checkpoint prediction.")
        padding, source_hw = batch["padding"][0], batch["source_hw"][0]
        source_logits = unpad_prediction(logits[0, 0], padding, source_hw).cpu().numpy()
        probability = unpad_prediction(torch.sigmoid(logits)[0, 0], padding, source_hw).cpu().numpy()
        image = unpad_prediction(batch["image"][0, 0], padding, source_hw).numpy()
        reference = unpad_prediction(batch["target"][0, 0], padding, source_hw).numpy().astype(np.uint8)
        if int(reference.sum()) != int(batch["reference_pixels"][0]):
            raise RuntimeError("Inspection unpadding changed the reference pixel count.")
        prediction = (probability >= threshold).astype(np.uint8)
        scores = foreground_overlap(prediction, reference)
        reference_positive = reference == 1
        row = {"subject": subject, "slice_id": z, "source_hw": list(image.shape),
               "reference_pixels": int(reference.sum()), "predicted_pixels": int(prediction.sum()),
               "logits_min": float(source_logits.min()), "logits_max": float(source_logits.max()),
               "probability_all_source_pixels": _probability_stats(probability),
               "probability_in_reference": _probability_stats(probability[reference_positive]),
               "probability_nonzero_dwi_outside_reference": _probability_stats(
                   probability[(image > 0) & ~reference_positive]), **scores}
        rows.append(row)
        examples.append({"subject": subject, "slice_id": z, "image": image,
                         "reference": reference, "probability": probability, "prediction": prediction})
        print(f"  Reference / predicted pixels: {row['reference_pixels']} / {row['predicted_pixels']}")
        print(f"  Source logits min/max: {row['logits_min']:.6g} / {row['logits_max']:.6g}")
        all_stats = row["probability_all_source_pixels"]
        print(f"  Source probability mean/max: {all_stats['mean']:.6g} / {all_stats['max']:.6g}")
        for label, key in (("Reference ROI", "probability_in_reference"),
                           ("Nonzero DWI outside reference", "probability_nonzero_dwi_outside_reference")):
            stats = row[key]
            if stats is not None:
                print(f"  {label} probability median/max: {stats['median']:.6g} / {stats['max']:.6g}")
        print(f"  Slice IoU={scores['iou']:.6f}, Dice={scores['dice']:.6f}")
    output_json = run_dir/f"prediction_inspection_epoch{checkpoint['epoch']:03d}.json"
    output_png = run_dir/f"prediction_inspection_epoch{checkpoint['epoch']:03d}.png"
    write_json(output_json, {"checkpoint": str(checkpoint_path), "epoch": checkpoint["epoch"],
                             "split": "train", "threshold": threshold, "examples": rows})
    _plot_inspection(examples, output_png, checkpoint["epoch"], threshold)
    print("Inspection report:", output_json)
    print("Inspection figure:", output_png)
    print("Checkpoint inspection: passed; weights and threshold were not changed.")
    print("No optimizer updates; validation/test arrays were not read.")
    return rows


def run_native_overfit_check(project_root, device, updates=200, learning_rate=1e-3,
                            empty_target_dice="include"):
    """Repeat four native-resolution training slices with a fresh model, batch one."""
    if type(updates) is not int or not 4 <= updates <= 2000 or updates % 4:
        raise ValueError("Use 4 to 2000 updates, in multiples of four.")
    if not math.isfinite(learning_rate) or not 0 < learning_rate <= 0.01:
        raise ValueError("Diagnostic learning rate must be finite, positive and at most 0.01.")
    if empty_target_dice not in ("include", "skip"):
        raise ValueError("Empty-target Dice policy must be include or skip.")
    project_root = Path(project_root).resolve()
    seed_everything(42)
    dataset = NativeDwiSliceDataset(project_root, split="train", cache_size=1)
    requested = [("sub-stroke0001", 21), ("sub-stroke0001", 29),
                 ("sub-stroke0133", 26), ("sub-stroke0133", 34)]
    lookup = {key: index for index, key in enumerate(dataset.slice_index)}
    batches = []
    print("Mode: four-slice native-resolution learning diagnostic (train only)", flush=True)
    for subject, z in requested:
        if (subject, z) not in lookup:
            raise ValueError("An overfit example is outside the selected training index.")
        batch = next(iter(DataLoader(Subset(dataset, [lookup[(subject, z)]]), batch_size=1,
                                    shuffle=False, num_workers=0, pin_memory=False)))
        if int(batch["target"].sum()) != int(batch["reference_pixels"][0]):
            raise RuntimeError("Padding changed the diagnostic reference pixel count.")
        batches.append(batch)
        print(f"  {subject} | RAS slice {z} | shape={tuple(batch['image'].shape)} | "
              f"reference pixels={int(batch['reference_pixels'][0])}", flush=True)
    if [int(batch["reference_pixels"][0]) > 0 for batch in batches] != [True, False, True, False]:
        raise ValueError("Expected two lesion-positive and two empty-target diagnostic slices.")
    dataset.volume_cache.clear()
    model = UNet2D(base_channels=16).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    threshold = dataset.config["prediction_probability_threshold"]
    initial_bias = model.head.bias.detach().clone()
    print("Device:", device, "| fresh model | batch size: 1 | Adam learning rate:", learning_rate)
    print("Empty-target Dice policy:", empty_target_dice)
    print(f"Planned optimizer updates: {updates}; the same four slices repeat in fixed order.", flush=True)
    started = time.perf_counter()
    history = []

    @torch.inference_mode()
    def evaluate(step):
        model.eval()
        examples, rows, losses = [], [], []
        accumulator = ForegroundOverlapAccumulator()
        empty_target_fp = 0
        for (subject, z), batch in zip(requested, batches):
            image, target = batch["image"].to(device), batch["target"].to(device)
            logits = model(image)
            loss, _, _ = bce_dice_loss(logits, target, make_valid_mask(image, batch["padding"]),
                                     empty_target_dice=empty_target_dice)
            losses.append(float(loss))
            padding, hw = batch["padding"][0], batch["source_hw"][0]
            probability = unpad_prediction(torch.sigmoid(logits)[0, 0], padding, hw).cpu().numpy()
            source_image = unpad_prediction(batch["image"][0, 0], padding, hw).numpy()
            reference = unpad_prediction(batch["target"][0, 0], padding, hw).numpy().astype(np.uint8)
            prediction = (probability >= threshold).astype(np.uint8)
            scores = foreground_overlap(prediction, reference)
            accumulator.update(prediction, reference)
            if scores["empty_reference"]:
                empty_target_fp += scores["false_positive"]
            rows.append({"subject": subject, "slice_id": z, **scores,
                         "probability_max": float(probability.max())})
            examples.append({"subject": subject, "slice_id": z, "image": source_image,
                             "reference": reference, "probability": probability, "prediction": prediction})
        total_scores = accumulator.compute()
        snapshot = {"optimizer_updates": step, "mean_loss": float(np.mean(losses)),
                    "pooled_foreground_iou": total_scores["iou"], "pooled_foreground_dice": total_scores["dice"],
                    "empty_target_fp": empty_target_fp, "elapsed_seconds": time.perf_counter()-started,
                    "examples": rows}
        history.append(snapshot)
        print(f"Step {step:3d}/{updates} | loss={snapshot['mean_loss']:.6f} | "
              f"four-slice IoU={total_scores['iou']:.6f} | empty-target FP={empty_target_fp} | "
              f"elapsed={snapshot['elapsed_seconds']:.1f}s", flush=True)
        return examples

    evaluate(0)
    for step in range(1, updates + 1):
        batch = batches[(step - 1) % len(batches)]
        model.train()
        image, target = batch["image"].to(device), batch["target"].to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(image)
        loss, _, _ = bce_dice_loss(logits, target, make_valid_mask(image, batch["padding"]),
                                 empty_target_dice=empty_target_dice)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite native overfit loss.")
        loss.backward()
        if step == 1 or step % 25 == 0:
            for name, parameter in model.named_parameters():
                if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                    raise RuntimeError(f"Missing or non-finite diagnostic gradient: {name}")
        optimizer.step()
        if step % 25 == 0 or step == updates:
            examples = evaluate(step)
    if torch.equal(initial_bias, model.head.bias.detach()):
        raise RuntimeError("The diagnostic model's output bias did not update.")
    folder_name = "dwi_native_four_slice_check"
    if learning_rate != 1e-3:
        folder_name += "_lr" + format(learning_rate, ".6g").replace(".", "p")
    if updates != 200:
        folder_name += f"_updates{updates}"
    if empty_target_dice != "include":
        folder_name += "_emptydice_skip"
    output_dir = project_root/"experiments"/folder_name
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path, figure_path = output_dir/"diagnostic.json", output_dir/"diagnostic.png"
    write_json(report_path, {"diagnostic_only": True, "seed": 42, "device": str(device),
                             "updates": updates, "batch_size": 1, "learning_rate": learning_rate,
                             "empty_target_dice": empty_target_dice,
                             "threshold": threshold, "preprocessing": dataset.config, "history": history})
    _plot_inspection(examples, figure_path, None, threshold,
                     heading=f"Four-slice diagnostic: {updates} updates, lr={learning_rate:g}, empty Dice={empty_target_dice} (not validation)")
    print("Diagnostic report:", report_path)
    print("Diagnostic figure:", figure_path)
    print("Learning diagnostic completed; review IoU and masks to judge whether learning succeeded.")
    print("No baseline checkpoint was loaded or saved; validation/test arrays were not read.")
    return history
