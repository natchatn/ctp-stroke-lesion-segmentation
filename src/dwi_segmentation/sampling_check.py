"""Compare patient-block and interleaved ordering on four training slices only."""

import argparse
import hashlib
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dwi_segmentation.dataset import NativeDwiSliceDataset
from dwi_segmentation.diagnostics import _plot_inspection
from dwi_segmentation.loss import bce_dice_loss, make_valid_mask
from dwi_segmentation.metrics import ForegroundOverlapAccumulator, foreground_overlap
from dwi_segmentation.model import UNet2D
from dwi_segmentation.utils import (
    environment_snapshot, file_hashes, seed_everything, select_device,
    synchronize_device, unpad_prediction, write_json,
)

EXAMPLES = [("sub-stroke0001", 21), ("sub-stroke0001", 29),
            ("sub-stroke0133", 26), ("sub-stroke0133", 34)]


def make_orders(updates, block_updates):
    """Equal exposures at every cycle boundary; only patient ordering differs."""
    if type(block_updates) is not int or block_updates < 2 or block_updates % 2:
        raise ValueError("Patient block length must be a positive even number of updates.")
    cycle = 2 * block_updates
    if type(updates) is not int or not cycle <= updates <= 2000 or updates % cycle:
        raise ValueError("Use up to 2000 updates, divisible by twice the patient block length.")
    blocked = ([0, 1] * (block_updates // 2) + [2, 3] * (block_updates // 2)) * (updates // cycle)
    interleaved = [0, 1, 2, 3] * (updates // 4)
    expected = Counter({index: updates // 4 for index in range(4)})
    if Counter(blocked) != expected or Counter(interleaved) != expected:
        raise RuntimeError("The two schedules must show every image equally often.")
    return {"patient_blocks": blocked, "interleaved": interleaved}


@torch.inference_mode()
def evaluate(model, batches, device, threshold):
    model.eval()
    accumulator = ForegroundOverlapAccumulator()
    losses, rows, examples = [], [], []
    for (subject, z), batch in zip(EXAMPLES, batches):
        image, target = batch["image"].to(device), batch["target"].to(device)
        logits = model(image)
        loss, _, _ = bce_dice_loss(logits, target, make_valid_mask(image, batch["padding"]),
                                   empty_target_dice="skip")
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite diagnostic evaluation loss.")
        losses.append(float(loss))
        padding, hw = batch["padding"][0], batch["source_hw"][0]
        probability = unpad_prediction(torch.sigmoid(logits)[0, 0], padding, hw).cpu().numpy()
        reference = unpad_prediction(batch["target"][0, 0], padding, hw).numpy().astype(np.uint8)
        source_image = unpad_prediction(batch["image"][0, 0], padding, hw).numpy()
        prediction = (probability >= threshold).astype(np.uint8)
        scores = foreground_overlap(prediction, reference)
        accumulator.update(prediction, reference)
        rows.append({"subject": subject, "slice_id": z, **scores,
                     "predicted_pixels": int(prediction.sum()),
                     "probability_max": float(probability.max()),
                     "reference_probability_median": float(np.median(probability[reference == 1]))
                     if reference.any() else None})
        examples.append({"subject": subject, "slice_id": z, "image": source_image,
                         "reference": reference, "probability": probability, "prediction": prediction})
    scores = accumulator.compute()
    return {"mean_loss": float(np.mean(losses)), "four_slice_iou": scores["iou"],
            "four_slice_dice": scores["dice"],
            "empty_target_fp": sum(row["false_positive"] for row in rows if row["empty_reference"]),
            "examples": rows}, examples


def run_arm(name, order, batches, initial_state, device, cycle, threshold):
    """Use identical fresh weights, optimizer settings and loss in both arms."""
    seed_everything(42)
    model = UNet2D(base_channels=16).to(device)
    model.load_state_dict(initial_state)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    history = []
    synchronize_device(device)
    started = time.perf_counter()

    def record(step):
        row, examples = evaluate(model, batches, device, threshold)
        row.update(optimizer_updates=step, elapsed_seconds=time.perf_counter() - started)
        history.append(row)
        print(f"{name:14s} | update {step:3d}/{len(order)} | loss={row['mean_loss']:.6f} | "
              f"IoU={row['four_slice_iou']:.6f} | empty-target FP={row['empty_target_fp']}", flush=True)
        return examples

    record(0)
    for step, index in enumerate(order, start=1):
        batch = batches[index]
        model.train()
        image, target = batch["image"].to(device), batch["target"].to(device)
        optimizer.zero_grad(set_to_none=True)
        loss, _, _ = bce_dice_loss(model(image), target, make_valid_mask(image, batch["padding"]),
                                   empty_target_dice="skip")
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite diagnostic training loss.")
        loss.backward()
        if step == 1 or step % cycle == 0:
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise RuntimeError("Missing or non-finite diagnostic gradient.")
        optimizer.step()
        if step % cycle == 0:
            examples = record(step)
    return {"order": order, "image_exposures": dict(Counter(order)), "history": history}, examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "xpu", "cuda", "auto"), default="xpu")
    parser.add_argument("--updates", type=int, default=800, help="Updates per arm; default 800.")
    parser.add_argument("--block-updates", type=int, default=40, help="Consecutive updates per patient in the blocked arm.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    orders = make_orders(args.updates, args.block_updates)
    project_root = args.project_root.resolve()
    device = select_device(args.device)
    print("Mode: training-only sampling-order comparison; two fresh models", flush=True)
    dataset = NativeDwiSliceDataset(project_root, split="train", cache_size=1)
    lookup = {key: index for index, key in enumerate(dataset.slice_index)}
    batches = []
    for subject, z in EXAMPLES:
        print(f"Reading {subject} | RAS slice {z}...", flush=True)
        batch = next(iter(DataLoader(Subset(dataset, [lookup[(subject, z)]]), batch_size=1,
                                    shuffle=False, num_workers=0)))
        if int(batch["target"].sum()) != int(batch["reference_pixels"][0]):
            raise RuntimeError("Diagnostic padding changed the reference pixel count.")
        batches.append(batch)
    if [int(b["reference_pixels"][0]) > 0 for b in batches] != [True, False, True, False]:
        raise RuntimeError("Expected two positive and two empty training references.")
    dataset.volume_cache.clear()
    threshold = dataset.config["prediction_probability_threshold"]
    seed_everything(42)
    initial_state = UNet2D(base_channels=16).state_dict()
    state_hash = hashlib.sha256()
    for name, tensor in initial_state.items():
        state_hash.update(name.encode())
        state_hash.update(tensor.numpy().tobytes())
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_dir = project_root / "experiments" / f"dwi_sampling_order_check_{timestamp}"
    report = {"diagnostic_only": True, "split": "train", "seed": 42, "batch_size": 1,
              "learning_rate": 0.0001, "empty_target_dice": "skip", "threshold": threshold,
              "updates_per_arm": args.updates, "block_updates": args.block_updates,
              "initial_weights_sha256": state_hash.hexdigest(), "environment": environment_snapshot(device),
              "preprocessing": dataset.config, "code_hashes": file_hashes(Path(__file__).parent.glob("*.py")),
              "limitation": "Two patients and four repeated slices; not full-cohort validation or proof of its failure cause.",
              "arms": {}}
    print(f"Device: {device} | updates per arm: {args.updates} | exposures per image: {args.updates // 4}")
    print(f"Patient blocks: {args.block_updates} updates on A, then {args.block_updates} on B.")
    print("Interleaved: A positive, A empty, B positive, B empty; repeat.", flush=True)
    for name, order in orders.items():
        result, examples = run_arm(name, order, batches, initial_state, device,
                                   2 * args.block_updates, threshold)
        report["arms"][name] = result
        write_json(output_dir / "comparison.json", report)
        _plot_inspection(examples, output_dir / f"{name}.png", None, threshold,
                         heading=f"Sampling diagnostic: {name} (four training slices only)")
    print("\nFinal four-slice results:")
    for name, arm in report["arms"].items():
        final = arm["history"][-1]
        print(f"  {name}: IoU={final['four_slice_iou']:.6f}, Dice={final['four_slice_dice']:.6f}")
    print("Comparison report:", output_dir / "comparison.json")
    print("No baseline checkpoint was loaded or saved; validation/test arrays were not read.")


if __name__ == "__main__":
    main()
