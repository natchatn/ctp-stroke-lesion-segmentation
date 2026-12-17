"""Two diagnostic updates on real training slices; not a segmentation benchmark."""

import argparse
import json
from pathlib import Path
import sys
import time
from itertools import islice

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dwi_segmentation.dataset import NativeDwiSliceDataset
from dwi_segmentation.engine import make_training_loader
from dwi_segmentation.loss import bce_dice_loss, make_valid_mask
from dwi_segmentation.medsam2 import MedSAM2SliceModel
from dwi_segmentation.train import load_training_config
from dwi_segmentation.utils import seed_everything, select_device, synchronize_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--device", choices=("xpu", "cuda", "cpu", "auto"), default="auto")
    parser.add_argument("--normalization", choices=("none", "brain_mask_v1"), default="none")
    parser.add_argument("--batch-size", type=int, help="Default: current MedSAM2 config (2 for pipeline checks).")
    parser.add_argument("--output", type=Path, help="Optional output report; no model weights are saved.")
    args = parser.parse_args()
    root, device = args.project_root.resolve(), select_device(args.device)
    seed_everything(42)
    torch.set_num_threads(2)
    config = load_training_config(root / "configs/medsam2_dwi.json")
    batch_size = args.batch_size if args.batch_size is not None else config["batch_size"]
    dataset = NativeDwiSliceDataset(root, split="train", normalization=args.normalization,
                                    spatial=config["spatial_preprocessing"])
    loader = make_training_loader(dataset, batch_size=batch_size)
    model = MedSAM2SliceModel(root / "pretrained_ckpt/MedSAM2_2411.pt",
                              spatial_preprocessing=config["spatial_preprocessing"]).to(device).train()
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=1e-4)
    rows = []
    for step, sample in enumerate(islice(loader, 2), 1):
        image, target = sample["image"].to(device), sample["target"].to(device)
        valid = make_valid_mask(image, sample["padding"])
        original_target = target.clone()
        before = model.sam.sam_mask_decoder.output_hypernetworks_mlps[0].layers[-1].weight.detach().clone()
        optimizer.zero_grad(set_to_none=True)
        synchronize_device(device)
        started = time.perf_counter()
        logits = model(image)
        loss, bce, dice = bce_dice_loss(logits, target, valid, empty_target_dice="skip")
        loss.backward()
        for name, parameter in model.named_parameters():
            if parameter.requires_grad and (parameter.grad is None or not torch.isfinite(parameter.grad).all()):
                raise RuntimeError(f"Missing/non-finite gradient: {name}")
            if not parameter.requires_grad and parameter.grad is not None:
                raise RuntimeError(f"Frozen parameter received a gradient: {name}")
        optimizer.step()
        synchronize_device(device)
        if not torch.equal(original_target, target) or logits.shape != target.shape:
            raise RuntimeError("The model changed the target or its grid.")
        after = model.sam.sam_mask_decoder.output_hypernetworks_mlps[0].layers[-1].weight
        if torch.equal(before, after):
            raise RuntimeError("Optimizer did not update the segmentation head.")
        row = {"subjects": sample["subject"], "ras_slices": sample["slice_id"].tolist(),
               "source_reference_pixels": sample["reference_pixels"].tolist(),
               "model_target_pixels": sample["target_pixels"].tolist(),
               "shape": list(image.shape), "loss": float(loss.detach()), "bce": float(bce.detach()),
               "dice_loss": float(dice.detach()), "update_seconds": time.perf_counter() - started,
               "finite_gradients": True, "head_updated": True, "target_unchanged": True}
        rows.append(row)
        print(json.dumps(row), flush=True)
    report = {"scope": "two consecutive real training batches; diagnostic only", "device": str(device),
              "batch_size": batch_size, "spatial_preprocessing": dataset.spatial_config,
              "parameters": model.parameter_counts(), "samples": rows,
              "dwi_normalization": dataset.normalization_config,
              "validation_test_arrays_read": False, "checkpoint_saved": False}
    if dataset.brain_normalization is not None:
        report["normalization_cohort_sha256"] = dataset.brain_normalization.cohort_sha256
    if device.type == "xpu":
        report["peak_allocated_gib"] = torch.xpu.max_memory_allocated() / 2**30
    suffix = "_brainnorm" if dataset.brain_normalization is not None else ""
    filename = f"medsam2_letterbox_batch{batch_size}{suffix}_check.json"
    output = args.output or root / "outputs" / filename
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Passed. Report: {output}", flush=True)


if __name__ == "__main__":
    main()
