"""MedSAM2 2.5D comparison: adjacent slices, central mask, baseline shuffled training."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import tempfile
import time

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dwi_segmentation import engine, train as trainer, train_shuffled as shuffled
from dwi_segmentation.medsam2 import MedSAM2SliceModel
from dwi_segmentation.medsam2_25d import (
    ARCHITECTURE, MODE, INPUT_TRANSFORM, MedSAM2ContextDataset, MedSAM2ContextModel,
    context_settings, make_center_valid_mask,
)
from dwi_segmentation.utils import seed_everything, select_device, synchronize_device, write_json


def load_training_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if (config.get("architecture") != ARCHITECTURE or config.get("mode") != MODE
            or config.get("input_transform") != INPUT_TRANSFORM
            or config.get("context_input") != context_settings()):
        raise ValueError("Expected the recorded MedSAM2 adjacent-slice 2.5D protocol.")
    canonical = {k: v for k, v in config.items() if k != "context_input"}
    canonical.update(architecture="MedSAM2SliceModel", mode="automatic_2d_empty_prompt_no_video_memory",
                     input_transform="baseline_positive_dwi_p1_p99_then_letterbox512_rgb_imagenet_mean_std")
    with tempfile.TemporaryDirectory(prefix="medsam25d_config_") as folder:
        candidate = Path(folder) / "config.json"
        candidate.write_text(json.dumps(canonical, allow_nan=False), encoding="utf-8")
        validated = shuffled.load_training_config(candidate)
    return {**validated, "architecture": ARCHITECTURE, "mode": MODE,
            "input_transform": INPUT_TRANSFORM, "context_input": context_settings()}


@contextmanager
def training_adapters():
    """Scoped to a synchronous training process; always restore baseline globals."""
    previous = (trainer.load_training_config, trainer.NativeDwiSliceDataset, trainer.MedSAM2SliceModel,
                trainer.train_one_epoch, trainer.TRAINING_SOURCES, engine.make_valid_mask)
    trainer.load_training_config = load_training_config
    trainer.NativeDwiSliceDataset = MedSAM2ContextDataset
    trainer.MedSAM2SliceModel = MedSAM2ContextModel
    trainer.train_one_epoch = shuffled.train_one_epoch
    trainer.TRAINING_SOURCES = (*previous[4], "train_shuffled.py", "medsam2_25d.py", "train_25d.py")
    engine.make_valid_mask = make_center_valid_mask
    try:
        yield
    finally:
        (trainer.load_training_config, trainer.NativeDwiSliceDataset, trainer.MedSAM2SliceModel,
         trainer.train_one_epoch, trainer.TRAINING_SOURCES, engine.make_valid_mask) = previous


def run_training(project_root, config_path, run_dir, device, epochs=100, resume=False,
                 pretrained=None, medsam2_repo=None, batch_size=None):
    with training_adapters():
        print("MedSAM2 2.5D: channels = previous / central / next; target = central slice only.", flush=True)
        return trainer.run_training(project_root, config_path, run_dir, device, epochs, resume,
                                    pretrained, medsam2_repo, None, batch_size)


def check_context(project_root, config_path, *, batch_size=None, epoch=1):
    """Whole selected-index audit plus one real batch; no model/GPU is used."""
    config = load_training_config(config_path)
    size = config["batch_size"] if batch_size is None else batch_size
    if type(epoch) is not int or epoch < 1:
        raise ValueError("Epoch must be a positive integer.")
    dataset = MedSAM2ContextDataset(project_root, split="train", spatial=config["spatial_preprocessing"])
    sampler = shuffled.PatientSliceSampler(dataset, seed=config["seed"], patient_window=1)
    sampler.set_epoch(epoch - 1)
    loader = shuffled.make_training_loader(dataset, sampler, batch_size=size)
    batches = list(loader.batch_sampler)
    flat = [i for batch in batches for i in batch]
    assert sorted(flat) == list(range(len(dataset)))
    assert all(len({dataset.slice_index[i][0] for i in batch}) == 1 for batch in batches)
    assert batches == list(loader.batch_sampler)
    for subject, z in dataset.slice_index:
        ids = dataset.context_slice_ids(subject, z)
        assert ids[1] == z and max(ids) - min(ids) <= 2
    batch = next(iter(loader))
    assert batch["image"].shape[1:] == (3, 512, 512) and batch["target"].shape[1:] == (1, 512, 512)
    assert torch.isfinite(batch["image"]).all() and 0 <= batch["image"].min() <= batch["image"].max() <= 1
    assert ((batch["target"] == 0) | (batch["target"] == 1)).all()
    steps = list(dataset.ras_slice_steps_mm.values())
    return {"status": "PASS", "epoch": epoch, "batch_size": size, "patients": len(dataset.subjects),
            "slices": len(dataset), "updates": len(batches), "partial_batches": sum(len(x) < size for x in batches),
            "input_shape": list(batch["image"].shape), "target_shape": list(batch["target"].shape),
            "first_patient": batch["subject"][0], "central_slice_ids": batch["slice_id"].tolist(),
            "context_slice_ids": batch["context_slice_ids"].tolist(),
            "ras_grid_step_mm_range": [min(steps), max(steps)], "context_input": context_settings(),
            "note": "Spacing is the paired RAS grid step, not assumed original DWI acquisition thickness.",
            "model_or_gpu_loaded": False, "experiment_files_written": False}


def check_batch(project_root, config_path, device, *, pretrained=None, medsam2_repo=None, batch_size=None):
    """One full real 2.5D batch forward/backward/update, without saving training weights."""
    from dwi_segmentation.loss import bce_dice_loss
    root = Path(project_root).resolve()
    config = load_training_config(config_path)
    size = config["batch_size"] if batch_size is None else batch_size
    seed_everything(config["seed"])
    dataset = MedSAM2ContextDataset(root, split="train", spatial=config["spatial_preprocessing"])
    sampler = shuffled.PatientSliceSampler(dataset, seed=config["seed"], patient_window=1)
    loader = shuffled.make_training_loader(dataset, sampler, batch_size=size)
    ids = next((ids for ids in loader.batch_sampler if len(ids) == size), None)
    if ids is None:
        raise ValueError("No patient has enough selected central slices for the full check batch.")
    batch = torch.utils.data.default_collate([dataset[i] for i in ids])
    path = Path(pretrained) if pretrained is not None else root / "pretrained_ckpt" / config["pretrained_filename"]
    model = MedSAM2ContextModel(pretrained=path, repo=medsam2_repo,
                                spatial_preprocessing=config["spatial_preprocessing"]).to(device).train()
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=config["learning_rate"])
    image, target = batch["image"].to(device), batch["target"].to(device)
    synchronize_device(device)
    if device.type in ("xpu", "cuda"):
        getattr(torch, device.type).reset_peak_memory_stats(device)
    started = time.perf_counter()
    output = model(image)
    loss, bce, dice = bce_dice_loss(output, target, make_center_valid_mask(image, batch["padding"]),
                                    empty_target_dice=config["empty_target_dice"])
    loss.backward()
    failures = [n for n, p in model.named_parameters() if p.requires_grad and
                (p.grad is None or not torch.isfinite(p.grad).all())]
    if failures or not torch.isfinite(loss):
        raise RuntimeError(f"Missing/non-finite context gradients or loss: {failures[:5]}")
    probe = next(p for p in model.parameters() if p.requires_grad)
    before = probe.detach().clone()
    optimizer.step()
    synchronize_device(device)
    if torch.equal(before, probe) or not all(torch.isfinite(p).all() for p in model.parameters()):
        raise RuntimeError("The context optimizer update failed or produced non-finite weights.")
    return {"status": "PASS", "device": str(device), "precision": "float32",
            "input_shape": list(image.shape), "target_shape": list(target.shape),
            "patient": batch["subject"][0], "context_slice_ids": batch["context_slice_ids"].tolist(),
            "positive_slices": int(target.flatten(1).any(dim=1).sum()),
            "loss": float(loss.detach()), "bce": float(bce.detach()), "dice_loss": float(dice.detach()),
            "finite_gradients_and_updated_weights": True, "elapsed_seconds": time.perf_counter() - started,
            "peak_allocated_mib": (getattr(torch, device.type).max_memory_allocated(device) / 1024 ** 2
                                   if device.type in ("xpu", "cuda") else None),
            "experiment_files_written": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--config", type=Path, help="Default: configs/medsam2_dwi_25d.json")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--device", choices=("xpu", "cuda", "cpu", "auto"), default="auto")
    parser.add_argument("--batch-size", type=int, help="Default 16; resume must match the saved setting.")
    parser.add_argument("--epochs", type=int, default=100, help="Maximum TOTAL epochs, including completed epochs.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pretrained", type=Path)
    parser.add_argument("--medsam2-repo", type=Path)
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--check-context", action="store_true", help="Check indices and one real CPU batch; no model or GPU.")
    checks.add_argument("--check-batch", action="store_true", help="One real optimizer update; no experiment is written.")
    parser.add_argument("--epoch", type=int, default=1, help="Preview epoch for --check-context.")
    parser.add_argument("--report", type=Path, help="Optional JSON report for either check.")
    args = parser.parse_args()
    checking = args.check_context or args.check_batch
    if checking and (args.resume or args.run_dir is not None):
        parser.error("Checks do not use --resume or --run-dir")
    if not checking and (args.run_dir is None or args.report is not None):
        parser.error("Training requires --run-dir; --report applies to checks only")
    path = args.config or args.project_root / "configs" / "medsam2_dwi_25d.json"
    if args.check_context:
        result = check_context(args.project_root, path, batch_size=args.batch_size, epoch=args.epoch)
    elif args.check_batch:
        result = check_batch(args.project_root, path, select_device(args.device), pretrained=args.pretrained,
                             medsam2_repo=args.medsam2_repo, batch_size=args.batch_size)
    else:
        run_training(args.project_root, path, args.run_dir, select_device(args.device), args.epochs, args.resume,
                     args.pretrained, args.medsam2_repo, args.batch_size)
        return
    if args.report:
        write_json(args.report, result)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
