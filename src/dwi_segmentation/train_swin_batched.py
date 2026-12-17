"""Swin-U-Net with the same letterbox, shuffled batches and IoU controls as MedSAM2.

Start a separate experiment from official Swin-T pretrained weights. Existing
Swin native-resolution and MedSAM2 training entry points are left unchanged.
"""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import sys
import time

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dwi_segmentation.dataset import NativeDwiSliceDataset, PatientSliceSampler
from dwi_segmentation.engine import validate_patients
from dwi_segmentation.loss import bce_dice_loss, make_valid_mask
from dwi_segmentation.model import SWIN_CONFIG, build_model
from dwi_segmentation.spatial import spatial_preprocessing_settings
from dwi_segmentation.train_shuffled import (
    DATA_ORDER, SAMPLER_NAME, make_training_loader, train_one_epoch,
)
from dwi_segmentation.utils import (
    TrainingCallbacks, environment_snapshot, file_hashes, load_checkpoint,
    restore_rng_state, save_checkpoint, seed_everything, select_device,
    synchronize_device, write_json,
)


CHECKPOINT_SHA256 = "9f71c168d837d1b99dd1dc29e14990a7a9e8bdc5f673d46b04fe36fe15590ad3"
DATA_CONFIGS = (
    "dwi_patient_split_seed42.json", "dwi_preprocessing_native_baseline.json",
    "dwi_native_training_slices_seed42.json", "dwi_geometry_review.json",
)
TRAINING_SOURCES = (
    "train_swin_batched.py", "train_shuffled.py", "model.py", "engine.py", "dataset.py",
    "normalization.py", "spatial.py", "loss.py", "metrics.py", "utils.py",
)


def load_training_config(path, *, batch_size=None, activation_checkpoint=None):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    fixed = {
        "architecture": "SwinUnet2D", "seed": 42, "model_config": SWIN_CONFIG,
        "pretrained_filename": "swin_tiny_patch4_window7_224.pth",
        "pretrained_sha256": CHECKPOINT_SHA256, "precision": "float32",
        "spatial_preprocessing": "letterbox_512_v1", "data_order": DATA_ORDER,
        "sampler": SAMPLER_NAME, "patient_window": 1, "batching": "within_patient_keep_last",
        "optimizer": "Adam", "empty_target_dice": "skip",
        "validation_metric_aggregation": "mean_patient_foreground_overlap",
        "callback_monitor": "mean_patient_iou", "test_usage": "held_out",
    }
    controls = {"batch_size", "learning_rate", "scheduler", "early_stopping"}
    if set(config) != set(fixed) | controls or any(config.get(k) != v for k, v in fixed.items()):
        raise ValueError("Config does not match the Swin letterbox/shuffled protocol.")
    if batch_size is not None:
        config["batch_size"] = batch_size
    if type(config["batch_size"]) is not int or config["batch_size"] < 1:
        raise ValueError("Batch size must be a positive integer.")
    if not math.isfinite(config["learning_rate"]) or not 0 < config["learning_rate"] <= 0.01:
        raise ValueError("Learning rate must be positive, finite and at most 0.01.")
    if activation_checkpoint not in (None, "on", "off"):
        raise ValueError("Activation checkpointing must be on or off.")
    config["model_config"] = dict(config["model_config"])
    if activation_checkpoint is not None:
        config["model_config"]["use_checkpoint"] = activation_checkpoint == "on"
    stopping = config["early_stopping"]
    if (set(stopping) != {"patience", "min_delta"} or type(stopping["patience"]) is not int
            or stopping["patience"] < 1 or not math.isfinite(stopping["min_delta"])
            or not 0 <= stopping["min_delta"] < 1):
        raise ValueError("Invalid early-stopping controls.")
    # Validate scheduler arguments before reading patient images or allocating a model.
    parameter = torch.nn.Parameter(torch.zeros(()))
    optimizer = torch.optim.Adam([parameter], lr=config["learning_rate"])
    callbacks = TrainingCallbacks(optimizer, config["scheduler"], stopping)
    if callbacks.scheduler is None:
        raise ValueError("This comparison requires an IoU plateau scheduler.")
    if stopping["patience"] <= callbacks.scheduler.patience + 1:
        raise ValueError("Early stopping must allow epochs after the first LR reduction.")
    if config["learning_rate"] < min(callbacks.scheduler.min_lrs):
        raise ValueError("Initial learning rate is below the scheduler minimum.")
    return config


def _new_model(root, config, pretrained=None, *, resume=False):
    model = build_model(config)
    if not resume:
        path = Path(pretrained) if pretrained is not None else root / "pretrained_ckpt" / config["pretrained_filename"]
        if file_hashes([path])[path.name] != config["pretrained_sha256"]:
            raise ValueError("Expected the recorded official Swin-T pretrained checkpoint.")
        initialization = model.load_pretrained(path)
        print("Pretrained initialization:", initialization, flush=True)
    return model


def run_training(project_root, config_path, run_dir, device, epochs=100, resume=False,
                 pretrained=None, batch_size=None, activation_checkpoint=None):
    """Complete patient-disjoint epochs with exact checkpoint/RNG/callback resume."""
    if type(epochs) is not int or epochs < 1:
        raise ValueError("Epochs must be a positive total count.")
    root, run_dir = Path(project_root).resolve(), Path(run_dir).resolve()
    if not resume and run_dir.exists():
        raise FileExistsError(f"New runs need a new directory: {run_dir}. Use --resume to continue this protocol.")
    config = load_training_config(config_path, batch_size=batch_size, activation_checkpoint=activation_checkpoint)
    state = load_checkpoint(run_dir / "last.pt") if resume else None
    config_paths = [root / "configs" / name for name in DATA_CONFIGS]
    source_paths = [Path(__file__).parent / name for name in TRAINING_SOURCES]
    dataset_hashes, source_hashes = file_hashes(config_paths), file_hashes(source_paths)
    seed_everything(config["seed"])
    training = NativeDwiSliceDataset(root, split="train", cache_size=1, spatial=config["spatial_preprocessing"])
    validation = NativeDwiSliceDataset(root, split="validation", cache_size=1, spatial=config["spatial_preprocessing"])
    if set(training.subjects) & set(validation.subjects):
        raise ValueError("Train/validation patient overlap.")
    settings = {
        **config, "spatial_preprocessing": spatial_preprocessing_settings(config["spatial_preprocessing"]),
        "preprocessing": training.config, "augmentation": None,
        "training_subjects": len(training.subjects), "training_slices": len(training),
        "validation_subjects": len(validation.subjects), "validation_slices": len(validation),
        "loss": {"name": "BCE_plus_soft_Dice", "empty_target_dice": config["empty_target_dice"],
                 "padding_excluded": True, "aggregation": "mean_per_image"},
        "model_padding": "internal_bottom_right_to_32_then_crop_logits",
        "output_head_memory_layout": "contiguous_nchw",
    }
    if state is not None:
        record = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
        for saved in (state, record):
            if (saved["settings"] != settings or saved["source_config_hashes"] != dataset_hashes
                    or saved["source_code_hashes"] != source_hashes):
                raise ValueError("Resume settings, dataset records or training code changed. Start a new run.")
        if state["status"] not in ("complete", "validation_pending"):
            raise ValueError("Unknown checkpoint status.")
    model = _new_model(root, config, pretrained, resume=resume).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    callbacks = TrainingCallbacks(optimizer, config["scheduler"], config["early_stopping"])
    history, best_iou, best_epoch, start_epoch, pending = [], -1.0, None, 1, False
    if state is not None:
        model.load_state_dict(state["model_state"], strict=True)
        optimizer.load_state_dict(state["optimizer_state"])
        restore_rng_state(state["rng_state"])
        history, best_iou, best_epoch = state["history"], state["best_mean_iou"], state["best_epoch"]
        pending = state["status"] == "validation_pending"
        if not history or [row["epoch"] for row in history] != list(range(1, state["epoch"] + 1)):
            raise ValueError("Checkpoint epoch/history mismatch.")
        callbacks.load_state_dict(state["callback_state"], state["epoch"] - int(pending))
        if callbacks.stopped:
            print("This run has already stopped early.", flush=True)
            return history
        start_epoch = state["epoch"] + int(not pending)
        if epochs < start_epoch:
            raise ValueError(f"No work remaining; request at least {start_epoch} total epochs.")
        del state
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
        for directory, paths in (("code_snapshot", source_paths), ("config_snapshot", config_paths + [Path(config_path)])):
            destination = run_dir / directory
            destination.mkdir()
            for path in paths:
                shutil.copyfile(path, destination / path.name)
        write_json(run_dir / "config_snapshot" / "effective_training_config.json", config)
        write_json(run_dir / "run_config.json", {
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "settings": settings,
            "source_config_hashes": dataset_hashes, "source_code_hashes": source_hashes,
            "environment": environment_snapshot(device),
            "parameters": {"total": sum(p.numel() for p in model.parameters()),
                           "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)},
        })
    write_json(run_dir / "last_invocation.json", {
        "at_utc": datetime.now(timezone.utc).isoformat(), "resume": resume,
        "target_total_epochs": epochs, "environment": environment_snapshot(device),
    })
    print(f"Swin-U-Net | {device} | FP32 | batch {config['batch_size']} | letterbox 512 x 512", flush=True)
    print("Shuffled patients and slices; no cross-patient batches; baseline normalization (no brainnorm).", flush=True)
    print("Activation checkpointing:", config["model_config"]["use_checkpoint"], flush=True)
    print("IoU plateau scheduler:", config["scheduler"], "| early stopping:", config["early_stopping"], flush=True)
    print("Run directory:", run_dir, "| first epoch:", start_epoch, "| maximum total epochs:", epochs, flush=True)
    for epoch in range(start_epoch, epochs + 1):
        if not pending:
            row = {"epoch": epoch, "learning_rate": optimizer.param_groups[0]["lr"],
                   "training": train_one_epoch(model, optimizer, training, None, device, epoch,
                                               empty_target_dice=config["empty_target_dice"], seed=config["seed"],
                                               batch_size=config["batch_size"]), "validation": None}
            history.append(row)
        else:
            row, pending = history[-1], False
        progress = {
            "epoch": epoch, "status": "validation_pending", "history": history, "settings": settings,
            "best_mean_iou": best_iou, "best_epoch": best_epoch, "callback_state": callbacks.state_dict(),
            "source_config_hashes": dataset_hashes, "source_code_hashes": source_hashes,
        }
        save_checkpoint(run_dir / "last.pt", model, optimizer, progress)
        write_json(run_dir / "history.json", history)
        result = validate_patients(model, validation, device, empty_target_dice=config["empty_target_dice"],
                                   batch_size=config["batch_size"])
        row["validation"] = result
        improved = result["mean_patient_iou"] > best_iou
        if improved:
            best_iou, best_epoch = result["mean_patient_iou"], epoch
        stopped = callbacks.on_validation_end(epoch, result["mean_patient_iou"])
        row["next_learning_rate"] = optimizer.param_groups[0]["lr"]
        progress.update(status="complete", best_mean_iou=best_iou, best_epoch=best_epoch,
                        callback_state=callbacks.state_dict())
        write_json(run_dir / f"validation_epoch{epoch:03d}.json", result)
        if improved:
            save_checkpoint(run_dir / "best.pt", model, optimizer, progress)
        save_checkpoint(run_dir / "last.pt", model, optimizer, progress)
        write_json(run_dir / "history.json", history)
        print(f"Epoch {epoch}: IoU={result['mean_patient_iou']:.6f}, Dice={result['mean_patient_dice']:.6f}; "
              f"best epoch={best_epoch}", flush=True)
        if stopped:
            print("Early stopping.", flush=True)
            break
    return history


def check_batch(project_root, config_path, device, *, pretrained=None, batch_size=None, activation_checkpoint=None):
    """One real training-batch optimizer update; never create or overwrite a run."""
    root = Path(project_root).resolve()
    config = load_training_config(config_path, batch_size=batch_size, activation_checkpoint=activation_checkpoint)
    seed_everything(config["seed"])
    dataset = NativeDwiSliceDataset(root, split="train", cache_size=1, spatial=config["spatial_preprocessing"])
    sampler = PatientSliceSampler(dataset, seed=config["seed"], patient_window=1)
    loader = make_training_loader(dataset, sampler, batch_size=config["batch_size"])
    # Prefer a full batch; patient tails must not make this memory check too small.
    indices = next((ids for ids in loader.batch_sampler if len(ids) == config["batch_size"]), None)
    if indices is None:
        raise ValueError("No patient has enough selected slices for a full check batch.")
    batch = torch.utils.data.default_collate([dataset[index] for index in indices])
    model = _new_model(root, config, pretrained).to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    image, target = batch["image"].to(device), batch["target"].to(device)
    synchronize_device(device)
    started = time.perf_counter()
    if device.type in ("xpu", "cuda"):
        getattr(torch, device.type).reset_peak_memory_stats(device)
    optimizer.zero_grad(set_to_none=True)
    logits = model(image)
    loss, bce, dice = bce_dice_loss(logits, target, make_valid_mask(image, batch["padding"]), empty_target_dice="skip")
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite check-batch loss.")
    loss.backward()
    missing = [name for name, p in model.named_parameters() if p.requires_grad and
               (p.grad is None or not torch.isfinite(p.grad).all())]
    if missing:
        raise RuntimeError(f"Missing or non-finite gradients: {missing[:5]}")
    head_before = model.output.weight.detach().clone()
    optimizer.step()
    synchronize_device(device)
    if torch.equal(head_before, model.output.weight) or not all(torch.isfinite(p).all() for p in model.parameters()):
        raise RuntimeError("The check update did not change the output head or produced non-finite weights.")
    positives = target.flatten(1).any(dim=1)
    return {
        "status": "PASS", "device": str(device), "precision": "float32", "input_shape": list(image.shape),
        "patient": batch["subject"][0], "slice_ids": batch["slice_id"].tolist(),
        "positive_slices": int(positives.sum()), "empty_slices": int((~positives).sum()),
        "loss": float(loss.detach()), "bce": float(bce.detach()), "dice_loss": float(dice.detach()),
        "finite_gradients_and_updated_head": True,
        "activation_checkpoint": config["model_config"]["use_checkpoint"],
        "elapsed_seconds": time.perf_counter() - started,
        "peak_allocated_mib": (getattr(torch, device.type).max_memory_allocated(device) / 1024 ** 2
                               if device.type in ("xpu", "cuda") else None),
        "experiment_files_written": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--config", type=Path, help="Default: configs/swin_dwi_shuffled.json")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--device", choices=("xpu", "cuda", "cpu", "auto"), default="auto")
    parser.add_argument("--batch-size", type=int, help="Default 16; resume must match the recorded batch size.")
    parser.add_argument("--epochs", type=int, default=100, help="Maximum TOTAL epochs, including completed epochs.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pretrained", type=Path, help="Official Swin-T .pth; not required for resume.")
    parser.add_argument("--activation-checkpoint", choices=("on", "off"), help="Default on: recompute activations to save memory.")
    parser.add_argument("--check-batch", action="store_true", help="One real optimizer update; no experiment/checkpoint is saved.")
    parser.add_argument("--report", type=Path, help="Optional JSON report for --check-batch.")
    args = parser.parse_args()
    if args.check_batch and (args.resume or args.run_dir is not None):
        parser.error("--check-batch does not use --resume or --run-dir")
    if args.report is not None and not args.check_batch:
        parser.error("--report requires --check-batch")
    if not args.check_batch and args.run_dir is None:
        parser.error("training requires --run-dir")
    config = args.config or args.project_root / "configs" / "swin_dwi_shuffled.json"
    device = select_device(args.device)
    if args.check_batch:
        result = check_batch(args.project_root, config, device, pretrained=args.pretrained,
                             batch_size=args.batch_size, activation_checkpoint=args.activation_checkpoint)
        if args.report is not None:
            write_json(args.report, result)
        print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    else:
        run_training(args.project_root, config, args.run_dir, device, args.epochs, args.resume,
                     args.pretrained, args.batch_size, args.activation_checkpoint)


if __name__ == "__main__":
    main()
