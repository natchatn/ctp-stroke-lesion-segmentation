"""Train the existing 2D U-Net with the shuffled MedSAM2 data and loss protocol."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dwi_segmentation.dataset import NativeDwiSliceDataset, PatientSliceSampler
from dwi_segmentation.engine import validate_patients
from dwi_segmentation.loss import bce_dice_loss, make_valid_mask
from dwi_segmentation.model import build_model
from dwi_segmentation.spatial import spatial_preprocessing_settings
from dwi_segmentation.train import DATA_CONFIGS
from dwi_segmentation.train_shuffled import DATA_ORDER, SAMPLER_NAME, make_training_loader, train_one_epoch
from dwi_segmentation.utils import (
    TrainingCallbacks, environment_snapshot, file_hashes, load_checkpoint, restore_rng_state,
    save_checkpoint, seed_everything, select_device, synchronize_device, write_json,
)


TRAINING_SOURCES = (
    "train_unet_batched.py", "train_shuffled.py", "model.py", "engine.py", "dataset.py",
    "normalization.py", "spatial.py", "loss.py", "metrics.py", "utils.py",
)


def load_training_config(path, *, batch_size=None):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    fixed = {
        "architecture": "UNet2D", "base_channels": 16, "initialization": "random",
        "seed": 42, "precision": "float32", "spatial_preprocessing": "letterbox_512_v1",
        "data_order": DATA_ORDER, "sampler": SAMPLER_NAME, "patient_window": 1,
        "batching": "within_patient_keep_last", "optimizer": "Adam", "empty_target_dice": "skip",
        "validation_metric_aggregation": "mean_patient_foreground_overlap",
        "callback_monitor": "mean_patient_iou", "test_usage": "held_out",
    }
    controls = {"batch_size", "learning_rate", "scheduler", "early_stopping"}
    if (not isinstance(config, dict) or set(config) != set(fixed) | controls
            or any(config[key] != value for key, value in fixed.items())):
        raise ValueError("Config does not match the U-Net letterbox/shuffled protocol.")
    if batch_size is not None:
        config["batch_size"] = batch_size
    if type(config["batch_size"]) is not int or config["batch_size"] < 1:
        raise ValueError("Batch size must be a positive integer.")
    rate = config["learning_rate"]
    if type(rate) not in (int, float) or not 0 < rate <= 0.01:
        raise ValueError("Learning rate must be positive, finite and at most 0.01.")
    scheduler, stopping = config["scheduler"], config["early_stopping"]
    if not isinstance(scheduler, dict):
        raise ValueError("Expected an IoU plateau scheduler configuration.")
    patience, factor, min_lr = scheduler.get("patience"), scheduler.get("factor"), scheduler.get("min_lr")
    if (type(patience) is not int or patience < 0 or type(factor) not in (int, float)
            or not 0 < factor < 1 or type(min_lr) not in (int, float) or not 0 <= min_lr <= rate):
        raise ValueError("Invalid IoU plateau scheduler controls.")
    if (not isinstance(stopping, dict) or set(stopping) != {"patience", "min_delta"}
            or type(stopping["patience"]) is not int or stopping["patience"] <= patience + 1
            or type(stopping["min_delta"]) not in (int, float) or not 0 <= stopping["min_delta"] < 1):
        raise ValueError("Early stopping must allow epochs after the first LR reduction.")
    return config


def run_training(project_root, config_path, run_dir, device, epochs=50, resume=False, *, batch_size=None):
    """Train/validate complete epochs and resume using the recorded optimizer and callbacks."""
    if type(epochs) is not int or epochs < 1:
        raise ValueError("Epochs must be a positive total count.")
    root, run_dir = Path(project_root).resolve(), Path(run_dir).resolve()
    if not resume and run_dir.exists():
        raise FileExistsError(f"New runs need a new directory: {run_dir}. Use --resume to continue.")
    config = load_training_config(config_path, batch_size=batch_size)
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
    }
    if state is not None:
        record = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
        for saved in (state, record):
            if (saved["settings"] != settings or saved["source_config_hashes"] != dataset_hashes
                    or saved["source_code_hashes"] != source_hashes):
                raise ValueError("Resume settings, dataset records or training code changed. Start a new run.")
        if state["status"] not in ("complete", "validation_pending"):
            raise ValueError("Unknown checkpoint status.")

    model = build_model(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    callbacks = TrainingCallbacks(optimizer, config["scheduler"], config["early_stopping"])
    history, best_iou, best_epoch, start_epoch, pending = [], -1.0, None, 1, False
    if state is not None:
        model.load_state_dict(state["model_state"], strict=True)
        optimizer.load_state_dict(state["optimizer_state"])
        restore_rng_state(state["rng_state"])
        history, best_iou, best_epoch = state["history"], state["best_mean_iou"], state["best_epoch"]
        pending = state["status"] == "validation_pending"
        if [row["epoch"] for row in history] != list(range(1, state["epoch"] + 1)):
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
        write_json(run_dir / "config_snapshot/effective_training_config.json", config)
        parameters = sum(parameter.numel() for parameter in model.parameters())
        write_json(run_dir / "run_config.json", {
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "settings": settings,
            "source_config_hashes": dataset_hashes, "source_code_hashes": source_hashes,
            "environment": environment_snapshot(device), "parameters": {"total": parameters, "trainable": parameters},
        })
    write_json(run_dir / "last_invocation.json", {
        "at_utc": datetime.now(timezone.utc).isoformat(), "resume": resume,
        "target_total_epochs": epochs, "environment": environment_snapshot(device),
    })
    print(f"U-Net 2D | {device} | FP32 | batch {config['batch_size']} | letterbox 512 x 512", flush=True)
    print("Shuffled patients and slices | within-patient batches | unweighted BCE + soft Dice", flush=True)
    print(f"Run: {run_dir} | first epoch: {start_epoch} | maximum total epochs: {epochs}", flush=True)

    for epoch in range(start_epoch, epochs + 1):
        if not pending:
            row = {"epoch": epoch, "learning_rate": optimizer.param_groups[0]["lr"], "validation": None,
                   "training": train_one_epoch(model, optimizer, training, None, device, epoch,
                                               empty_target_dice=config["empty_target_dice"], seed=config["seed"],
                                               batch_size=config["batch_size"])}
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
        iou = result["mean_patient_iou"]
        improved = iou > best_iou
        if improved:
            best_iou, best_epoch = iou, epoch
        stopped = callbacks.on_validation_end(epoch, iou)
        row["next_learning_rate"] = optimizer.param_groups[0]["lr"]
        progress.update(status="complete", best_mean_iou=best_iou, best_epoch=best_epoch,
                        callback_state=callbacks.state_dict())
        write_json(run_dir / f"validation_epoch{epoch:03d}.json", result)
        if improved:
            save_checkpoint(run_dir / "best.pt", model, optimizer, progress)
        save_checkpoint(run_dir / "last.pt", model, optimizer, progress)
        write_json(run_dir / "history.json", history)
        print(f"Epoch {epoch}: patient IoU={iou:.6f}, Dice={result['mean_patient_dice']:.6f}; "
              f"best epoch={best_epoch}", flush=True)
        if stopped:
            print("Early stopping.", flush=True)
            break
    return history


def check_batch(project_root, config_path, device, *, batch_size=None):
    """Run one full-sized optimizer update on real training data without saving a run."""
    config = load_training_config(config_path, batch_size=batch_size)
    seed_everything(config["seed"])
    dataset = NativeDwiSliceDataset(project_root, split="train", cache_size=1, spatial=config["spatial_preprocessing"])
    sampler = PatientSliceSampler(dataset, seed=config["seed"], patient_window=1)
    loader = make_training_loader(dataset, sampler, batch_size=config["batch_size"])
    indices = next((ids for ids in loader.batch_sampler if len(ids) == config["batch_size"]), None)
    if indices is None:
        raise ValueError("No patient has enough selected slices for a full check batch.")
    batch = torch.utils.data.default_collate([dataset[index] for index in indices])
    model = build_model(config).to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    image, target = batch["image"].to(device), batch["target"].to(device)
    accelerator = getattr(torch, device.type) if device.type in ("cuda", "xpu") else None
    if accelerator is not None:
        accelerator.reset_peak_memory_stats(device)
    logits = model(image)
    loss, bce, dice = bce_dice_loss(logits, target, make_valid_mask(image, batch["padding"]),
                                   empty_target_dice=config["empty_target_dice"])
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite check-batch loss.")
    loss.backward()
    for name, parameter in model.named_parameters():
        if parameter.grad is None or not torch.isfinite(parameter.grad).all():
            raise RuntimeError(f"Missing or non-finite gradient: {name}")
    head_before = model.head.weight.detach().clone()
    optimizer.step()
    synchronize_device(device)
    if torch.equal(head_before, model.head.weight) or not all(torch.isfinite(p).all() for p in model.parameters()):
        raise RuntimeError("The check update did not change the output head or produced non-finite weights.")
    positives = int(target.flatten(1).any(dim=1).sum())
    return {
        "status": "PASS", "device": str(device), "input_shape": list(image.shape),
        "patient": batch["subject"][0], "slice_ids": batch["slice_id"].tolist(),
        "positive_slices": positives, "empty_slices": len(indices) - positives,
        "loss": float(loss.detach()), "bce": float(bce.detach()), "dice_loss": float(dice.detach()),
        "finite_gradients_and_updated_head": True,
        "peak_allocated_mib": None if accelerator is None else accelerator.max_memory_allocated(device) / 1024**2,
        "experiment_files_written": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--config", type=Path, help="Default: configs/unet_dwi_shuffled.json")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--device", choices=("xpu", "cuda", "cpu", "auto"), default="auto")
    parser.add_argument("--batch-size", type=int, help="Default 16. Resume must match the recorded batch size.")
    parser.add_argument("--epochs", type=int, default=50, help="Maximum total epochs, including completed epochs.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-batch", action="store_true", help="Test one full batch without saving an experiment.")
    args = parser.parse_args()
    if args.check_batch and (args.resume or args.run_dir is not None):
        parser.error("--check-batch does not use --resume or --run-dir")
    if not args.check_batch and args.run_dir is None:
        parser.error("training requires --run-dir")
    config_path = args.config or args.project_root / "configs/unet_dwi_shuffled.json"
    device = select_device(args.device)
    if args.check_batch:
        result = check_batch(args.project_root, config_path, device, batch_size=args.batch_size)
        print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    else:
        run_training(args.project_root, config_path, args.run_dir, device, args.epochs, args.resume,
                     batch_size=args.batch_size)


if __name__ == "__main__":
    main()
