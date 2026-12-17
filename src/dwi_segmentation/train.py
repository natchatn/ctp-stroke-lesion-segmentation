"""Fine-tune medically pretrained MedSAM2 on the frozen DWI train/validation split."""

import argparse
import json
import math
from pathlib import Path
import shutil
import sys
from datetime import datetime, timezone

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dwi_segmentation.dataset import NativeDwiSliceDataset
from dwi_segmentation.engine import TRAINING_BATCHING, TRAINING_DATA_ORDER, train_one_epoch, validate_patients
from dwi_segmentation.medsam2 import (
    CHECKPOINT_SHA256, MODEL_CONFIG, UPSTREAM_COMMIT, MedSAM2SliceModel, default_repo,
)
from dwi_segmentation.normalization import normalization_settings
from dwi_segmentation.spatial import spatial_preprocessing_settings
from dwi_segmentation.utils import (
    TrainingCallbacks, environment_snapshot, file_hashes, load_checkpoint,
    restore_rng_state, save_checkpoint, seed_everything, select_device, write_json,
)


DATA_CONFIGS = (
    "dwi_patient_split_seed42.json", "dwi_preprocessing_native_baseline.json",
    "dwi_native_training_slices_seed42.json", "dwi_geometry_review.json",
)
TRAINING_SOURCES = ("train.py", "medsam2.py", "engine.py", "dataset.py", "normalization.py",
                    "spatial.py", "loss.py", "metrics.py", "utils.py")


def load_training_config(path):
    """Validate training controls and the implemented model protocol."""
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    fixed = {
        "architecture": "MedSAM2SliceModel", "upstream_commit": UPSTREAM_COMMIT,
        "model_config": MODEL_CONFIG, "pretrained_filename": "MedSAM2_2411.pt",
        "pretrained_sha256": CHECKPOINT_SHA256, "seed": 42,
        "mode": "automatic_2d_empty_prompt_no_video_memory",
        "trainable_components": ["image_encoder", "mask_decoder_except_quality_and_object_score_heads"],
        "input_transform": "baseline_positive_dwi_p1_p99_then_letterbox512_rgb_imagenet_mean_std",
        "output_transform": "model_grid_logits_then_inverse_letterbox_before_source_metrics",
        "label_transform": "nearest_exact_letterbox_for_loss_untouched_source_for_metrics",
        "prediction_probability_threshold": 0.5, "spatial_preprocessing": "letterbox_512_v1",
        "spatial_input_layout": "contiguous_nchw_before_convolution",
        "optimizer": "Adam", "validation_metric_aggregation": "mean_patient_foreground_overlap",
        "test_usage": "held_out", "data_order": TRAINING_DATA_ORDER, "batching": TRAINING_BATCHING,
    }
    controls = {"batch_size", "learning_rate", "empty_target_dice", "scheduler", "early_stopping"}
    if set(config) != set(fixed) | controls or any(config.get(k) != v for k, v in fixed.items()):
        raise ValueError("Config does not match the implemented MedSAM2 DWI protocol.")
    if not math.isfinite(config["learning_rate"]) or not 0 < config["learning_rate"] <= 0.01:
        raise ValueError("Learning rate must be positive, finite and at most 0.01.")
    if config["empty_target_dice"] not in ("include", "skip"):
        raise ValueError("Empty-target Dice must be include or skip.")
    if type(config["batch_size"]) is not int or config["batch_size"] < 1:
        raise ValueError("Batch size must be a positive integer.")
    return config


def run_training(project_root, config_path, run_dir, device, epochs=1, resume=False,
                 pretrained=None, medsam2_repo=None, normalization=None, batch_size=None):
    """Train complete epochs; validate all source slices; keep test data held out."""
    if type(epochs) is not int or epochs < 1:
        raise ValueError("Epochs must be a positive total count, including completed epochs on resume.")
    root, run_dir = Path(project_root).resolve(), Path(run_dir).resolve()
    config = load_training_config(config_path)
    if batch_size is not None:
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Batch size must be a positive integer.")
        config["batch_size"] = batch_size
    state = load_checkpoint(run_dir / "last.pt") if resume else None
    saved = state["settings"] if state is not None else {}
    normalization_config = normalization_settings(
        saved.get("dwi_normalization") if normalization is None else normalization)
    if resume and normalization_config != saved.get("dwi_normalization"):
        raise ValueError("Resume normalization differs. Start a new experiment from pretrained weights.")
    config_paths = [root / "configs" / name for name in DATA_CONFIGS]
    dataset_hashes = file_hashes(config_paths)
    source_paths = [Path(__file__).parent / name for name in TRAINING_SOURCES]
    source_hashes = file_hashes(source_paths)
    seed_everything(config["seed"])
    dataset_options = {
        "normalization": normalization_config,
        "normalization_cohort": saved.get("normalization_cohort_sha256"),
        "spatial": config["spatial_preprocessing"],
    }
    training = NativeDwiSliceDataset(root, split="train", cache_size=1, **dataset_options)
    validation = NativeDwiSliceDataset(root, split="validation", **dataset_options)
    if set(training.subjects) & set(validation.subjects):
        raise ValueError("Train/validation patient overlap.")
    settings = {
        **config, "preprocessing": training.config,
        "training_subjects": len(training.subjects), "training_slices": len(training),
        "validation_subjects": len(validation.subjects), "validation_slices": len(validation),
        "loss": {"name": "BCE_plus_soft_Dice", "empty_target_dice": config["empty_target_dice"],
                 "padding_excluded": True, "aggregation": "mean_per_image"},
        "spatial_preprocessing": spatial_preprocessing_settings(config["spatial_preprocessing"]),
        "augmentation": None,
    }
    if normalization_config is not None:
        if training.brain_normalization.cohort_sha256 != validation.brain_normalization.cohort_sha256:
            raise ValueError("Train/validation brain mask cohorts differ.")
        settings.update(
            dwi_normalization=normalization_config,
            normalization_cohort_sha256=training.brain_normalization.cohort_sha256,
            input_transform="brain_mask_positive_dwi_p1_p99_then_letterbox512_rgb_imagenet_mean_std",
        )
    if state is not None and (state["settings"] != settings or state["source_config_hashes"] != dataset_hashes
                              or state["source_code_hashes"] != source_hashes):
        raise ValueError("Resume settings, dataset records or training code changed. Start a new run.")
    if state is not None and state["status"] not in ("complete", "validation_pending"):
        raise ValueError("Unknown checkpoint status.")
    if state is None and run_dir.exists():
        raise FileExistsError(f"New runs need a new directory: {run_dir}")
    pretrained = (Path(pretrained) if pretrained is not None
                  else root / "pretrained_ckpt" / config["pretrained_filename"])
    model = MedSAM2SliceModel(pretrained=None if resume else pretrained, repo=medsam2_repo,
                              spatial_preprocessing=config["spatial_preprocessing"]).to(device)
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=config["learning_rate"])
    callbacks = TrainingCallbacks(optimizer, config["scheduler"], config["early_stopping"])
    history, best_iou, best_epoch, start_epoch, pending = [], -1.0, None, 1, False
    if state is not None:
        model.load_state_dict(state["model_state"], strict=True)
        optimizer.load_state_dict(state["optimizer_state"])
        restore_rng_state(state["rng_state"])
        history, best_iou, best_epoch = state["history"], state["best_mean_iou"], state["best_epoch"]
        pending = state["status"] == "validation_pending"
        if not history or history[-1]["epoch"] != state["epoch"]:
            raise ValueError("Checkpoint epoch/history mismatch.")
        callbacks.load_state_dict(state["callback_state"], state["epoch"] - int(pending))
        if callbacks.stopped:
            print("This run has already stopped early.")
            return history
        start_epoch = state["epoch"] + int(not pending)
        if epochs < start_epoch:
            raise ValueError(f"No work remaining; request at least {start_epoch} total epochs.")
        del state
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
        snapshots = (("code_snapshot", source_paths), ("config_snapshot", config_paths + [Path(config_path)]))
        for directory, paths in snapshots:
            destination = run_dir / directory
            destination.mkdir()
            for path in paths:
                shutil.copyfile(path, destination / path.name)
        write_json(run_dir / "config_snapshot" / "effective_training_config.json", config)
        if training.brain_normalization is not None:
            shutil.copyfile(training.brain_normalization.manifest_path,
                            run_dir / "config_snapshot" / "brain_normalization_manifest.json")
        repo = Path(medsam2_repo) if medsam2_repo else default_repo()
        shutil.copyfile(repo / "sam2" / MODEL_CONFIG, run_dir / "config_snapshot" / "upstream_model.yaml")
        write_json(run_dir / "run_config.json", {
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "settings": settings,
            "source_config_hashes": dataset_hashes, "source_code_hashes": source_hashes,
            "environment": environment_snapshot(device), "parameters": model.parameter_counts(),
        })
    write_json(run_dir / "last_invocation.json", {
        "at_utc": datetime.now(timezone.utc).isoformat(), "resume": resume,
        "target_total_epochs": epochs, "environment": environment_snapshot(device),
    })
    print(f"MedSAM2 automatic 2D fine-tuning | {device} | parameters {model.parameter_counts()}", flush=True)
    print("Training data order:", config["data_order"], flush=True)
    print("Batch size:", config["batch_size"], "| batching:", config["batching"], flush=True)
    print("DWI normalization:", "baseline_positive_p1_p99" if normalization_config is None
          else normalization_config["name"], flush=True)
    print(f"Train: {len(training.subjects)} patients / {len(training)} images; "
          f"validation: {len(validation.subjects)} / {len(validation)}", flush=True)
    for epoch in range(start_epoch, epochs + 1):
        if not pending:
            row = {"epoch": epoch, "learning_rate": optimizer.param_groups[0]["lr"],
                   "training": train_one_epoch(model, optimizer, training, None, device, epoch,
                                               empty_target_dice=config["empty_target_dice"], seed=config["seed"],
                                               batch_size=config["batch_size"]),
                   "validation": None}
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
        print(f"Epoch {epoch}: patient IoU={result['mean_patient_iou']:.6f}, "
              f"Dice={result['mean_patient_dice']:.6f}; best epoch={best_epoch}", flush=True)
        if stopped:
            print("Early stopping.", flush=True)
            break
    print("Training finished; test voxel arrays were not read.", flush=True)
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--config", type=Path, help="Default: <project-root>/configs/medsam2_dwi.json")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1, help="Maximum total epochs, including completed epochs.")
    parser.add_argument("--batch-size", type=int,
                        help="Override config batch size (default 2). Use 16 in a new training run; resume must match.")
    parser.add_argument("--device", choices=("xpu", "cuda", "cpu", "auto"), default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pretrained", type=Path, help="Official MedSAM2_2411.pt; not needed for resume.")
    parser.add_argument("--medsam2-repo", type=Path, help="Path to the pinned official MedSAM2 checkout.")
    parser.add_argument("--normalization", choices=("none", "brain_mask_v1"),
                        help="New runs default to baseline; resume inherits the saved rule. Changing it needs a new run.")
    args = parser.parse_args()
    run_training(args.project_root, args.config or args.project_root / "configs" / "medsam2_dwi.json",
                 args.run_dir, select_device(args.device), args.epochs, args.resume,
                  args.pretrained, args.medsam2_repo, args.normalization, args.batch_size)


if __name__ == "__main__":
    main()
