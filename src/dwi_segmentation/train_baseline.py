"""Source-resolution U-Net/Swin-Unet training, validation and bounded diagnostics."""

import argparse
import json
import math
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

# Support direct execution with the project's Python interpreter.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dwi_segmentation.dataset import (
    NativeDwiSliceDataset, PatientSliceSampler, contrast_preprocessing_settings,
    intensity_augmentation_settings,
)
from dwi_segmentation.diagnostics import (
    inspect_checkpoint, run_native_overfit_check, run_one_update_check,
    run_timing_benchmark,
)
from dwi_segmentation.model import SWIN_CONFIG, build_model
from dwi_segmentation.normalization import normalization_settings
from dwi_segmentation.engine import train_one_epoch, validate_patients
from dwi_segmentation.utils import (
    environment_snapshot as _environment_snapshot, file_hashes as _file_hashes,
    load_checkpoint, restore_rng_state, save_checkpoint,
    seed_everything, select_device, write_json,
    TrainingCallbacks,
)

def _run_folder(seed, model, learning_rate, empty_target_dice, patient_window, augmentation,
                scheduler, early_stopping_patience, contrast=None, normalization=None):
    folder = f"dwi_{'swin_unet' if model == 'swin' else 'unet'}_native_seed{seed}"
    if learning_rate != 1e-3:
        folder += "_lr" + format(learning_rate, ".6g").replace(".", "p")
    if empty_target_dice == "skip":
        folder += "_emptydice_skip"
    if patient_window != 1:
        folder += f"_window{patient_window}"
    if augmentation not in (None, "none"):
        folder += f"_{augmentation}"
    if contrast not in (None, "none"):
        folder += f"_contrast_{contrast}"
    if normalization not in (None, "none"):
        folder += f"_{normalization}"
    if scheduler == "plateau":
        folder += "_plateau"
    if early_stopping_patience:
        folder += f"_es{early_stopping_patience}"
    return folder


def run_baseline(project_root, device, epochs=1, run_dir=None, resume=False, seed=42,
                 learning_rate=None, empty_target_dice=None, patient_window=None, augmentation=None,
                 model_choice=None, pretrained=None, scheduler=None, scheduler_patience=None,
                 early_stopping_patience=None, min_delta=None, activation_checkpoint=None,
                 contrast=None, normalization=None):
    """Train to a maximum total epoch count; only train/validation data are used."""
    if type(epochs) is not int or epochs < 1:
        raise ValueError("Target total epochs must be a positive integer.")
    project_root = Path(project_root).resolve()
    recorded = None
    if resume:
        guessed = _run_folder(seed, model_choice or "unet", learning_rate or 1e-3,
                              empty_target_dice or "include", patient_window or 1,
                              augmentation, scheduler, early_stopping_patience, contrast, normalization)
        recorded_dir = Path(run_dir).resolve() if run_dir is not None else project_root/"experiments"/guessed
        recorded = json.loads((recorded_dir/"run_config.json").read_text(encoding="utf-8"))
        run_dir = recorded_dir
    saved = {} if recorded is None else recorded["settings"]
    learning_rate = saved.get("learning_rate", 1e-3) if learning_rate is None else learning_rate
    empty_target_dice = saved.get("loss", {}).get("empty_target_dice", "include") if empty_target_dice is None else empty_target_dice
    patient_window = saved.get("patient_window", 1) if patient_window is None else patient_window
    if augmentation is None:
        augmentation = (saved.get("augmentation") or {}).get("name", "none")
    if contrast is None:
        contrast = saved.get("contrast_preprocessing")
    contrast_config = contrast_preprocessing_settings(contrast)
    if resume and contrast_config != saved.get("contrast_preprocessing"):
        raise ValueError("Resume settings differ: contrast must match the recorded run. Start a new experiment.")
    normalization_config = normalization_settings(saved.get("dwi_normalization") if normalization is None else normalization)
    if resume and normalization_config != saved.get("dwi_normalization"):
        raise ValueError("Resume settings differ: normalization must match the recorded run. Start a new experiment.")
    if model_choice is None:
        model_choice = "swin" if saved.get("architecture") == "SwinUnet2D" else "unet"
    if activation_checkpoint not in (None, "on", "off"):
        raise ValueError("Activation checkpointing must be on or off.")
    if activation_checkpoint is not None and model_choice != "swin":
        raise ValueError("--activation-checkpoint currently applies to Swin-Unet only.")
    if (resume and model_choice == "swin" and "output_head_memory_layout" not in saved
            and recorded.get("environment", {}).get("selected_device", "").startswith("xpu")):
        raise ValueError("This Swin XPU run predates the output-layout backward fix. "
                         "Keep it for reference and start a new run from pretrained weights.")
    saved_scheduler = saved.get("scheduler")
    saved_stopping = saved.get("early_stopping")
    scheduler = ("plateau" if saved_scheduler else "none") if scheduler is None else scheduler
    scheduler_patience = (saved_scheduler or {}).get("patience", 3) if scheduler_patience is None else scheduler_patience
    early_stopping_patience = (saved_stopping or {}).get("patience", 0) if early_stopping_patience is None else early_stopping_patience
    min_delta = ((saved_scheduler or {}).get("threshold", (saved_stopping or {}).get("min_delta", 1e-4))
                 if min_delta is None else min_delta)
    if not math.isfinite(learning_rate) or not 0 < learning_rate <= 0.01:
        raise ValueError("Learning rate must be finite, positive and at most 0.01.")
    if empty_target_dice not in ("include", "skip") or model_choice not in ("unet", "swin"):
        raise ValueError("Unknown loss policy or model choice.")
    if type(patient_window) is not int or not 1 <= patient_window <= 8:
        raise ValueError("Patient window must be an integer from 1 to 8.")
    if scheduler not in ("none", "plateau") or type(scheduler_patience) is not int or scheduler_patience < 0:
        raise ValueError("Invalid scheduler or patience.")
    if type(early_stopping_patience) is not int or early_stopping_patience < 0:
        raise ValueError("Early-stopping patience must be a nonnegative integer; zero disables it.")
    if not math.isfinite(min_delta) or not 0 <= min_delta < 1:
        raise ValueError("Minimum improvement must be finite, nonnegative and less than one.")
    if scheduler == "plateau" and early_stopping_patience and early_stopping_patience <= scheduler_patience+1:
        raise ValueError("Early stopping must allow epochs after the first scheduler reduction.")
    if pretrained is not None and model_choice != "swin":
        raise ValueError("Pretrained Swin weights require --model swin.")
    augmentation_config = intensity_augmentation_settings(augmentation)
    folder = _run_folder(seed, model_choice, learning_rate, empty_target_dice, patient_window,
                         augmentation, scheduler, early_stopping_patience,
                         None if contrast_config is None else contrast_config["name"],
                         None if normalization_config is None else normalization_config["name"])
    run_dir = Path(run_dir).resolve() if run_dir is not None else project_root/"experiments"/folder
    scheduler_config = ({"factor": 0.5, "patience": scheduler_patience, "threshold": min_delta,
                         "threshold_mode": "abs", "cooldown": 0, "min_lr": 1e-6}
                        if scheduler == "plateau" else None)
    stopping_config = ({"patience": early_stopping_patience, "min_delta": min_delta}
                       if early_stopping_patience else None)
    if scheduler_config and learning_rate < scheduler_config["min_lr"]:
        raise ValueError("Initial learning rate is below the scheduler minimum.")
    seed_everything(seed)
    training = NativeDwiSliceDataset(project_root, split="train", cache_size=patient_window,
                                    augmentation=augmentation, contrast=contrast_config,
                                    normalization=normalization_config, normalization_cohort=saved.get("normalization_cohort_sha256"))
    validation = NativeDwiSliceDataset(project_root, split="validation", cache_size=1,
                                      contrast=contrast_config, normalization=normalization_config,
                                      normalization_cohort=saved.get("normalization_cohort_sha256"))
    if (set(training.subjects) & set(validation.subjects) or training.config != validation.config
            or training.contrast_config != validation.contrast_config
            or training.normalization_config != validation.normalization_config):
        raise RuntimeError("Train/validation split or preprocessing is inconsistent.")
    sampler = PatientSliceSampler(training, seed=seed, patient_window=patient_window)
    settings = {
        "seed": seed, "architecture": "UNet2D", "base_channels": 16, "batch_size": 1,
        "optimizer": "Adam", "learning_rate": learning_rate, "precision": "float32", "augmentation": augmentation_config,
        "loss": {"name": "BCE_plus_soft_Dice", "smooth": 1.0, "weights": [1.0, 1.0], "padding_excluded": True},
        "sampler": "shuffle_patients_then_slices", "train_loss_aggregation": "mean_selected_slice",
        "validation_metric_aggregation": "mean_patient_foreground_overlap",
        "validation_loss_aggregation": "mean_all_source_slice", "preprocessing": training.config,
        "training_subjects": len(training.subjects), "training_slices": len(training),
        "validation_subjects": len(validation.subjects), "validation_slices": len(validation), "test_usage": "held_out",
    }
    if empty_target_dice != "include":
        settings["loss"]["empty_target_dice"] = empty_target_dice
    if contrast_config is not None:
        settings["contrast_preprocessing"] = contrast_config
    if normalization_config is not None:
        if training.brain_normalization.cohort_sha256 != validation.brain_normalization.cohort_sha256:
            raise RuntimeError("Training and validation brain mask cohorts differ.")
        settings.update(dwi_normalization=normalization_config,
                        normalization_cohort_sha256=training.brain_normalization.cohort_sha256)
    if patient_window != 1:
        settings.update(sampler="shuffle_patient_windows_then_interleave_slices",
                        patient_window=patient_window, training_volume_cache_size=patient_window)
    # Omit disabled additions to keep existing U-Net checkpoint settings compatible.
    if scheduler_config or stopping_config:
        settings.update(scheduler=scheduler_config, early_stopping=stopping_config,
                        callback_monitor="mean_patient_iou")
    if model_choice == "swin":
        settings.pop("base_channels")
        model_config = dict(saved.get("model_config", SWIN_CONFIG))
        if activation_checkpoint is not None:
            model_config["use_checkpoint"] = activation_checkpoint == "on"
        settings.update(architecture="SwinUnet2D", model_config=model_config,
                        model_padding="internal_bottom_right_to_32_then_crop_logits")
        if not resume or "output_head_memory_layout" in saved:
            settings["output_head_memory_layout"] = "contiguous_nchw"
    model = build_model(settings)
    if model_choice == "swin":
        if resume:
            if "pretrained" not in saved:
                raise ValueError("Swin run is missing its recorded pretrained initialization.")
            settings["pretrained"] = saved["pretrained"]
            if pretrained is not None and _file_hashes([Path(pretrained)])[Path(pretrained).name] != saved["pretrained"]["sha256"]:
                raise ValueError("Pretrained file differs from the recorded initialization.")
        else:
            path = Path(pretrained) if pretrained is not None else project_root/"pretrained_ckpt"/"swin_tiny_patch4_window7_224.pth"
            settings["pretrained"] = model.load_pretrained(path)
            print("Pretrained initialization:", settings["pretrained"], flush=True)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    callbacks = TrainingCallbacks(optimizer, scheduler_config, stopping_config) if scheduler_config or stopping_config else None
    config_paths = [project_root/"configs"/name for name in (
        "dwi_patient_split_seed42.json", "dwi_preprocessing_native_baseline.json",
        "dwi_native_training_slices_seed42.json", "dwi_geometry_review.json",
    )]
    config_hashes = _file_hashes(config_paths)
    source_paths = sorted(Path(__file__).parent.glob("*.py"))
    source_hashes = _file_hashes(source_paths)
    history, best_iou, best_epoch, start_epoch = [], -1.0, None, 1
    pending_validation = False
    if resume:
        checkpoint = load_checkpoint(run_dir/"last.pt")
        if saved != settings or recorded["source_config_hashes"] != config_hashes:
            raise ValueError("Resume settings or frozen dataset manifests differ from this run.")
        if checkpoint["settings"] != settings or checkpoint["source_config_hashes"] != config_hashes:
            raise ValueError("Checkpoint does not match the recorded run config.")
        if checkpoint["status"] not in ("complete", "validation_pending"):
            raise ValueError("Unknown checkpoint progress status.")
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        restore_rng_state(checkpoint["rng_state"])
        history = checkpoint["history"]
        if not history or history[-1]["epoch"] != checkpoint["epoch"]:
            raise ValueError("Checkpoint epoch history is inconsistent.")
        best_iou, best_epoch = checkpoint["best_mean_iou"], checkpoint["best_epoch"]
        pending_validation = checkpoint["status"] == "validation_pending"
        if callbacks is not None:
            if "callback_state" not in checkpoint:
                raise ValueError("Checkpoint is missing scheduler/early-stopping state.")
            callbacks.load_state_dict(checkpoint["callback_state"], checkpoint["epoch"]-int(pending_validation))
            if callbacks.stopped:
                print(f"Run already stopped early at epoch {checkpoint['epoch']}; best epoch {best_epoch}.", flush=True)
                return history
        start_epoch = checkpoint["epoch"] if pending_validation else checkpoint["epoch"]+1
        if epochs < start_epoch:
            raise ValueError(f"No work remaining: request at least {start_epoch} total epochs.")
        print(f"Resuming epoch {start_epoch}; validation pending={pending_validation}", flush=True)
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir/"config_snapshot").mkdir()
        (run_dir/"code_snapshot").mkdir()
        for path in config_paths:
            shutil.copyfile(path, run_dir/"config_snapshot"/path.name)
        for path in source_paths:
            shutil.copyfile(path, run_dir/"code_snapshot"/path.name)
        if training.brain_normalization is not None:
            shutil.copyfile(training.brain_normalization.manifest_path, run_dir/"config_snapshot/brain_normalization_manifest.json")
        write_json(run_dir/"run_config.json", {
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "initial_requested_epochs": epochs,
            "settings": settings, "source_config_hashes": config_hashes, "source_code_hashes": source_hashes,
            "environment": _environment_snapshot(device),
        })
    write_json(run_dir/"last_invocation.json", {
        "at_utc": datetime.now(timezone.utc).isoformat(), "resume": resume, "target_total_epochs": epochs,
        "source_code_hashes": source_hashes, "environment": _environment_snapshot(device),
    })
    print("\nMode: full-cohort source-resolution training", flush=True)
    print("Model:", settings["architecture"], "| device:", device, "| maximum total epochs:", epochs, flush=True)
    print("Adam initial learning rate:", learning_rate, "| current:", optimizer.param_groups[0]["lr"], flush=True)
    print("Scheduler:", scheduler_config, "| early stopping:", stopping_config, flush=True)
    if model_choice == "swin":
        print("Activation checkpointing:", settings["model_config"]["use_checkpoint"], flush=True)
    print("Empty-target Dice policy:", empty_target_dice, "| patient window:", patient_window, flush=True)
    print("Intensity augmentation:", "none" if augmentation_config is None else augmentation_config["name"], flush=True)
    print("Contrast preprocessing:", "none" if contrast_config is None else contrast_config, flush=True)
    print("DWI normalization:", "baseline_positive_p1_p99" if normalization_config is None else normalization_config["name"], flush=True)
    print(f"Train: {len(training.subjects)} patients, {len(training)} selected slices", flush=True)
    print(f"Validation: {len(validation.subjects)} patients, {len(validation)} source slices", flush=True)
    print("Run directory:", run_dir, flush=True)
    track_lr = callbacks is not None or model_choice == "swin"
    for epoch in range(start_epoch, epochs+1):
        if pending_validation:
            epoch_row = history[-1]
            pending_validation = False
        else:
            lr_used = optimizer.param_groups[0]["lr"]
            epoch_row = {"epoch": epoch, "training": train_one_epoch(model, optimizer, training, sampler, device, epoch,
                                                                      empty_target_dice=empty_target_dice), "validation": None}
            if track_lr:
                epoch_row["learning_rate"] = lr_used
            history.append(epoch_row)
        progress = {"epoch": epoch, "status": "validation_pending", "history": history,
                    "best_mean_iou": best_iou, "best_epoch": best_epoch, "settings": settings,
                    "source_config_hashes": config_hashes}
        if callbacks is not None:
            progress["callback_state"] = callbacks.state_dict()
        save_checkpoint(run_dir/"last.pt", model, optimizer, progress)
        write_json(run_dir/"history.json", history)
        print("Training checkpoint saved; starting validation...", flush=True)
        result = validate_patients(model, validation, device, empty_target_dice=empty_target_dice)
        epoch_row["validation"] = result
        write_json(run_dir/f"validation_epoch{epoch:03d}.json", result)
        # best.pt saves every strict new maximum; min_delta only governs controls.
        improved = result["mean_patient_iou"] > best_iou
        if improved:
            best_iou, best_epoch = result["mean_patient_iou"], epoch
        stopped = callbacks.on_validation_end(epoch, result["mean_patient_iou"]) if callbacks is not None else False
        if track_lr:
            epoch_row["next_learning_rate"] = optimizer.param_groups[0]["lr"]
        if callbacks is not None:
            epoch_row["epochs_without_improvement"] = callbacks.bad_epochs
            progress.update(callback_state=callbacks.state_dict(), stopped_early=stopped)
        progress.update(status="complete", best_mean_iou=best_iou, best_epoch=best_epoch)
        if improved:
            save_checkpoint(run_dir/"best.pt", model, optimizer, progress)
        save_checkpoint(run_dir/"last.pt", model, optimizer, progress)
        write_json(run_dir/"history.json", history)
        print(f"\nEpoch {epoch} complete | train loss={epoch_row['training']['mean_loss']:.6f} | "
              f"validation loss={result['mean_slice_loss']:.6f} | patient IoU={result['mean_patient_iou']:.6f} | "
              f"patient Dice={result['mean_patient_dice']:.6f}", flush=True)
        print(f"Best validation IoU={best_iou:.6f} at epoch {best_epoch}", flush=True)
        if track_lr:
            print(f"Learning rate: used={epoch_row['learning_rate']:.6g} | next={epoch_row['next_learning_rate']:.6g}", flush=True)
        if stopped:
            print(f"Early stopping: {callbacks.bad_epochs} epochs without improvement above {min_delta}; best epoch {best_epoch}.", flush=True)
            break
    print("Training finished. Test arrays were not read.", flush=True)
    print("Checkpoint:", run_dir/"last.pt", flush=True)
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true", help="Run one bounded diagnostic update.")
    modes.add_argument("--benchmark", action="store_true", help="Time updates on two training patients.")
    modes.add_argument("--train", action="store_true", help="Train and validate the full baseline cohort.")
    modes.add_argument("--inspect", action="store_true", help="Inspect checkpoint predictions on four training slices.")
    modes.add_argument("--overfit", action="store_true", help="Repeat four native training slices; default 200 diagnostic updates.")
    parser.add_argument("--model", choices=("unet", "swin"), dest="model_choice",
                        help="Architecture for --train; new runs default to unet, resume uses the recorded model.")
    parser.add_argument("--pretrained", type=Path,
                        help="Official Swin-T weights for a new --model swin run; not needed for resume/inference.")
    parser.add_argument("--activation-checkpoint", choices=("on", "off"),
                        help="Swin memory/computation tradeoff; default on, resume inherits the recorded setting.")
    parser.add_argument("--scheduler", choices=("none", "plateau"),
                        help="Validation IoU scheduler for --train; new runs default to none.")
    parser.add_argument("--scheduler-patience", type=int,
                        help="Plateau patience; default 3, resume uses the recorded value.")
    parser.add_argument("--early-stopping-patience", type=int,
                        help="Consecutive validation epochs without sufficient improvement; zero disables, default 0.")
    parser.add_argument("--min-delta", type=float,
                        help="Absolute IoU improvement threshold for training controls; default 0.0001.")
    parser.add_argument("--learning-rate", type=float,
                        help="Adam rate for --train/--overfit; new runs default to 0.001, resume uses the recorded rate.")
    parser.add_argument("--diagnostic-updates", type=int, help="Updates for --overfit only; default 200, limit 2000.")
    parser.add_argument("--empty-target-dice", choices=("include", "skip"),
                        help="Policy for --train/--overfit; new runs default to include, resume uses the recorded policy.")
    parser.add_argument("--patient-window", type=int, choices=range(1, 9),
                        help="Interleave slices within this many training patients; default 1, resume uses the recorded window.")
    parser.add_argument("--augmentation", choices=("none", "intensity_v1"),
                        help="Training-only intensity augmentation; new runs default to none, resume uses the recorded policy.")
    parser.add_argument("--contrast", choices=("none", "smooth_v1"),
                        help="Deterministic contrast for train/validation/inference; default none, resume inherits the saved rule.")
    parser.add_argument("--normalization", choices=("none", "brain_mask_v1"),
                        help="DWI percentile support for --train; default baseline, resume inherits the saved rule.")
    parser.add_argument("--checkpoint", type=Path, help="Checkpoint to inspect; defaults to last.pt in the run folder.")
    parser.add_argument("--epochs", type=int, default=1, help="Target total epochs, including completed epochs on resume.")
    parser.add_argument("--run-dir", type=Path, help="New experiment folder, or the existing folder when resuming.")
    parser.add_argument("--resume", action="store_true", help="Resume last.pt in the experiment folder.")
    parser.add_argument("--updates-per-subject", type=int, default=5)
    parser.add_argument("--device", choices=("xpu", "cpu", "cuda", "auto"), default="xpu")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--subject", default="sub-stroke0001")
    parser.add_argument("--slice", dest="slice_id", type=int, default=21)
    args = parser.parse_args()
    if args.resume and not args.train:
        parser.error("--resume requires --train")
    if args.checkpoint and not args.inspect:
        parser.error("--checkpoint requires --inspect")
    if args.learning_rate is not None and not (args.overfit or args.train):
        parser.error("--learning-rate requires --overfit or --train")
    if args.diagnostic_updates is not None and not args.overfit:
        parser.error("--diagnostic-updates requires --overfit")
    if args.empty_target_dice is not None and not (args.overfit or args.train):
        parser.error("--empty-target-dice requires --overfit or --train")
    if args.patient_window is not None and not args.train:
        parser.error("--patient-window requires --train")
    if args.augmentation is not None and not args.train:
        parser.error("--augmentation requires --train")
    if args.contrast is not None and not args.train:
        parser.error("--contrast requires --train; --inspect reads the checkpoint rule automatically")
    if args.normalization is not None and not args.train:
        parser.error("--normalization requires --train; --inspect reads the checkpoint rule automatically")
    if any(value is not None for value in (args.model_choice, args.pretrained, args.scheduler,
                                           args.scheduler_patience, args.early_stopping_patience, args.min_delta,
                                           args.activation_checkpoint)) and not args.train:
        parser.error("Model initialization and training controls require --train. Use model.py for synthetic Swin checks.")
    device = select_device(args.device)
    if args.check:
        run_one_update_check(args.project_root, device, args.subject, args.slice_id)
    elif args.benchmark:
        run_timing_benchmark(args.project_root, device, args.updates_per_subject)
    elif args.inspect:
        inspect_checkpoint(args.project_root, device, args.run_dir, args.checkpoint)
    elif args.overfit:
        run_native_overfit_check(args.project_root, device,
                                updates=200 if args.diagnostic_updates is None else args.diagnostic_updates,
                                learning_rate=1e-3 if args.learning_rate is None else args.learning_rate,
                                empty_target_dice="include" if args.empty_target_dice is None else args.empty_target_dice)
    else:
        run_baseline(args.project_root, device, args.epochs, args.run_dir, args.resume,
                     learning_rate=args.learning_rate, empty_target_dice=args.empty_target_dice,
                     patient_window=args.patient_window, augmentation=args.augmentation,
                     model_choice=args.model_choice, pretrained=args.pretrained, scheduler=args.scheduler,
                     scheduler_patience=args.scheduler_patience, early_stopping_patience=args.early_stopping_patience,
                     min_delta=args.min_delta, activation_checkpoint=args.activation_checkpoint,
                     contrast=args.contrast, normalization=args.normalization)


if __name__ == "__main__":
    main()
