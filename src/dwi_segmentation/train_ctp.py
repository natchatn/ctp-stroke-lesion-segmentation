"""Fine-tune the selected DWI MedSAM2 checkpoint on one CTP map at a time."""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path
from statistics import mean
import sys
from unittest.mock import patch

import nibabel as nib

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dwi_segmentation import engine, train as trainer, train_gdl as gdl, train_weighted as weighted
from dwi_segmentation.ctp_dataset import (
    MANIFEST_FILE, MODALITIES, SPLIT_FILE, NativeCtpSliceDataset, prepare_manifest,
)
from dwi_segmentation.medsam2 import MedSAM2SliceModel
from dwi_segmentation.utils import file_hashes, load_checkpoint, select_device


DEFAULT_CONFIG = "medsam2_dwi_shuffled.json"
DEFAULT_DWI_RUN = "dwi_medsam2_2411_letterbox512_batch16_shuffled_gdl_smooth1_seed42"
INPUT_TRANSFORM = "single_ctp_map_positive_p99_then_letterbox512_rgb_imagenet_mean_std"


def _dwi_initialization(project_root, checkpoint, config):
    checkpoint = Path(checkpoint)
    before = checkpoint.stat()
    state = load_checkpoint(checkpoint)
    settings = state["settings"]
    split_path = Path(project_root) / "configs" / SPLIT_FILE
    if (state["status"] != "complete" or state["epoch"] != state["best_epoch"]
            or settings["architecture"] != "MedSAM2SliceModel" or settings.get("ctp") is not None
            or settings.get("input_transform") != config["input_transform"]
            or settings.get("loss", {}).get("name") != gdl.LOSS_NAME or settings.get("gdl") != config["gdl"]
            or settings.get("pretrained_sha256") != config["pretrained_sha256"]
            or settings.get("upstream_commit") != config["upstream_commit"]
            or state["source_config_hashes"].get(SPLIT_FILE) != file_hashes([split_path])[SPLIT_FILE]):
        raise ValueError("Expected the best completed 2D DWI BCE + GDL (+1) checkpoint on this patient split.")
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    after = checkpoint.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("The DWI checkpoint changed while loading initialization weights.")
    origin = {"kind": "dwi_best_model_state", "checkpoint_sha256": digest,
              "epoch": state["epoch"], "validation_mean_patient_iou": state["best_mean_iou"]}
    return origin, state["model_state"]


def _model_from_weights(model_state, *, pretrained=None, repo=None, spatial_preprocessing=None):
    model = MedSAM2SliceModel(pretrained=None, repo=repo, spatial_preprocessing=spatial_preprocessing)
    if model_state is not None:
        model.load_state_dict(model_state, strict=True)
    return model


def validate_ctp(model, dataset, device, empty_target_dice="skip", *, batch_size=16):
    """Keep full-volume scores primary; also score shared slices from the same predictions."""
    score_full_volume = engine.foreground_overlap
    subjects = iter(dataset.subjects)
    coverage = {}

    def score_volume(prediction, reference):
        subject = next(subjects)
        ids = dataset.common_slice_ids[subject]
        full = score_full_volume(prediction, reference)
        shared = None
        if ids:
            transform = dataset.plans[subject]["transform"]
            pred_ras = nib.orientations.apply_orientation(prediction, transform)
            ref_ras = nib.orientations.apply_orientation(reference, transform)
            shared = score_full_volume(pred_ras[:, :, ids], ref_ras[:, :, ids])
        coverage[subject] = shared
        return full

    with patch.object(engine, "foreground_overlap", score_volume):
        result = engine.validate_patients(model, dataset, device, empty_target_dice, batch_size=batch_size)
    if list(coverage) != [row["subject"] for row in result["patients"]]:
        raise RuntimeError("Coverage metrics and full-volume validation patients differ.")
    outside_voxels = 0
    for row in result["patients"]:
        shared = coverage[row["subject"]]
        outside_voxels += row["true_positive"] + row["false_negative"]
        if shared is not None:
            outside_voxels -= shared["true_positive"] + shared["false_negative"]
        row["common_coverage"] = shared
    covered = [row for row in coverage.values() if row is not None]
    result["common_coverage"] = {
        "subjects": len(covered),
        "slices": sum(map(len, dataset.common_slice_ids.values())),
        "mean_patient_iou": mean(row["iou"] for row in covered) if covered else None,
        "mean_patient_dice": mean(row["dice"] for row in covered) if covered else None,
        "reference_voxels_outside": outside_voxels,
    }
    return result


def _training_config(config_path):
    config = gdl.load_training_config(config_path, smoothing=1)
    if config["architecture"] != "MedSAM2SliceModel":
        raise ValueError("This CTP comparison uses the MedSAM2 2D single-slice configuration.")
    return config


def run_training(project_root, config_path, run_dir, device, *, data_root, modality,
                 dwi_checkpoint=None, epochs=8, resume=False, batch_size=None, medsam2_repo=None):
    project_root, run_dir = Path(project_root), Path(run_dir)
    if not resume and run_dir.exists():
        raise FileExistsError(f"New CTP runs require a new run directory: {run_dir}")
    config = _training_config(config_path)
    if resume:
        if dwi_checkpoint is not None:
            raise ValueError("Resume uses the CTP checkpoint and its recorded DWI initialization.")
        record = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
        ctp = record["settings"].get("ctp", {})
        if ctp.get("modality") != modality:
            raise ValueError("Resume requires a CTP run with the same modality.")
        origin, model_state = ctp["initialization"], None
    else:
        path = dwi_checkpoint or project_root / "experiments" / DEFAULT_DWI_RUN / "best.pt"
        origin, model_state = _dwi_initialization(project_root, path, config)
    config.update(input_transform=INPUT_TRANSFORM, ctp={"modality": modality, "initialization": origin})
    dataset_factory = partial(NativeCtpSliceDataset, data_root=data_root, modality=modality)
    model_factory = partial(_model_from_weights, model_state)

    def print_status(message, *args, **options):
        if message == "DWI normalization:":
            print(f"CTP normalization: {modality.upper()} per-volume positive p99", **options)
        else:
            print(message, *args, **options)

    print(f"CTP {modality.upper()} | BCE + GDL (smoothing +1) | DWI initialization epoch {origin['epoch']}",
          flush=True)
    with gdl.training_adapters(config):
        sources = (*trainer.TRAINING_SOURCES, "ctp_dataset.py", Path(__file__).name)
        with (patch.object(trainer, "NativeDwiSliceDataset", dataset_factory),
              patch.object(trainer, "MedSAM2SliceModel", model_factory),
              patch.object(trainer, "DATA_CONFIGS", (SPLIT_FILE, MANIFEST_FILE)),
              patch.object(trainer, "TRAINING_SOURCES", sources),
              patch.object(trainer, "validate_patients", validate_ctp),
              patch.object(trainer, "print", print_status, create=True)):
            return trainer.run_training(project_root, config_path, run_dir, device, epochs=epochs,
                                        resume=resume, medsam2_repo=medsam2_repo, batch_size=batch_size)


def check_batch(project_root, config_path, device, *, data_root, modality, dwi_checkpoint=None,
                batch_size=None, medsam2_repo=None):
    config = _training_config(config_path)
    path = dwi_checkpoint or Path(project_root) / "experiments" / DEFAULT_DWI_RUN / "best.pt"
    origin, model_state = _dwi_initialization(project_root, path, config)
    dataset_factory = partial(NativeCtpSliceDataset, data_root=data_root, modality=modality)
    with (patch.object(weighted, "NativeDwiSliceDataset", dataset_factory),
          patch.object(weighted, "MedSAM2SliceModel", partial(_model_from_weights, model_state))):
        report = gdl.check_batch(project_root, config_path, device, smoothing=1,
                                 batch_size=batch_size, medsam2_repo=medsam2_repo)
    report["ctp"] = {"modality": modality, "initialization": origin}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--data-root", type=Path, help="Derivatives directory (local default: ../train/derivatives).")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--modality", choices=MODALITIES)
    parser.add_argument("--dwi-checkpoint", type=Path, help="Default: the recorded best MedSAM2 2D GDL +1 run.")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=8, help="Maximum total epochs, including completed epochs.")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device", choices=("xpu", "cuda", "cpu", "auto"), default="auto")
    parser.add_argument("--medsam2-repo", type=Path)
    parser.add_argument("--resume", action="store_true")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--prepare-manifest", action="store_true", help="Freeze the shared CBV/CBF slice index.")
    action.add_argument("--check-batch", action="store_true", help="Check one batch without saving an experiment.")
    args = parser.parse_args()
    root = args.project_root.resolve()
    data = args.data_root or root.parent / "train" / "derivatives"
    if (args.prepare_manifest or args.check_batch) and (args.run_dir is not None or args.resume):
        parser.error("manifest preparation and batch checks do not use --run-dir or --resume")
    if args.prepare_manifest:
        print(json.dumps(prepare_manifest(root, data), indent=2), flush=True)
        return
    if args.modality is None:
        parser.error("training and batch checks require --modality")
    if not args.check_batch and args.run_dir is None:
        parser.error("training requires --run-dir")
    config = args.config or root / "configs" / DEFAULT_CONFIG
    device = select_device(args.device)
    options = dict(data_root=data, modality=args.modality, dwi_checkpoint=args.dwi_checkpoint,
                   batch_size=args.batch_size, medsam2_repo=args.medsam2_repo)
    if args.check_batch:
        report = check_batch(root, config, device, **options)
        print(json.dumps(report, indent=2, allow_nan=False), flush=True)
    else:
        run_training(root, config, args.run_dir, device, epochs=args.epochs, resume=args.resume, **options)


if __name__ == "__main__":
    main()
