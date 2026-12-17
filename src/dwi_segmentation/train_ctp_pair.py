"""Fine-tune the DWI MedSAM2 checkpoint on fixed-window CBV, CBF and their mirrors."""

import argparse
from functools import partial
import json
from pathlib import Path
from statistics import mean
import sys
from unittest.mock import patch

import torch
from torch import nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dwi_segmentation import engine, train as trainer, train_ctp, train_gdl as gdl, train_weighted as weighted
from dwi_segmentation.ctp_dataset import MANIFEST_FILE, SPLIT_FILE
from dwi_segmentation.ctp_pair import CtpPairDataset, MANIFEST, MODALITY, prepare_pair
from dwi_segmentation.loss import make_valid_mask
from dwi_segmentation.medsam2_25d import MedSAM2ContextModel
from dwi_segmentation.utils import select_device


INPUT_TRANSFORM = "paired_fixed_window_ncct_mask_mirror_letterbox512_conv4to3_imagenet"
RUN_NAME = "ctp_medsam2_2d_cbv_cbf_fixed_window_mirror_gdl_smooth1_seed42"


class MedSAM2CtpPairModel(MedSAM2ContextModel):
    """Reuse the encoder/decoder with a trainable pointwise projection to 3 channels."""

    def __init__(self, model_state=None, *, pretrained=None, repo=None,
                 spatial_preprocessing="letterbox_512_v1"):
        super().__init__(repo=repo, spatial_preprocessing=spatial_preprocessing)
        if model_state is not None:
            self.load_state_dict(model_state, strict=True)
        self.input_projection = nn.Conv2d(4, 3, kernel_size=1, bias=False)
        # Start with convex mixtures, with every input contributing from the first update.
        with torch.no_grad():
            weights = torch.tensor([[0.70, 0.20, 0.05, 0.05],
                                    [0.20, 0.70, 0.05, 0.05],
                                    [0.35, 0.35, 0.15, 0.15]])
            self.input_projection.weight.copy_(weights[:, :, None, None])

    def forward(self, image):
        if image.ndim != 4 or tuple(image.shape[1:]) != (4, 512, 512):
            raise ValueError("Paired CTP requires [B,4,512,512] in CBV, CBF, mirrored CBV/CBF order.")
        return super().forward(self.input_projection(image))


def _valid_pixels(image, padding):
    return make_valid_mask(image[:, :1], padding)


def _validation(*args, **kwargs):
    report = train_ctp.validate_ctp(*args, **kwargs)
    for row in report["patients"]:
        tp, fp, fn = (row[key] for key in ("true_positive", "false_positive", "false_negative"))
        row["precision"] = tp / (tp + fp) if tp + fp else None
        row["recall"] = tp / (tp + fn) if tp + fn else None
    for metric in ("precision", "recall"):
        defined = [row[metric] for row in report["patients"] if row[metric] is not None]
        report[f"mean_patient_{metric}"] = mean(defined) if defined else None
    return report


def run(project_root, config_path, device, *, data_root, run_dir=None, check=False,
        epochs=8, resume=False, batch_size=None, medsam2_repo=None, dwi_checkpoint=None):
    config = train_ctp._training_config(config_path)
    if resume:
        if dwi_checkpoint is not None:
            raise ValueError("Resume restores the paired CTP checkpoint.")
        record = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))["settings"]
        if record.get("input_transform") != INPUT_TRANSFORM or record.get("ctp", {}).get("modality") != MODALITY:
            raise ValueError("Resume requires a paired fixed-window CTP run.")
        origin, model_state = record["ctp"]["initialization"], None
    else:
        if run_dir is not None and run_dir.exists():
            raise FileExistsError(f"Choose a new experiment directory or use --resume: {run_dir}")
        path = dwi_checkpoint or project_root / "experiments" / train_ctp.DEFAULT_DWI_RUN / "best.pt"
        origin, model_state = train_ctp._dwi_initialization(project_root, path, config)
    ctp = {"modality": MODALITY, "initialization": origin}
    config.update(architecture=MedSAM2CtpPairModel.__name__, input_transform=INPUT_TRANSFORM, ctp=ctp,
                  trainable_components=[*config["trainable_components"], "input_projection"])
    dataset = partial(CtpPairDataset, data_root=data_root)
    model = partial(MedSAM2CtpPairModel, model_state)
    print(f"CBV + CBF | fixed windows | NCCT mask and mirrors | DWI epoch {origin['epoch']}", flush=True)
    if check:
        with (patch.object(weighted, "NativeDwiSliceDataset", dataset),
              patch.object(weighted, "MedSAM2SliceModel", model),
              patch.object(weighted, "make_valid_mask", _valid_pixels)):
            report = gdl.check_batch(project_root, config_path, device, smoothing=1,
                                     batch_size=batch_size, medsam2_repo=medsam2_repo)
        return {**report, "architecture": config["architecture"], "ctp": ctp}

    def print_status(message, *args, **kwargs):
        if message == "DWI normalization:":
            print("CTP normalization: fixed CBV [0, 10], CBF [0, 35], scaled to [0, 1]", **kwargs)
        else:
            print(message, *args, **kwargs)

    with gdl.training_adapters(config):
        sources = (*trainer.TRAINING_SOURCES, "medsam2_25d.py", "ctp_dataset.py", "train_ctp.py",
                   "ctp_pair.py", Path(__file__).name)
        with (patch.object(trainer, "NativeDwiSliceDataset", dataset),
              patch.object(trainer, "MedSAM2SliceModel", model),
              patch.object(trainer, "DATA_CONFIGS", (SPLIT_FILE, MANIFEST_FILE, MANIFEST)),
              patch.object(trainer, "TRAINING_SOURCES", sources),
              patch.object(trainer, "validate_patients", _validation),
              patch.object(trainer, "print", print_status, create=True),
              patch.object(engine, "make_valid_mask", _valid_pixels)):
            return trainer.run_training(project_root, config_path, run_dir, device, epochs=epochs,
                                        resume=resume, batch_size=batch_size, medsam2_repo=medsam2_repo)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--ncct-root", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--dwi-checkpoint", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device", choices=("xpu", "cuda", "cpu", "auto"), default="auto")
    parser.add_argument("--medsam2-repo", type=Path)
    parser.add_argument("--resume", action="store_true")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--prepare", action="store_true", help="Prepare the NCCT masks and alignment.")
    action.add_argument("--check-batch", action="store_true", help="Run one optimizer step without saving a run.")
    args = parser.parse_args()
    root = args.project_root.resolve()
    data_root = args.data_root or root.parent / "train" / "derivatives"
    if (args.prepare or args.check_batch) and (args.run_dir is not None or args.resume):
        parser.error("--prepare and --check-batch do not use --run-dir or --resume")
    if args.prepare:
        ncct_root = args.ncct_root or root.parent / "train" / "raw_data"
        result = prepare_pair(root, data_root, ncct_root)
        print(f"Prepared {len(result['patients'])} patients.", flush=True)
        return
    if args.ncct_root is not None:
        parser.error("--ncct-root is only needed with --prepare")
    config = args.config or root / "configs" / train_ctp.DEFAULT_CONFIG
    run_dir = None if args.check_batch else (args.run_dir or root / "experiments" / RUN_NAME)
    result = run(root, config, select_device(args.device), data_root=data_root, run_dir=run_dir,
                 check=args.check_batch, epochs=args.epochs, resume=args.resume, batch_size=args.batch_size,
                 medsam2_repo=args.medsam2_repo, dwi_checkpoint=args.dwi_checkpoint)
    if args.check_batch:
        print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
