"""MedSAM2 shuffled 2D/2.5D training with optional lesion-weighted BCE + soft Dice.

The original synchronous trainer/engine are reused through scoped adapters.
The effective class_weight policy is saved in settings and checked on resume;
the existing loss.name identifies the BCE+Dice family for both variants.
No source used by an existing unweighted run is edited by this entry point.
"""

import argparse
from contextlib import contextmanager
from copy import deepcopy
from functools import partial
import json
from pathlib import Path
import sys
import tempfile
import time

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dwi_segmentation import engine, train as trainer, train_25d as context, train_shuffled as shuffled
from dwi_segmentation.dataset import NativeDwiSliceDataset, PatientSliceSampler
from dwi_segmentation.loss import make_valid_mask
from dwi_segmentation.loss_weighted import (
    baseline_bce_dice_loss, bce_dice_loss, class_weight_settings,
)
from dwi_segmentation.medsam2 import MedSAM2SliceModel
from dwi_segmentation.medsam2_25d import (
    ARCHITECTURE as CONTEXT_ARCHITECTURE, MedSAM2ContextDataset, MedSAM2ContextModel,
    make_center_valid_mask,
)
from dwi_segmentation.utils import seed_everything, select_device, synchronize_device, write_json


def load_training_config(path, *, class_weight=None):
    """Delegate the unchanged input/order protocol to its original validator."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    policy = class_weight_settings(raw.pop("class_weight", None))
    if class_weight is not None:
        policy = class_weight_settings(class_weight)
    architecture = raw.get("architecture")
    if architecture not in ("MedSAM2SliceModel", CONTEXT_ARCHITECTURE):
        raise ValueError("Weighted entry point supports shuffled MedSAM2 2D or 2.5D only.")
    validator = context.load_training_config if architecture == CONTEXT_ARCHITECTURE else shuffled.load_training_config
    with tempfile.TemporaryDirectory(prefix="medsam_loss_config_") as folder:
        candidate = Path(folder) / "config.json"
        candidate.write_text(json.dumps(raw, allow_nan=False), encoding="utf-8")
        config = validator(candidate)
    return {**config, "class_weight": policy}


@contextmanager
def training_adapters(config):
    """Patch only for this synchronous run and restore every binding on exit."""
    previous = (trainer.load_training_config, trainer.NativeDwiSliceDataset, trainer.MedSAM2SliceModel,
                trainer.train_one_epoch, trainer.TRAINING_SOURCES, engine.bce_dice_loss, engine.make_valid_mask)
    is_context = config["architecture"] == CONTEXT_ARCHITECTURE
    trainer.load_training_config = lambda _path: deepcopy(config)
    trainer.NativeDwiSliceDataset = MedSAM2ContextDataset if is_context else NativeDwiSliceDataset
    trainer.MedSAM2SliceModel = MedSAM2ContextModel if is_context else MedSAM2SliceModel
    trainer.train_one_epoch = shuffled.train_one_epoch
    sources = ("train_shuffled.py",) + (("medsam2_25d.py", "train_25d.py") if is_context else ())
    trainer.TRAINING_SOURCES = (*previous[4], *sources, "loss_weighted.py", "train_weighted.py")
    engine.bce_dice_loss = partial(bce_dice_loss, lesion_weight=config["class_weight"]["lesion_weight"])
    engine.make_valid_mask = make_center_valid_mask if is_context else make_valid_mask
    try:
        yield
    finally:
        (trainer.load_training_config, trainer.NativeDwiSliceDataset, trainer.MedSAM2SliceModel,
         trainer.train_one_epoch, trainer.TRAINING_SOURCES, engine.bce_dice_loss, engine.make_valid_mask) = previous


def run_training(project_root, config_path, run_dir, device, epochs=100, resume=False,
                 pretrained=None, medsam2_repo=None, batch_size=None, *, class_weight=None):
    config = load_training_config(config_path, class_weight=class_weight)
    policy = config["class_weight"]
    print(f"Class-weighted BCE: {'ON' if policy['enabled'] else 'OFF'} | "
          f"lesion={policy['lesion_weight']:g}, background=1; soft Dice unchanged.", flush=True)
    with training_adapters(config):
        return trainer.run_training(project_root, config_path, run_dir, device, epochs, resume,
                                    pretrained, medsam2_repo, None, batch_size)


def check_batch(project_root, config_path, device, *, batch_size=None, pretrained=None,
                medsam2_repo=None, class_weight=None):
    """One real full-batch optimizer update; no experiment/checkpoint is written."""
    root = Path(project_root).resolve()
    config = load_training_config(config_path, class_weight=class_weight)
    size = config["batch_size"] if batch_size is None else batch_size
    if type(size) is not int or size < 1:
        raise ValueError("Batch size must be a positive integer.")
    seed_everything(config["seed"])
    is_context = config["architecture"] == CONTEXT_ARCHITECTURE
    dataset_type = MedSAM2ContextDataset if is_context else NativeDwiSliceDataset
    model_type = MedSAM2ContextModel if is_context else MedSAM2SliceModel
    valid_mask = make_center_valid_mask if is_context else make_valid_mask
    dataset = dataset_type(root, split="train", cache_size=1, spatial=config["spatial_preprocessing"])
    sampler = PatientSliceSampler(dataset, seed=config["seed"], patient_window=1)
    loader = shuffled.make_training_loader(dataset, sampler, batch_size=size)
    ids = next((indices for indices in loader.batch_sampler if len(indices) == size), None)
    if ids is None:
        raise ValueError("No patient has enough selected slices for a full check batch.")
    batch = torch.utils.data.default_collate([dataset[index] for index in ids])
    path = Path(pretrained) if pretrained is not None else root / "pretrained_ckpt" / config["pretrained_filename"]
    model = model_type(pretrained=path, repo=medsam2_repo,
                       spatial_preprocessing=config["spatial_preprocessing"]).to(device).train()
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=config["learning_rate"])
    image, target = batch["image"].to(device), batch["target"].to(device)
    synchronize_device(device)
    if device.type in ("xpu", "cuda"):
        getattr(torch, device.type).reset_peak_memory_stats(device)
    started = time.perf_counter()
    logits = model(image)
    valid = valid_mask(image, batch["padding"])
    total, bce, dice = bce_dice_loss(logits, target, valid, empty_target_dice=config["empty_target_dice"],
                                    lesion_weight=config["class_weight"]["lesion_weight"])
    with torch.no_grad():
        _, plain_bce, _ = baseline_bce_dice_loss(logits, target, valid,
                                                empty_target_dice=config["empty_target_dice"])
    if not torch.isfinite(total):
        raise RuntimeError("Non-finite weighted loss.")
    total.backward()
    failures = [name for name, p in model.named_parameters() if p.requires_grad and
                (p.grad is None or not torch.isfinite(p.grad).all())]
    if failures:
        raise RuntimeError(f"Missing/non-finite gradients: {failures[:5]}")
    probe = next(p for p in model.parameters() if p.requires_grad)
    before = probe.detach().clone()
    optimizer.step()
    synchronize_device(device)
    if torch.equal(probe, before) or not all(torch.isfinite(p).all() for p in model.parameters()):
        raise RuntimeError("Optimizer did not update the model or produced non-finite weights.")
    return {"status": "PASS", "device": str(device), "precision": "float32",
            "architecture": config["architecture"], "class_weight": config["class_weight"],
            "input_shape": list(image.shape), "target_shape": list(target.shape),
            "patient": batch["subject"][0], "slice_ids": batch["slice_id"].tolist(),
            "positive_slices": int(target.flatten(1).any(dim=1).sum()),
            "empty_slices": int((~target.flatten(1).any(dim=1)).sum()),
            "loss": float(total.detach()), "bce": float(bce.detach()), "unweighted_bce": float(plain_bce),
            "dice_loss": float(dice.detach()), "finite_gradients_and_updated_weights": True,
            "elapsed_seconds": time.perf_counter()-started,
            "peak_allocated_mib": (getattr(torch, device.type).max_memory_allocated(device) / 1024**2
                                   if device.type in ("xpu", "cuda") else None),
            "experiment_files_written": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--config", type=Path, help="Default: configs/medsam2_dwi_shuffled_weighted.json")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--device", choices=("xpu", "cuda", "cpu", "auto"), default="auto")
    parser.add_argument("--batch-size", type=int, help="Override config size; resume must match.")
    parser.add_argument("--epochs", type=int, default=100, help="Maximum TOTAL epochs, including completed epochs.")
    parser.add_argument("--resume", action="store_true")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--lesion-weight", type=float, help="Enable weighting with this positive BCE multiplier (>=1).")
    weights.add_argument("--no-class-weight", action="store_true", help="Use the original BCE + soft Dice exactly.")
    parser.add_argument("--pretrained", type=Path)
    parser.add_argument("--medsam2-repo", type=Path)
    parser.add_argument("--check-batch", action="store_true", help="One real optimizer update; no experiment written.")
    parser.add_argument("--report", type=Path, help="Optional JSON for --check-batch only.")
    args = parser.parse_args()
    if args.check_batch and (args.resume or args.run_dir is not None):
        parser.error("--check-batch does not use --resume or --run-dir")
    if not args.check_batch and (args.run_dir is None or args.report is not None):
        parser.error("Training requires --run-dir; --report is for --check-batch only")
    config_path = args.config or args.project_root / "configs" / "medsam2_dwi_shuffled_weighted.json"
    override = ({"enabled": False, "lesion_weight": 1.0} if args.no_class_weight else
                {"enabled": True, "lesion_weight": args.lesion_weight} if args.lesion_weight is not None else None)
    options = {"batch_size": args.batch_size, "pretrained": args.pretrained,
               "medsam2_repo": args.medsam2_repo, "class_weight": override}
    if args.check_batch:
        result = check_batch(args.project_root, config_path, select_device(args.device), **options)
        if args.report:
            write_json(args.report, result)
        print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    else:
        run_training(args.project_root, config_path, args.run_dir, select_device(args.device),
                     args.epochs, args.resume, **options)


if __name__ == "__main__":
    main()
