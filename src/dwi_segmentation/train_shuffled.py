"""Opt-in shuffled patient/slice training; retain single-patient partial batches.

Reuse the recorded FP32 trainer and engine without editing their hashed sources.
Adapters are scoped to this synchronous training call and restored on every exit.
This entry point changes training order only; validation remains sequential.
"""

import argparse
from itertools import groupby
import json
from pathlib import Path
import sys
import tempfile

import torch
from torch.utils.data import DataLoader, Sampler

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dwi_segmentation import engine, train as trainer
from dwi_segmentation.dataset import NativeDwiSliceDataset, PatientSliceSampler
from dwi_segmentation.utils import select_device, write_json


DATA_ORDER = "shuffle_patients_then_slices"
SAMPLER_NAME = "shuffle_patient_blocks_and_slices_without_replacement"
_original_load_config = trainer.load_training_config


def load_training_config(path):
    """Validate the same model protocol plus the explicit shuffled-order policy."""
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if (config.get("data_order") != DATA_ORDER or config.get("sampler") != SAMPLER_NAME
            or type(config.get("patient_window")) is not int or config["patient_window"] != 1):
        raise ValueError("Expected shuffled patient/slice order with patient_window=1.")
    canonical = {k: v for k, v in config.items() if k not in ("sampler", "patient_window")}
    canonical["data_order"] = engine.TRAINING_DATA_ORDER
    # Delegate all original protocol/optimizer/batch checks to the original loader.
    # Only this temporary validation copy is translated; snapshots retain the real policy.
    with tempfile.TemporaryDirectory(prefix="medsam_shuffled_config_") as folder:
        candidate = Path(folder) / "config.json"
        candidate.write_text(json.dumps(canonical, allow_nan=False), encoding="utf-8")
        validated = _original_load_config(candidate)
    return {**validated, "data_order": DATA_ORDER, "sampler": SAMPLER_NAME, "patient_window": 1}


class ShuffledPatientBatchSampler(Sampler):
    """Use the existing seeded sampler, splitting only inside patient boundaries."""

    def __init__(self, dataset, sampler, batch_size):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Batch size must be a positive integer.")
        if (dataset.split != "train" or not isinstance(sampler, PatientSliceSampler)
                or sampler.patient_window != 1 or sampler.max_slices_per_subject is not None
                or sampler.subjects != list(dataset.subjects)):
            raise ValueError("Shuffled batches require every training patient and patient_window=1.")
        self.dataset, self.sampler, self.batch_size = dataset, sampler, batch_size

    def __len__(self):
        return sum((len(indices) + self.batch_size - 1) // self.batch_size
                   for indices in self.sampler.groups.values())

    def __iter__(self):
        indices = list(self.sampler)
        if sorted(indices) != list(range(len(self.dataset))):
            raise RuntimeError("The shuffled epoch must use every selected slice exactly once.")
        visited = set()
        for subject, group in groupby(indices, key=lambda i: self.dataset.slice_index[i][0]):
            if subject in visited:
                raise RuntimeError("Shuffled patient blocks are not contiguous.")
            visited.add(subject)
            patient_indices = list(group)
            for start in range(0, len(patient_indices), self.batch_size):
                yield patient_indices[start:start + self.batch_size]


def make_training_loader(dataset, sampler, *, batch_size=16):
    return DataLoader(dataset, batch_sampler=ShuffledPatientBatchSampler(dataset, sampler, batch_size),
                      num_workers=0, pin_memory=False)


def train_one_epoch(model, optimizer, dataset, sampler, device, epoch, log_every=100,
                    empty_target_dice="include", *, seed=42, batch_size=16):
    """Retain the original engine's loss, gradients and complete-epoch coverage checks."""
    if sampler is not None:
        raise ValueError("The shuffled entry point constructs its recorded sampler itself.")
    shuffled = PatientSliceSampler(dataset, seed=seed, patient_window=1)
    previous_loader = engine.make_training_loader
    engine.make_training_loader = make_training_loader
    try:
        return engine.train_one_epoch(model, optimizer, dataset, shuffled, device, epoch,
                                      log_every, empty_target_dice, seed=seed, batch_size=batch_size)
    finally:
        engine.make_training_loader = previous_loader


def run_training(project_root, config_path, run_dir, device, epochs=100, resume=False,
                 pretrained=None, medsam2_repo=None, normalization=None, batch_size=None):
    """Separate recorded protocol: never resume an ordered run into shuffled training."""
    previous = trainer.load_training_config, trainer.train_one_epoch, trainer.TRAINING_SOURCES
    trainer.load_training_config = load_training_config
    trainer.train_one_epoch = train_one_epoch
    trainer.TRAINING_SOURCES = (*previous[2], "train_shuffled.py")
    try:
        return trainer.run_training(project_root, config_path, run_dir, device, epochs, resume,
                                    pretrained, medsam2_repo, normalization, batch_size)
    finally:
        trainer.load_training_config, trainer.train_one_epoch, trainer.TRAINING_SOURCES = previous


def check_order(project_root, config_path, *, batch_size=None, epoch=1, normalization=None):
    """Audit actual batch-sampler indices without loading images, a model, or an accelerator."""
    if type(epoch) is not int or epoch < 1:
        raise ValueError("Preview epoch must be a positive integer.")
    config = load_training_config(config_path)
    size = config["batch_size"] if batch_size is None else batch_size
    dataset = NativeDwiSliceDataset(project_root, split="train", cache_size=1,
                                    spatial=config["spatial_preprocessing"], normalization=normalization)
    sampler = PatientSliceSampler(dataset, seed=config["seed"], patient_window=1)
    sampler.set_epoch(epoch - 1)
    loader = make_training_loader(dataset, sampler, batch_size=size)
    batches = list(loader.batch_sampler)
    assert batches == list(loader.batch_sampler), "Repeated iteration changed the seeded order."
    rows = []
    for number, indices in enumerate(batches, 1):
        keys = [dataset.slice_index[i] for i in indices]
        assert len({subject for subject, z in keys}) == 1
        rows.append({"batch": number, "patient": keys[0][0], "size": len(keys),
                     "slice_ids": [z for subject, z in keys], "partial": len(keys) < size})
    return {"data_order": DATA_ORDER, "sampler": SAMPLER_NAME, "patient_window": 1,
            "epoch": epoch, "seed": config["seed"], "batch_size": size,
            "patients": len(dataset.subjects), "slices": len(dataset), "updates": len(rows),
            "partial_batches": sum(row["partial"] for row in rows),
            "coverage_no_duplicates_and_patient_boundaries": "PASS",
            "images_loaded": False, "batches": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--config", type=Path, help="Default: configs/medsam2_dwi_shuffled.json")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--device", choices=("xpu", "cuda", "cpu", "auto"), default="auto")
    parser.add_argument("--epochs", type=int, default=100, help="Maximum TOTAL epochs, including completed epochs.")
    parser.add_argument("--batch-size", type=int, help="Override config batch size (default 16).")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--normalization", choices=("none", "brain_mask_v1"))
    parser.add_argument("--pretrained", type=Path)
    parser.add_argument("--medsam2-repo", type=Path)
    parser.add_argument("--check-order", action="store_true", help="Inspect seeded batch indices only; no training.")
    parser.add_argument("--epoch", type=int, default=1, help="Epoch to preview with --check-order.")
    parser.add_argument("--report", type=Path, help="Optional JSON output for --check-order.")
    args = parser.parse_args()
    config_path = args.config or args.project_root / "configs/medsam2_dwi_shuffled.json"
    if args.check_order:
        if args.resume:
            parser.error("--check-order previews indices; it cannot resume training.")
        report = check_order(args.project_root, config_path, batch_size=args.batch_size,
                             epoch=args.epoch, normalization=args.normalization)
        print(json.dumps({**report, "batches": report["batches"][:5]}, indent=2))
        if args.report:
            write_json(args.report, report)
    else:
        if args.run_dir is None:
            parser.error("--run-dir is required; choose a NEW directory for this shuffled-order experiment.")
        run_training(args.project_root, config_path, args.run_dir, select_device(args.device),
                     args.epochs, args.resume, args.pretrained, args.medsam2_repo,
                     args.normalization, args.batch_size)


if __name__ == "__main__":
    main()
