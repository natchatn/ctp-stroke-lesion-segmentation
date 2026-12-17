"""MedSAM2 2.5D with patient-then-slice order; keep every patient-tail batch."""

import argparse
import json
from pathlib import Path
import sys
import tempfile

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dwi_segmentation import engine, train as trainer, train_25d as context_trainer
from dwi_segmentation.medsam2_25d import MedSAM2ContextDataset, context_settings
from dwi_segmentation.utils import select_device, write_json


def load_training_config(path):
    """Validate the same 2.5D controls, with an explicit sequential-order policy."""
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if config.get("data_order") != engine.TRAINING_DATA_ORDER or {"sampler", "patient_window"} & config.keys():
        raise ValueError("Ordered 2.5D requires data_order=patient_then_slice without shuffled sampler/window settings.")
    # Reuse the unchanged context/model/optimizer validator on a temporary copy.
    # Actual settings, snapshots and checkpoints retain patient_then_slice.
    canonical = {**config, "data_order": context_trainer.shuffled.DATA_ORDER,
                 "sampler": context_trainer.shuffled.SAMPLER_NAME, "patient_window": 1}
    with tempfile.TemporaryDirectory(prefix="medsam25d_ordered_config_") as folder:
        candidate = Path(folder) / "config.json"
        candidate.write_text(json.dumps(canonical, allow_nan=False), encoding="utf-8")
        validated = context_trainer.load_training_config(candidate)
    return {**{k: v for k, v in validated.items() if k not in ("sampler", "patient_window")},
            "data_order": engine.TRAINING_DATA_ORDER}


def run_training(project_root, config_path, run_dir, device, epochs=100, resume=False,
                 pretrained=None, medsam2_repo=None, batch_size=None):
    with context_trainer.training_adapters():
        trainer.load_training_config = load_training_config
        # The original trainer passes sampler=None. The original engine uses
        # sequential central indices, grouping batches inside each patient.
        trainer.train_one_epoch = engine.train_one_epoch
        trainer.TRAINING_SOURCES = (*trainer.TRAINING_SOURCES, "train_25d_ordered.py")
        print("MedSAM2 2.5D | ordered patient then central slice | no shuffling.", flush=True)
        return trainer.run_training(project_root, config_path, run_dir, device, epochs, resume,
                                    pretrained, medsam2_repo, None, batch_size)


def check_context(project_root, config_path, *, batch_size=None, epoch=1):
    """Check the complete ordered central index and read one actual context batch."""
    if type(epoch) is not int or epoch < 1:
        raise ValueError("Epoch must be a positive integer.")
    config = load_training_config(config_path)
    size = config["batch_size"] if batch_size is None else batch_size
    dataset = MedSAM2ContextDataset(project_root, split="train", spatial=config["spatial_preprocessing"])
    loader = engine.make_training_loader(dataset, sampler=None, batch_size=size)
    batches = list(loader.batch_sampler)
    flat = [i for batch in batches for i in batch]
    assert flat == list(range(len(dataset)))
    assert batches == list(loader.batch_sampler)
    rows = []
    for number, ids in enumerate(batches, 1):
        keys = [dataset.slice_index[i] for i in ids]
        assert len({subject for subject, z in keys}) == 1
        z_ids = [z for subject, z in keys]
        assert z_ids == sorted(set(z_ids))
        rows.append({"batch": number, "patient": keys[0][0], "size": len(ids),
                     "slice_ids": z_ids, "partial": len(ids) < size})
    for subject, z in dataset.slice_index:
        ids = dataset.context_slice_ids(subject, z)
        assert ids[1] == z and max(ids) - min(ids) <= 2
    actual = next(iter(loader))
    assert actual["image"].shape[1:] == (3, 512, 512)
    assert actual["target"].shape[1:] == (1, 512, 512)
    assert torch.isfinite(actual["image"]).all() and 0 <= actual["image"].min() <= actual["image"].max() <= 1
    assert ((actual["target"] == 0) | (actual["target"] == 1)).all()
    steps = list(dataset.ras_slice_steps_mm.values())
    return {"status": "PASS", "data_order": config["data_order"], "shuffling": False,
            "epoch": epoch, "same_central_order_every_epoch": True, "batch_size": size,
            "patients": len(dataset.subjects), "slices": len(dataset), "updates": len(batches),
            "partial_batches": sum(row["partial"] for row in rows),
            "input_shape": list(actual["image"].shape), "target_shape": list(actual["target"].shape),
            "first_patient": actual["subject"][0], "central_slice_ids": actual["slice_id"].tolist(),
            "context_slice_ids": actual["context_slice_ids"].tolist(),
            "ras_grid_step_mm_range": [min(steps), max(steps)], "context_input": context_settings(),
            "model_or_gpu_loaded": False, "experiment_files_written": False, "batches": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--config", type=Path, help="Default: configs/medsam2_dwi_25d_ordered.json")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--device", choices=("xpu", "cuda", "cpu", "auto"), default="auto")
    parser.add_argument("--batch-size", type=int, help="Default 16; resume must match the saved setting.")
    parser.add_argument("--epochs", type=int, default=100, help="Maximum TOTAL epochs, including completed epochs.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pretrained", type=Path)
    parser.add_argument("--medsam2-repo", type=Path)
    parser.add_argument("--check-context", action="store_true", help="Check ordering and one real CPU batch; no model or GPU.")
    parser.add_argument("--epoch", type=int, default=1, help="Preview epoch; order is the same for all epochs.")
    parser.add_argument("--report", type=Path, help="Optional full JSON report for --check-context.")
    args = parser.parse_args()
    config = args.config or args.project_root / "configs/medsam2_dwi_25d_ordered.json"
    if args.check_context:
        if args.resume or args.run_dir is not None:
            parser.error("--check-context does not use --resume or --run-dir")
        result = check_context(args.project_root, config, batch_size=args.batch_size, epoch=args.epoch)
        if args.report is not None:
            write_json(args.report, result)
        print(json.dumps({**result, "batches": result["batches"][:5]}, indent=2, allow_nan=False), flush=True)
    else:
        if args.run_dir is None or args.report is not None:
            parser.error("Training requires --run-dir; --report applies to --check-context only")
        run_training(args.project_root, config, args.run_dir, select_device(args.device), args.epochs,
                     args.resume, args.pretrained, args.medsam2_repo, args.batch_size)


if __name__ == "__main__":
    main()
