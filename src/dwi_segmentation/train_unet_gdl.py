"""Train U-Net or Swin-U-Net with the MedSAM2 BCE + GDL (+1) protocol."""

import argparse
from contextlib import contextmanager
from functools import partial
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dwi_segmentation import engine, train_swin_batched, train_unet_batched
from dwi_segmentation.loss_gdl import bce_gdl_loss
from dwi_segmentation.train_gdl import BASELINE_LOSS_NAME, GDL_SETTINGS, LOSS_NAME, _with_loss_name
from dwi_segmentation.utils import select_device


TRAINERS = {
    "unet": (train_unet_batched, "unet_dwi_shuffled.json"),
    "swin": (train_swin_batched, "swin_dwi_shuffled.json"),
}
GDL_POLICY = {**GDL_SETTINGS, "smooth": 1.0}
GDL_LABEL = "BCE + GDL (smoothing +1)"


def _baseline_view(record):
    if record.get("settings", {}).get("loss", {}).get("name") != LOSS_NAME:
        raise ValueError("Resume requires a BCE + GDL run. Start a new directory to change loss.")
    return _with_loss_name(record, BASELINE_LOSS_NAME)


@contextmanager
def training_adapters(base):
    """Scope the objective to one synchronous run and preserve baseline source hashes."""
    load_config = base.load_training_config
    write_json, save_checkpoint, load_checkpoint = base.write_json, base.save_checkpoint, base.load_checkpoint

    def load_gdl_config(path, **options):
        return {**load_config(path, **options), "gdl": dict(GDL_POLICY)}

    def write_gdl_json(path, payload):
        if path.name == "run_config.json":
            payload = _with_loss_name(payload, LOSS_NAME)
        return write_json(path, payload)

    def save_gdl_checkpoint(path, model, optimizer, progress):
        return save_checkpoint(path, model, optimizer, _with_loss_name(progress, LOSS_NAME))

    def load_gdl_checkpoint(path):
        return _baseline_view(load_checkpoint(path))

    def load_json(text):
        record = json.loads(text)
        if isinstance(record, dict) and {"settings", "source_code_hashes"} <= record.keys():
            return _baseline_view(record)
        return record

    def print_status(message, *args, **kwargs):
        if isinstance(message, str):
            message = message.replace("unweighted BCE + soft Dice", GDL_LABEL)
        print(message, *args, **kwargs)

    # The base trainers compare both the checkpoint and run_config.json against
    # an internal loss name. Only adapt the name for that comparison. The GDL
    # policy and the source/data hashes still have to match exactly.
    sources = (*base.TRAINING_SOURCES, "loss_gdl.py", "train_gdl.py", Path(__file__).name)
    with (patch.object(base, "load_training_config", load_gdl_config),
          patch.object(base, "TRAINING_SOURCES", sources),
          patch.object(base, "json", SimpleNamespace(loads=load_json)),
          patch.object(base, "write_json", write_gdl_json),
          patch.object(base, "save_checkpoint", save_gdl_checkpoint),
          patch.object(base, "load_checkpoint", load_gdl_checkpoint),
          patch.object(base, "print", print_status, create=True),
          patch.object(engine, "bce_dice_loss", partial(bce_gdl_loss, smooth=GDL_POLICY["smooth"]))):
        yield


def run_training(model, project_root, config_path, run_dir, device, epochs=50, resume=False, **options):
    base, _ = TRAINERS[model]
    print(f"Loss: {GDL_LABEL} | per-slice inverse-square weights | BCE only on empty lesion slices.", flush=True)
    with training_adapters(base):
        return base.run_training(project_root, config_path, run_dir, device, epochs=epochs,
                                 resume=resume, **options)


def check_batch(model, project_root, config_path, device, **options):
    base, _ = TRAINERS[model]
    with patch.object(base, "bce_dice_loss", partial(bce_gdl_loss, smooth=GDL_POLICY["smooth"])):
        report = base.check_batch(project_root, config_path, device, **options)
    report.update(loss_name=LOSS_NAME, gdl=dict(GDL_POLICY), gdl_loss=report.pop("dice_loss"))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(TRAINERS), required=True)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--config", type=Path, help="Default: the selected model's shuffled batch-16 config.")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--device", choices=("xpu", "cuda", "cpu", "auto"), default="auto")
    parser.add_argument("--batch-size", type=int, help="Default 16; resume must match the saved run.")
    parser.add_argument("--epochs", type=int, default=50, help="Maximum total epochs, including completed epochs.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pretrained", type=Path, help="Swin only: official Swin-T .pth file.")
    parser.add_argument("--activation-checkpoint", choices=("on", "off"), help="Swin only; defaults to on.")
    parser.add_argument("--check-batch", action="store_true", help="Test one full batch without saving an experiment.")
    args = parser.parse_args()
    if args.check_batch and (args.resume or args.run_dir is not None):
        parser.error("--check-batch does not use --resume or --run-dir")
    if not args.check_batch and args.run_dir is None:
        parser.error("training requires --run-dir")
    if args.model == "unet" and (args.pretrained is not None or args.activation_checkpoint is not None):
        parser.error("--pretrained and --activation-checkpoint apply only to --model swin")
    config_path = args.config or args.project_root / "configs" / TRAINERS[args.model][1]
    device = select_device(args.device)
    options = {"batch_size": args.batch_size}
    if args.model == "swin":
        options.update(pretrained=args.pretrained, activation_checkpoint=args.activation_checkpoint)
    if args.check_batch:
        report = check_batch(args.model, args.project_root, config_path, device, **options)
        print(json.dumps(report, indent=2, allow_nan=False), flush=True)
    else:
        run_training(args.model, args.project_root, config_path, args.run_dir, device,
                     args.epochs, args.resume, **options)


if __name__ == "__main__":
    main()
