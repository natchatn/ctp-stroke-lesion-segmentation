"""Run shuffled MedSAM2 2D or 2.5D with unweighted BCE and Generalized Dice."""

import argparse
from contextlib import contextmanager
from functools import partial
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dwi_segmentation import engine, train as trainer, train_weighted as weighted
from dwi_segmentation.loss_gdl import SMOOTH, bce_gdl_loss
from dwi_segmentation.utils import select_device


LOSS_NAME = "BCE_plus_GDL"
BASELINE_LOSS_NAME = "BCE_plus_soft_Dice"
GDL_SETTINGS = {
    "class_weights": "inverse_squared_valid_target_counts",
    "weight_normalization": "relative_to_lesion_per_slice",
    "smooth": SMOOTH,
    "absent_background": "omit",
}


def load_training_config(path, *, smoothing=SMOOTH):
    if smoothing not in (0, 1):
        raise ValueError("Smoothing must be 0 or 1.")
    config = weighted.load_training_config(path)
    if config["class_weight"]["enabled"] or config["empty_target_dice"] != "skip":
        raise ValueError("BCE + GDL requires unweighted BCE and the blueprint's empty-target skip policy.")
    return {**config, "gdl": {**GDL_SETTINGS, "smooth": float(smoothing)}}


def _with_loss_name(record, name):
    settings = record["settings"]
    return {**record, "settings": {**settings, "loss": {**settings["loss"], "name": name}}}


@contextmanager
def training_adapters(config):
    """Reuse the synchronous trainer and preserve its existing source hashes."""
    with weighted.training_adapters(config):
        write_json, save_checkpoint, load_checkpoint = trainer.write_json, trainer.save_checkpoint, trainer.load_checkpoint

        def write_run_config(path, payload):
            if path.name == "run_config.json":
                payload = _with_loss_name(payload, LOSS_NAME)
            return write_json(path, payload)

        def save_run_checkpoint(path, model, optimizer, progress):
            return save_checkpoint(path, model, optimizer, _with_loss_name(progress, LOSS_NAME))

        def load_run_checkpoint(path):
            state = load_checkpoint(path)
            if state["settings"]["loss"]["name"] != LOSS_NAME:
                raise ValueError("Resume requires a BCE + GDL checkpoint. Start a new run to change loss.")
            # The shared trainer constructs its historical loss name internally.
            # Its settings comparison still checks the saved GDL policy and code hashes.
            return _with_loss_name(state, BASELINE_LOSS_NAME)

        trainer.TRAINING_SOURCES += ("loss_gdl.py", "train_gdl.py")
        engine.bce_dice_loss = partial(bce_gdl_loss, smooth=config["gdl"]["smooth"])
        trainer.write_json = write_run_config
        trainer.save_checkpoint = save_run_checkpoint
        trainer.load_checkpoint = load_run_checkpoint
        try:
            yield
        finally:
            trainer.write_json, trainer.save_checkpoint, trainer.load_checkpoint = write_json, save_checkpoint, load_checkpoint


def run_training(project_root, config_path, run_dir, device, epochs=8, resume=False,
                 *, pretrained=None, medsam2_repo=None, batch_size=None, smoothing=SMOOTH):
    config = load_training_config(config_path, smoothing=smoothing)
    print(f"Loss: BCE + GDL | per-slice inverse-square weights | smooth={smoothing:g} | BCE only on empty lesion slices.",
          flush=True)
    with training_adapters(config):
        return trainer.run_training(project_root, config_path, run_dir, device, epochs, resume,
                                    pretrained, medsam2_repo, None, batch_size)


def check_batch(project_root, config_path, device, *, smoothing=SMOOTH, **options):
    """Use the shared full-batch optimizer check with the GDL objective."""
    config = load_training_config(config_path, smoothing=smoothing)
    previous = weighted.bce_dice_loss

    def check_loss(logits, target, valid_mask, *, empty_target_dice, lesion_weight):
        if lesion_weight != 1.0:
            raise ValueError("BCE + GDL requires unweighted BCE.")
        return bce_gdl_loss(logits, target, valid_mask, smooth=config["gdl"]["smooth"],
                            empty_target_dice=empty_target_dice)

    weighted.bce_dice_loss = check_loss
    try:
        report = weighted.check_batch(project_root, config_path, device, **options)
    finally:
        weighted.bce_dice_loss = previous
    report.update(loss_name=LOSS_NAME, gdl=config["gdl"], gdl_loss=report.pop("dice_loss"))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--config", type=Path, help="Default: configs/medsam2_dwi_shuffled.json")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--device", choices=("xpu", "cuda", "cpu", "auto"), default="auto")
    parser.add_argument("--batch-size", type=int, help="Override config size; resume must match.")
    parser.add_argument("--epochs", type=int, default=8, help="Maximum total epochs, including completed epochs.")
    parser.add_argument("--smoothing", type=int, choices=(0, 1), default=int(SMOOTH),
                        help="GDL smoothing in numerator and denominator (default 1).")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pretrained", type=Path)
    parser.add_argument("--medsam2-repo", type=Path)
    parser.add_argument("--check-batch", action="store_true", help="One real optimizer update; no experiment written.")
    args = parser.parse_args()
    if args.check_batch and (args.resume or args.run_dir is not None):
        parser.error("--check-batch does not use --resume or --run-dir")
    if not args.check_batch and args.run_dir is None:
        parser.error("training requires --run-dir")
    config = args.config or args.project_root / "configs/medsam2_dwi_shuffled.json"
    device = select_device(args.device)
    options = {"batch_size": args.batch_size, "pretrained": args.pretrained,
               "medsam2_repo": args.medsam2_repo, "smoothing": args.smoothing}
    if args.check_batch:
        print(json.dumps(check_batch(args.project_root, config, device, **options), indent=2, allow_nan=False), flush=True)
    else:
        run_training(args.project_root, config, args.run_dir, device, args.epochs, args.resume, **options)


if __name__ == "__main__":
    main()
