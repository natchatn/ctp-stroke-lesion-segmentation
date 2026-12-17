"""Exercise the GDL entry point through both trainers and their resume guards."""

from contextlib import redirect_stdout
import io
import json
import unittest
from unittest.mock import patch

import torch

import test_swin_batched as fixtures
from dwi_segmentation import engine, train_unet_gdl as gdl
from dwi_segmentation.loss_gdl import bce_gdl_loss
from dwi_segmentation.utils import load_checkpoint


class TinyUNet(fixtures.TinySwin):
    @property
    def head(self):
        return self.output


class TrainerChecks(unittest.TestCase):
    setUp = fixtures.TrainerChecks.setUp
    tearDown = fixtures.TrainerChecks.tearDown

    def model_setup(self, model):
        base, filename = gdl.TRAINERS[model]
        if model == "swin":
            return base, self.config, fixtures.TinySwin, {"pretrained": self.pretrained}
        return base, fixtures.PROJECT / "configs" / filename, TinyUNet, {}

    def run_model(self, model, name, epochs=1, *, resume=False, use_gdl=True):
        base, config, build_model, options = self.model_setup(model)
        run_dir = self.root / name
        args = (self.root, config, run_dir, torch.device("cpu"))
        with patch.object(base, "build_model", build_model), redirect_stdout(io.StringIO()) as output:
            if use_gdl:
                gdl.run_training(model, *args, epochs=epochs, resume=resume, **options)
            else:
                base.run_training(*args, epochs=epochs, resume=resume, **options)
        return load_checkpoint(run_dir / "last.pt"), output.getvalue()

    def test_both_trainers_use_gdl_in_training_and_validation_and_resume(self):
        original_loss = engine.bce_dice_loss
        for model, (base, _) in gdl.TRAINERS.items():
            with self.subTest(model=model):
                observed = []

                def observe(*args, **kwargs):
                    observed.append((torch.is_grad_enabled(), kwargs["smooth"]))
                    return bce_gdl_loss(*args, **kwargs)

                original_json = base.json
                with patch.object(gdl, "bce_gdl_loss", side_effect=observe):
                    state, output = self.run_model(model, model)
                self.assertEqual(observed, [(True, 1.)] * 3 + [(False, 1.)] * 2)
                self.assertIn(gdl.GDL_LABEL, output)
                self.assertNotIn("unweighted BCE + soft Dice", output)
                settings = state["settings"]
                self.assertEqual(settings["loss"]["name"], "BCE_plus_GDL")
                self.assertEqual(settings["gdl"], gdl.GDL_POLICY)
                self.assertEqual(settings["batch_size"], 16)
                self.assertIn("train_unet_gdl.py", state["source_code_hashes"])
                self.assertIn("loss_gdl.py", state["source_code_hashes"])
                record = json.loads((self.root / model / "run_config.json").read_text())
                self.assertEqual(record["settings"], settings)
                best = load_checkpoint(self.root / model / "best.pt")
                self.assertEqual(best["settings"], settings)
                resumed, _ = self.run_model(model, model, 2, resume=True)
                self.assertEqual([row["epoch"] for row in resumed["history"]], [1, 2])
                self.assertEqual(resumed["settings"], settings)
                self.assertIs(engine.bce_dice_loss, original_loss)
                self.assertIs(base.json, original_json)

    def test_cannot_resume_soft_dice_as_gdl(self):
        for model in gdl.TRAINERS:
            with self.subTest(model=model):
                name = model + "_baseline"
                self.run_model(model, name, use_gdl=False)
                checkpoint = self.root / name / "last.pt"
                before = checkpoint.read_bytes()
                with self.assertRaisesRegex(ValueError, "Resume requires a BCE \\+ GDL run"):
                    self.run_model(model, name, 2, resume=True)
                self.assertEqual(checkpoint.read_bytes(), before)
                resumed, _ = self.run_model(model, name, 2, resume=True, use_gdl=False)
                self.assertEqual(resumed["settings"]["loss"]["name"], "BCE_plus_soft_Dice")

    def test_check_batch_reports_gdl_for_both_models(self):
        for model in gdl.TRAINERS:
            with self.subTest(model=model):
                base, config, build_model, options = self.model_setup(model)
                with (patch.object(base, "build_model", build_model), redirect_stdout(io.StringIO()),
                      patch.object(gdl, "bce_gdl_loss", wraps=bce_gdl_loss) as loss):
                    report = gdl.check_batch(model, self.root, config, torch.device("cpu"), **options)
                self.assertEqual(report["status"], "PASS")
                self.assertEqual(report["input_shape"], [16, 1, 512, 512])
                self.assertEqual(report["gdl"], gdl.GDL_POLICY)
                self.assertIn("gdl_loss", report)
                self.assertFalse(report["experiment_files_written"])
                self.assertEqual(loss.call_args.kwargs["smooth"], 1.)


if __name__ == "__main__":
    unittest.main()
