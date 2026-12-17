"""External attention layout, isolated runtime settings and resume checks."""

import contextlib
import importlib.util
import io
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dwi_segmentation import train as trainer, train_cuda as cuda
from dwi_segmentation.model import build_model
from dwi_segmentation.utils import load_checkpoint
import test_medsam2_training as fixtures


def reference_flash(q, k, v, **kwargs):
    assert kwargs["causal"] is False and kwargs["deterministic"] is True
    output = F.scaled_dot_product_attention(
        q.transpose(1, 2).float(), k.transpose(1, 2).float(), v.transpose(1, 2).float(),
        dropout_p=kwargs["dropout_p"], scale=kwargs["softmax_scale"])
    return output.transpose(1, 2).to(q.dtype)


class BridgeChecks(unittest.TestCase):
    def test_non_square_attention_preserves_layout_values_and_gradients(self):
        torch.manual_seed(42)
        q = torch.randn(2, 3, 5, 8, dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(2, 3, 7, 8, dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn(2, 3, 7, 8, dtype=torch.bfloat16, requires_grad=True)
        proxy = cuda.FlashFunctions(reference_flash)
        with contextlib.redirect_stdout(io.StringIO()):
            result = proxy.scaled_dot_product_attention(q, k, v, scale=.25)
        expected = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), scale=.25)
        self.assertEqual(tuple(result.shape), (2, 3, 5, 8))
        torch.testing.assert_close(result.float(), expected, rtol=.01, atol=.01)
        result.float().square().mean().backward()
        for tensor in (q, k, v):
            self.assertTrue(torch.isfinite(tensor.grad).all())
            self.assertGreater(int(torch.count_nonzero(tensor.grad)), 0)
        self.assertEqual(proxy.calls, 1)
        self.assertIs(proxy.relu, F.relu)

    def test_rejects_unimplemented_masks_causal_gqa_and_float32(self):
        proxy = cuda.FlashFunctions(lambda *args, **kwargs: self.fail("External kernel must not run."))
        q = torch.zeros(2, 3, 5, 8, dtype=torch.bfloat16)
        for kwargs in ({"attn_mask": torch.ones(5, 5)}, {"is_causal": True}, {"enable_gqa": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                proxy.scaled_dot_product_attention(q, q, q, **kwargs)
        with self.assertRaises(ValueError):
            proxy.scaled_dot_product_attention(q.float(), q.float(), q.float())

    def test_bridge_restores_module_on_failure_and_never_changes_global_torch(self):
        module = SimpleNamespace(F=F)
        proxy = cuda.FlashFunctions(reference_flash)
        original = F.scaled_dot_product_attention
        with patch.object(cuda.importlib, "import_module", return_value=module):
            with self.assertRaisesRegex(RuntimeError, "test failure"):
                with cuda.flash_bridge(proxy):
                    self.assertIs(module.F, proxy)
                    self.assertIs(F.scaled_dot_product_attention, original)
                    raise RuntimeError("test failure")
        self.assertIs(module.F, F)

    def test_environment_errors_are_explicit(self):
        with patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "NVIDIA"):
                cuda.load_flash()
        with patch.object(torch.cuda, "is_available", return_value=True), \
                patch.object(torch.cuda, "is_bf16_supported", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "BF16"):
                cuda.load_flash()

    def test_installed_distribution_source_suffix_is_recorded(self):
        package = SimpleNamespace(flash_attn_func=reference_flash, __version__="2.8.4")
        with patch.object(torch.cuda, "is_available", return_value=True), \
                patch.object(torch.cuda, "is_bf16_supported", return_value=True), \
                patch.object(cuda.importlib, "import_module", return_value=package), \
                patch.object(cuda, "distribution_version", return_value="2.8.4+ct98c1cee0ed59"):
            function, version = cuda.load_flash()
        self.assertIs(function, reference_flash)
        self.assertEqual(version, "2.8.4+ct98c1cee0ed59")

    def test_factory_chooses_recorded_runtime_and_keeps_legacy_branch(self):
        with patch.object(cuda, "CudaMedSAM2SliceModel", return_value="cuda-model") as constructor:
            settings = {"architecture": "MedSAM2SliceModel", "spatial_preprocessing": "letterbox_512_v1",
                        "cuda_training": cuda.runtime_settings("test-version")}
            self.assertEqual(build_model(settings), "cuda-model")
            self.assertEqual(constructor.call_args.kwargs["cuda_training"], settings["cuda_training"])
        with patch("dwi_segmentation.medsam2.MedSAM2SliceModel", return_value="legacy-model"):
            self.assertEqual(build_model({"architecture": "MedSAM2SliceModel"}), "legacy-model")

    def test_checkpoint_runtime_rejects_different_flash_version_before_building_model(self):
        with patch.object(cuda, "load_flash", return_value=(reference_flash, "new-version")):
            with self.assertRaisesRegex(ValueError, "version differs"):
                cuda.CudaMedSAM2SliceModel(cuda_training=cuda.runtime_settings("old-version"))


class CudaTrainerChecks(unittest.TestCase):
    def setUp(self):
        fixtures.TrainerChecks.setUp(self)

    def tearDown(self):
        fixtures.TrainerChecks.tearDown(self)

    def run_cuda(self, name, epochs, resume=False, version="test-version"):
        original_run = trainer.run_training

        def cpu_run(*args, **kwargs):
            arguments = list(args)
            arguments[3] = torch.device("cpu")
            return original_run(*arguments, **kwargs)

        before = (trainer.load_training_config, trainer.MedSAM2SliceModel, trainer.TRAINING_SOURCES)
        with patch.object(cuda, "check_flash", return_value=cuda.runtime_settings(version)), \
                patch.object(cuda, "CudaMedSAM2SliceModel", fixtures.TinyAdapter), \
                patch.object(trainer, "run_training", side_effect=cpu_run), \
                contextlib.redirect_stdout(io.StringIO()):
            cuda.run_cuda_training(self.root, self.config, self.root / name,
                                   epochs=epochs, resume=resume, batch_size=2, repo=self.repo)
        self.assertEqual(before, (trainer.load_training_config, trainer.MedSAM2SliceModel, trainer.TRAINING_SOURCES))
        return load_checkpoint(self.root / name / "last.pt")

    def test_runtime_recording_snapshots_and_resume_match_uninterrupted_training(self):
        full = self.run_cuda("cuda_full", 2)
        self.run_cuda("cuda_split", 1)
        resumed = self.run_cuda("cuda_split", 2, resume=True)
        self.assertEqual(resumed["settings"]["cuda_training"], cuda.runtime_settings("test-version"))
        self.assertIn("train_cuda.py", resumed["source_code_hashes"])
        self.assertIn("model.py", resumed["source_code_hashes"])
        self.assertTrue((self.root / "cuda_split/code_snapshot/train_cuda.py").is_file())
        fixtures.fixtures.assert_same(self, full["model_state"], resumed["model_state"])
        fixtures.fixtures.assert_same(self, full["optimizer_state"], resumed["optimizer_state"])
        for row in resumed["history"]:
            self.assertEqual(row["training"]["slices"], 4)
            self.assertEqual(row["training"]["optimizer_updates"], 2)

    def test_rejects_old_fp32_and_package_version_change_without_writing_checkpoint(self):
        fixtures.TrainerChecks.run_training(self, "fp32", 1)
        path = self.root / "fp32/last.pt"
        before = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "existing CUDA BF16/Flash"):
            self.run_cuda("fp32", 2, resume=True)
        self.assertEqual(before, path.read_bytes())
        self.run_cuda("cuda_run", 1)
        path = self.root / "cuda_run/last.pt"
        before = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "same package version"):
            self.run_cuda("cuda_run", 2, resume=True, version="changed-version")
        self.assertEqual(before, path.read_bytes())


@unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("flash_attn") is not None,
                     "CUDA GPU and working external flash-attn are required")
class ActualCudaChecks(unittest.TestCase):
    def test_external_kernel_and_actual_medsam_forward_backward(self):
        cuda.check_flash()
        cuda.check_model(Path(__file__).resolve().parents[1], batch_size=2)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()

