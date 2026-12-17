"""Opt-in CUDA BF16 training with external flash-attn; separate from FP32 runs."""

import argparse
from contextlib import contextmanager
from functools import partial
import importlib
from importlib.metadata import version as distribution_version
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dwi_segmentation.medsam2 import MedSAM2SliceModel


def runtime_settings(version):
    return {"name": "cuda_bf16_external_flash_v1", "precision": "bf16_autocast",
            "loss_precision": "float32", "attention": "external_flash_attn",
            "flash_attn_version": version}


def load_flash():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA PyTorch and an NVIDIA GPU are required. The XPU setup is unchanged.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This CUDA device does not report BF16 support.")
    try:
        package = importlib.import_module("flash_attn")
        function = package.flash_attn_func
    except (ImportError, AttributeError, OSError) as exc:
        raise RuntimeError("Cannot load flash-attn. Install a wheel matching Python/PyTorch/CUDA/GPU, "
                           "then run train_cuda.py --check. See docs/ติดตั้งสำหรับเทรนเครื่อง_CUDA.md.") from exc
    # Distribution version includes the installer's pinned source suffix.
    return function, distribution_version("flash-attn")


class FlashFunctions:
    """Proxy only the SAM transformer module's F, leaving PyTorch's global F intact."""

    def __init__(self, function):
        self.function = function
        self.calls = 0

    def __getattr__(self, name):
        return getattr(F, name)

    def scaled_dot_product_attention(self, q, k, v, attn_mask=None, dropout_p=0.0,
                                     is_causal=False, *, scale=None, enable_gqa=False):
        # The current automatic image-mode decoder uses unmasked, noncausal attention.
        if attn_mask is not None or is_causal or enable_gqa:
            raise ValueError("External Flash adapter supports only unmasked noncausal attention without GQA.")
        if any(x.ndim != 4 or x.dtype != torch.bfloat16 for x in (q, k, v)):
            raise ValueError("External Flash expects BF16 [batch, heads, tokens, channels] tensors.")
        if (q.shape[:2] != k.shape[:2] or k.shape != v.shape or q.shape[-1] != k.shape[-1]
                or q.device != k.device or k.device != v.device):
            raise ValueError("Incompatible attention shapes or devices.")
        # PyTorch SDPA uses B,H,L,D; flash_attn_func uses B,L,H,D.
        output = self.function(q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous(),
                               v.transpose(1, 2).contiguous(), dropout_p=dropout_p,
                               softmax_scale=scale, causal=False, deterministic=True)
        if output.shape != q.transpose(1, 2).shape:
            raise RuntimeError("External Flash returned an unexpected shape.")
        self.calls += 1
        if self.calls == 1:
            print("External flash-attn: called successfully (BF16).", flush=True)
        return output.transpose(1, 2).contiguous()


@contextmanager
def flash_bridge(proxy):
    transformer = importlib.import_module("sam2.modeling.sam.transformer")
    previous = transformer.F
    transformer.F = proxy
    try:
        yield
    finally:
        transformer.F = previous


class CudaMedSAM2SliceModel(MedSAM2SliceModel):
    def __init__(self, *args, cuda_training=None, **kwargs):
        function, version = load_flash()
        if cuda_training is not None and cuda_training != runtime_settings(version):
            raise ValueError("CUDA precision or flash-attn version differs from the saved run.")
        super().__init__(*args, **kwargs)
        self.flash_functions = FlashFunctions(function)

    def forward(self, image):
        if image.device.type != "cuda":
            raise ValueError("This checkpoint requires --device cuda for its recorded BF16/Flash runtime.")
        before = self.flash_functions.calls
        with torch.autocast("cuda", dtype=torch.bfloat16), flash_bridge(self.flash_functions):
            logits = super().forward(image)
        if self.flash_functions.calls == before:
            raise RuntimeError("The model did not call external flash-attn; refusing a silent fallback.")
        return logits.float()  # Existing BCE/Dice and source-grid evaluation stay in FP32.


def check_flash():
    function, version = load_flash()
    proxy = FlashFunctions(function)
    tensors = [torch.randn(2, 4, length, 64, device="cuda", dtype=torch.bfloat16,
                           requires_grad=True) for length in (8, 16, 16)]
    output = proxy.scaled_dot_product_attention(*tensors)
    with torch.no_grad(), torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        reference = F.scaled_dot_product_attention(*(x.float() for x in tensors))
    torch.testing.assert_close(output.float(), reference, rtol=.04, atol=.03)
    output.float().square().mean().backward()
    if not all(x.grad is not None and torch.isfinite(x.grad).all() for x in tensors):
        raise RuntimeError("External Flash backward returned missing or non-finite gradients.")
    print(f"PASS: flash-attn {version}, GPU {torch.cuda.get_device_name(0)}, forward/backward checked.")
    return runtime_settings(version)


def check_model(root, batch_size, repo=None, pretrained=None):
    """Synthetic mixed positive/empty batch; no data files, updates or checkpoints."""
    from dwi_segmentation.loss import bce_dice_loss

    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Batch size must be positive.")
    model = CudaMedSAM2SliceModel(
        pretrained=pretrained or root / "pretrained_ckpt/MedSAM2_2411.pt", repo=repo,
        spatial_preprocessing="letterbox_512_v1").to("cuda").train()
    image = torch.rand(batch_size, 1, 512, 512, device="cuda")
    target = torch.zeros_like(image)
    target[0, :, 200:240, 200:240] = 1
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    logits = model(image)
    loss, _, _ = bce_dice_loss(logits, target, empty_target_dice="skip")
    loss.backward()
    if not torch.isfinite(loss) or not all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in model.parameters() if p.requires_grad):
        raise RuntimeError("MedSAM2 BF16/Flash model check failed: invalid loss or gradients.")
    torch.cuda.synchronize()
    print(f"PASS: actual MedSAM2, shape={tuple(logits.shape)}, loss={float(loss.detach()):.6f}, "
          f"forward/backward={time.perf_counter()-started:.2f}s, "
          f"peak allocated={torch.cuda.max_memory_allocated()/2**30:.2f} GiB. "
          "Synthetic input only; zero optimizer updates; no checkpoint saved.")


def run_cuda_training(root, config, run_dir, epochs=1, resume=False, batch_size=16,
                      normalization=None, repo=None, pretrained=None):
    from dwi_segmentation import train as trainer

    runtime = check_flash()  # Fail before creating or writing any experiment files.
    if resume:
        from dwi_segmentation.utils import load_checkpoint
        saved = load_checkpoint(Path(run_dir) / "last.pt")
        if saved["settings"].get("cuda_training") != runtime:
            raise ValueError("Resume requires an existing CUDA BF16/Flash run with the same package version. "
                             "Use a new run directory for the earlier FP32 checkpoint.")
        del saved
    old_config, old_model, old_sources = (trainer.load_training_config, trainer.MedSAM2SliceModel,
                                         trainer.TRAINING_SOURCES)

    def cuda_config(path):
        return {**old_config(path), "cuda_training": runtime}

    # Reuse the unmodified trainer. Its strict settings/hash checks also cover this extension.
    trainer.load_training_config = cuda_config
    trainer.MedSAM2SliceModel = partial(CudaMedSAM2SliceModel, cuda_training=runtime)
    trainer.TRAINING_SOURCES = (*old_sources, "train_cuda.py", "model.py")
    try:
        return trainer.run_training(root, config, run_dir, torch.device("cuda"), epochs=epochs,
                                    resume=resume, pretrained=pretrained, medsam2_repo=repo,
                                    normalization=normalization, batch_size=batch_size)
    finally:
        trainer.load_training_config, trainer.MedSAM2SliceModel, trainer.TRAINING_SOURCES = (
            old_config, old_model, old_sources)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--normalization", choices=("none", "brain_mask_v1"))
    parser.add_argument("--medsam2-repo", type=Path)
    parser.add_argument("--pretrained", type=Path)
    parser.add_argument("--check", action="store_true", help="Check Flash plus actual model gradients; no training run.")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.check:
        check_flash()
        check_model(args.project_root, args.batch_size, args.medsam2_repo, args.pretrained)
    else:
        if args.run_dir is None:
            parser.error("--run-dir is required for training; choose a NEW directory for BF16/Flash.")
        run_cuda_training(args.project_root, args.config or args.project_root / "configs/medsam2_dwi.json",
                          args.run_dir, args.epochs, args.resume, args.batch_size,
                          args.normalization, args.medsam2_repo, args.pretrained)


if __name__ == "__main__":
    main()
