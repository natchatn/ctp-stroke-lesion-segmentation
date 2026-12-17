"""Automatic 2D DWI adaptation of the official medically pretrained MedSAM2.

Fine-tune the image encoder and segmentation decoder with an empty prompt.
Video memory, prompt encoder, quality/object heads and pointer projections stay
frozen. This is a slice model; it does not use 3D memory propagation.
"""

import hashlib
from pathlib import Path
import subprocess
import sys

import torch
from torch import nn
import torch.nn.functional as F

from dwi_segmentation.spatial import spatial_preprocessing_settings


UPSTREAM_COMMIT = "332f30d420f1d1b08e2a79b3ae6a602458808383"
MODEL_CONFIG = "configs/sam2.1_hiera_t512.yaml"
CHECKPOINT_SHA256 = "dcd946a4d934f553236866fc7e8af77f7e931430e9c044f4ac9d6a723630a870"


def _contiguous_spatial_input(module, args):
    """Materialize NCHW before convolution after upstream NHWC/token reshapes."""
    return (args[0].contiguous(), *args[1:])


def default_repo():
    return Path(__file__).resolve().parents[3] / "external_tools" / "MedSAM2"


def check_repository(repo):
    """Require the reviewed upstream version, without modifying its checkout."""
    repo = Path(repo).resolve()
    head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    changes = subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"], text=True,
    ).strip()
    if head != UPSTREAM_COMMIT or changes:
        raise ValueError(f"Use a clean official MedSAM2 checkout at {UPSTREAM_COMMIT}: {repo}")
    return repo


class MedSAM2SliceModel(nn.Module):
    """Receive normalized [B,1,H,W] DWI; return logits on the incoming grid."""

    def __init__(self, pretrained=None, repo=None, spatial_preprocessing=None):
        super().__init__()
        self.spatial_config = spatial_preprocessing_settings(spatial_preprocessing)
        repo = check_repository(repo or default_repo())
        sys.path.insert(0, str(repo))
        from sam2.build_sam import build_sam2
        import sam2

        if Path(sam2.__file__).resolve().parent != repo / "sam2":
            raise ValueError("A different SAM2 package was already imported; restart the Python process.")
        if pretrained is not None:
            with Path(pretrained).open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != CHECKPOINT_SHA256:
                raise ValueError("Expected the recorded official MedSAM2_2411.pt medical checkpoint.")
        self.sam = build_sam2(
            MODEL_CONFIG, ckpt_path=str(pretrained) if pretrained else None,
            device="cpu", apply_postprocessing=False,
        )
        self.sam.requires_grad_(False)
        self.sam.image_encoder.requires_grad_(True)
        self.sam.sam_mask_decoder.requires_grad_(True)
        # These predictions do not contribute to the binary segmentation loss.
        self.sam.sam_mask_decoder.iou_prediction_head.requires_grad_(False)
        self.sam.sam_mask_decoder.pred_obj_score_head.requires_grad_(False)
        for module in self.sam.modules():
            if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
                module.register_forward_pre_hook(_contiguous_spatial_input)
        self.register_buffer("pixel_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("pixel_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode=True):
        super().train(mode)
        # Frozen modules stay deterministic; only the two fine-tuned components train.
        self.sam.eval()
        self.sam.image_encoder.train(mode)
        self.sam.sam_mask_decoder.train(mode)
        return self

    def forward(self, image):
        if image.ndim != 4 or image.shape[0] < 1 or image.shape[1] != 1:
            raise ValueError("MedSAM2 DWI adaptation requires [B,1,H,W] input with B >= 1.")
        batch_size = image.shape[0]
        source_hw = image.shape[-2:]
        if self.spatial_config is not None:
            if source_hw != (512, 512):
                raise ValueError("Letterbox preprocessing must produce 512 x 512 before batching.")
            rgb = image.float()
        else:
            # Restore earlier checkpoints using their original square-resize adapter.
            rgb = F.interpolate(image.float(), size=(512, 512), mode="bilinear",
                                align_corners=False, antialias=True)
        rgb = rgb.expand(-1, 3, -1, -1)
        rgb = ((rgb - self.pixel_mean) / self.pixel_std).contiguous()
        backbone = self.sam.forward_image(rgb)
        _, features, _, sizes = self.sam._prepare_backbone_features(backbone)
        if self.sam.directly_add_no_mem_embed:
            features[-1] = features[-1] + self.sam.no_mem_embed
        maps = [f.permute(1, 2, 0).reshape(batch_size, -1, *hw).contiguous()
                for f, hw in zip(features, sizes)]
        with torch.no_grad():
            sparse, dense = self.sam.sam_prompt_encoder(points=None, boxes=None, masks=None)
            sparse = sparse.expand(batch_size, -1, -1)
            dense = dense.expand(batch_size, -1, -1, -1)
            position = self.sam.sam_prompt_encoder.get_dense_pe()
        logits, _, _, _ = self.sam.sam_mask_decoder(
            image_embeddings=maps[-1], image_pe=position,
            sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
            multimask_output=False, repeat_image=False, high_res_features=maps[:-1],
        )
        return F.interpolate(logits.float(), size=source_hw, mode="bilinear",
                             align_corners=False).contiguous()

    def parameter_counts(self):
        return {"total": sum(p.numel() for p in self.parameters()),
                "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad)}
