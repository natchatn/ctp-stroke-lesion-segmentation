"""Adjacent-slice DWI context for MedSAM2; one central-slice prediction per sample."""

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from dwi_segmentation.dataset import NativeDwiSliceDataset, normalize_dwi_slice
from dwi_segmentation.loss import make_valid_mask
from dwi_segmentation.medsam2 import MedSAM2SliceModel
from dwi_segmentation.spatial import spatial_preprocessing_settings


ARCHITECTURE = "MedSAM2ContextModel"
MODE = "automatic_25d_empty_prompt_no_video_memory"
INPUT_TRANSFORM = "baseline_positive_dwi_p1_p99_then_letterbox512_adjacent_slices_imagenet_mean_std"


def context_settings(policy=None):
    settings = {
        "name": "adjacent_slices_3_v1", "channels": 3, "slice_offsets": [-1, 0, 1],
        "center_channel": 1, "boundary": "repeat_edge",
        "neighbor_source": "full_same_patient_ras_volume", "axis": "RAS_S",
        "normalization": "same_per_volume_limits_for_all_channels",
        "target": "central_slice_only", "memory_propagation": False,
    }
    if policy is None or policy == settings["name"] or isinstance(policy, dict) and policy == settings:
        return settings
    raise ValueError("Expected the recorded adjacent_slices_3_v1 context policy.")


def center_image(image):
    """A [B,1,H,W] view for visualization and the central-image loss mask."""
    if image.ndim != 4 or image.shape[1] not in (1, 3):
        raise ValueError("Expected one-channel 2D or three-channel 2.5D images.")
    channel = 1 if image.shape[1] == 3 else 0
    return image[:, channel:channel + 1]


def make_center_valid_mask(image, padding):
    return make_valid_mask(center_image(image), padding)


class MedSAM2ContextDataset(NativeDwiSliceDataset):
    """Frozen central indices/labels plus actual RAS neighbors from the same volume.

    Neighbors are not taken from the selected training-index list: a gap in that
    list must never turn z-1 into a more distant slice. Neighbor masks are unused.
    """

    def __init__(self, project_root, split="train", cache_size=1, *, context_input=None, **kwargs):
        self.context_config = context_settings(context_input)
        kwargs.setdefault("spatial", "letterbox_512_v1")
        if spatial_preprocessing_settings(kwargs["spatial"]) is None:
            raise ValueError("The context comparison requires letterbox_512_v1.")
        for name in ("augmentation", "contrast", "normalization"):
            if kwargs.get(name) not in (None, "none"):
                raise ValueError("The context comparison uses baseline normalization and no augmentation/contrast.")
        super().__init__(project_root, split=split, cache_size=cache_size, **kwargs)
        self.ras_slice_steps_mm = {}
        for subject in self.subjects:
            plan = self.plans[subject]
            affine = nib.load(self.pairs[subject][0]).affine
            ras_affine = affine @ nib.orientations.inv_ornt_aff(plan["transform"], plan["native_shape"])
            step = float(np.linalg.norm(ras_affine[:3, 2]))
            if not np.isfinite(step) or step <= 0:
                raise ValueError(f"Invalid RAS slice-grid spacing: {subject}")
            self.ras_slice_steps_mm[subject] = step

    def context_slice_ids(self, subject, z):
        count = self.plans[subject]["reoriented_shape"][2]
        if not 0 <= z < count:
            raise ValueError("Central slice is outside the same-patient volume.")
        return (max(0, z - 1), z, min(count - 1, z + 1))

    def __getitem__(self, index):
        item = super().__getitem__(index)
        subject, z = item["subject"], item["slice_id"]
        dwi, _, limits = self._get_volume(subject)
        ids = self.context_slice_ids(subject, z)
        resized_hw = tuple(item["resized_hw"].tolist())
        padding = tuple(item["padding"].tolist())
        channels = []
        for neighbor in ids:
            if neighbor == z:
                channels.append(item["image"])
                continue
            normalized = normalize_dwi_slice(dwi[:, :, neighbor].T, limits)
            image = torch.from_numpy(np.array(normalized, dtype=np.float32, copy=True))[None, None]
            if tuple(image.shape[-2:]) != resized_hw:
                image = F.interpolate(image, size=resized_hw, mode="bilinear", align_corners=False,
                                      antialias=True).clamp(0.0, 1.0)
            channels.append(F.pad(image, padding)[0])
        item["image"] = torch.cat(channels, dim=0).contiguous()
        item["context_slice_ids"] = torch.tensor(ids, dtype=torch.int64)
        item["context_offsets_mm"] = torch.tensor(
            [(neighbor - z) * self.ras_slice_steps_mm[subject] for neighbor in ids], dtype=torch.float32)
        # The target, padding, selected central index and original reference stay
        # exactly as produced by the baseline Dataset.
        return item


class MedSAM2ContextModel(MedSAM2SliceModel):
    """Use existing RGB encoder weights for previous/central/next DWI channels."""

    def __init__(self, pretrained=None, repo=None, spatial_preprocessing="letterbox_512_v1", context_input=None):
        self.context_config = context_settings(context_input)
        if spatial_preprocessing_settings(spatial_preprocessing) is None:
            raise ValueError("The context comparison requires letterbox_512_v1.")
        super().__init__(pretrained=pretrained, repo=repo, spatial_preprocessing=spatial_preprocessing)

    def forward(self, image):
        if image.ndim != 4 or image.shape[0] < 1 or tuple(image.shape[1:]) != (3, 512, 512):
            raise ValueError("MedSAM2 context requires [B,3,512,512] ordered previous/central/next.")
        batch_size = image.shape[0]
        rgb = ((image.float() - self.pixel_mean) / self.pixel_std).contiguous()
        # Keep the reviewed 2D decoder/empty-prompt path and trainable parameters
        # identical. Only the three image channels differ from MedSAM2SliceModel.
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
        return F.interpolate(logits.float(), size=(512, 512), mode="bilinear", align_corners=False).contiguous()


def dataset_for_settings(project_root, settings, *, split="validation", cache_size=1):
    options = {
        "split": split, "cache_size": cache_size, "spatial": settings.get("spatial_preprocessing"),
        "normalization": settings.get("dwi_normalization"),
        "normalization_cohort": settings.get("normalization_cohort_sha256"),
        "contrast": settings.get("contrast_preprocessing"),
    }
    if settings["architecture"] == ARCHITECTURE:
        return MedSAM2ContextDataset(project_root, context_input=settings["context_input"], **options)
    return NativeDwiSliceDataset(project_root, **options)


def build_model_for_settings(settings):
    """Viewer dispatch without changing the hashed baseline model factory."""
    if settings["architecture"] == ARCHITECTURE:
        return MedSAM2ContextModel(spatial_preprocessing=settings["spatial_preprocessing"],
                                   context_input=settings["context_input"])
    from dwi_segmentation.model import build_model
    return build_model(settings)
