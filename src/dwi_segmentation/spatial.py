"""Versioned, reversible image geometry for fixed-size MedSAM2 batches."""

import numpy as np
import torch
import torch.nn.functional as F

from dwi_segmentation.utils import _integer_tuple, unpad_prediction


def spatial_preprocessing_settings(policy=None):
    if policy is None:
        return None
    settings = {
        "name": "letterbox_512_v1", "input_hw": [512, 512],
        "resize": "shrink_only_preserve_aspect_ratio",
        "image_interpolation": "bilinear_antialias_align_corners_false",
        "target_interpolation": "nearest-exact", "padding": "centered_zero",
        "order": "after_normalization_before_batch_collation",
        "loss_grid": "letterboxed_model_grid", "evaluation_grid": "original_source_grid",
    }
    if policy == settings["name"] or isinstance(policy, dict) and policy == settings:
        return settings
    raise ValueError("Unknown spatial preprocessing policy; expected letterbox_512_v1.")


def letterbox_geometry(source_hw):
    """Shrink only when necessary, then center the complete image in 512 x 512."""
    h, w = _integer_tuple(source_hw, 2)
    if min(h, w) <= 0:
        raise ValueError("Source dimensions must be positive.")
    scale = min(1.0, 512 / h, 512 / w)
    resized_h, resized_w = max(1, round(h * scale)), max(1, round(w * scale))
    top, left = (512 - resized_h) // 2, (512 - resized_w) // 2
    return {
        "source_hw": (h, w), "resized_hw": (resized_h, resized_w),
        "padded_hw": (512, 512), "resize_scale": scale,
        "padding": (left, 512 - resized_w - left, top, 512 - resized_h - top),
    }


def letterbox_pair(image_slice, reference_slice):
    """Keep image/label geometry aligned; labels remain binary, originals unchanged."""
    image_array = np.asarray(image_slice)
    reference_array = np.asarray(reference_slice)
    if (image_array.ndim != 2 or image_array.shape != reference_array.shape
            or not np.isfinite(image_array).all() or not np.isfinite(reference_array).all()
            or not ((image_array >= 0) & (image_array <= 1)).all()
            or not ((reference_array == 0) | (reference_array == 1)).all()):
        raise ValueError("Expected aligned normalized 2D DWI and a binary reference.")
    metadata = letterbox_geometry(image_array.shape)
    image = torch.from_numpy(np.array(image_array, dtype=np.float32, copy=True))[None, None]
    target = torch.from_numpy(np.array(reference_array, dtype=np.float32, copy=True))[None, None]
    if metadata["resized_hw"] != metadata["source_hw"]:
        image = F.interpolate(image, size=metadata["resized_hw"], mode="bilinear",
                              align_corners=False, antialias=True).clamp(0.0, 1.0)
        target = F.interpolate(target, size=metadata["resized_hw"], mode="nearest-exact")
    image = F.pad(image, metadata["padding"])[0]
    target = F.pad(target, metadata["padding"])[0]
    return image, target, metadata


def restore_source_grid(values, padding, source_hw, resized_hw=None):
    """Unpad float logits/images and resize back before thresholding or evaluation."""
    source_hw = _integer_tuple(source_hw, 2)
    resized_hw = source_hw if resized_hw is None else _integer_tuple(resized_hw, 2)
    cropped = unpad_prediction(values, padding, resized_hw)
    if resized_hw == source_hw:
        return cropped
    shape = cropped.shape
    restored = F.interpolate(cropped.float().reshape(-1, 1, *resized_hw), size=source_hw,
                             mode="bilinear", align_corners=False)
    return restored.reshape(*shape[:-2], *source_hw)
