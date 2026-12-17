"""Padding-aware BCE plus inverse-square Generalized Dice loss per slice."""

import math

import torch

from dwi_segmentation.loss import bce_dice_loss as baseline_bce_dice_loss


SMOOTH = 1.0


def bce_gdl_loss(logits, target, valid_mask=None, smooth=SMOOTH, *, empty_target_dice="skip"):
    """Return total, baseline BCE and GDL, averaged over the whole batch."""
    if empty_target_dice != "skip":
        raise ValueError("BCE + GDL requires the blueprint's skip policy for empty lesion targets.")
    if not math.isfinite(smooth) or smooth < 0:
        raise ValueError("GDL smoothing must be finite and nonnegative.")
    # Reuse the baseline BCE reduction, input checks and float32 conversion.
    bce = baseline_bce_dice_loss(logits, target, valid_mask, empty_target_dice="skip")[1]
    if valid_mask is None:
        valid_mask = torch.ones_like(target, dtype=torch.bool)
    lesion = (target == 1) & valid_mask
    background = (~lesion) & valid_mask
    axes = (1, 2, 3)
    lesion_count = lesion.sum(dim=axes, dtype=torch.float32)
    background_count = background.sum(dim=axes, dtype=torch.float32)

    # Divide the inverse-square weights by the lesion weight before adding
    # smoothing so +1 is in the same units as foreground Soft Dice. Omit an
    # absent background class and skip GDL altogether for empty lesion slices.
    background_weight = torch.where(
        background_count > 0, (lesion_count / background_count.clamp_min(1)).square(), 0.0,
    )
    lesion_probability = logits.float().sigmoid()
    background_probability = 1.0 - lesion_probability
    intersection = ((lesion_probability * lesion).sum(dim=axes)
                    + background_weight * (background_probability * background).sum(dim=axes))
    denominator = ((lesion_probability * valid_mask).sum(dim=axes) + lesion_count
                   + background_weight * ((background_probability * valid_mask).sum(dim=axes) + background_count))
    has_lesion = lesion_count > 0
    # Empty slices can have zero denominator when smoothing is disabled.
    safe_denominator = torch.where(has_lesion, denominator + smooth, 1.0)
    dice_loss = 1.0 - (2.0 * intersection + smooth) / safe_denominator
    gdl = torch.where(has_lesion, dice_loss, 0.0).mean()
    return bce + gdl, bce, gdl
