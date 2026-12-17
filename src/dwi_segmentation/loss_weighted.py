"""Opt-in lesion weighting for the existing, padding-aware BCE + soft Dice.

Only BCE terms whose target is one are reweighted. Dice, empty-target policy,
valid-pixel denominators and mean-per-image aggregation retain the baseline.
Keeping this in a separate module preserves the source hashes of earlier runs.
"""

import math

import torch
import torch.nn.functional as F

from dwi_segmentation.loss import bce_dice_loss as baseline_bce_dice_loss


def _lesion_weight(value):
    if (type(value) not in (int, float) or not math.isfinite(value)
            or not 1 <= value <= torch.finfo(torch.float32).max):
        raise ValueError("Lesion weight must be a finite number >= 1, representable in float32.")
    return float(value)


def class_weight_settings(policy=None):
    """No policy means baseline; disabled policies record an effective weight of 1."""
    if policy is None:
        return {"enabled": False, "lesion_weight": 1.0}
    if (not isinstance(policy, dict) or set(policy) != {"enabled", "lesion_weight"}
            or type(policy["enabled"]) is not bool):
        raise ValueError("class_weight requires enabled (boolean) and lesion_weight (number).")
    weight = _lesion_weight(policy["lesion_weight"])
    return {"enabled": policy["enabled"], "lesion_weight": weight if policy["enabled"] else 1.0}


def bce_dice_loss(logits, target, valid_mask=None, smooth=1.0, *,
                  empty_target_dice="include", lesion_weight=1.0):
    """Return total, weighted BCE and unchanged Dice; no sigmoid before this call.

    Weighted BCE = baseline BCE + (w - 1) * mean_valid(y * softplus(-logit)).
    This is BCEWithLogits(pos_weight=w), with the original per-image reduction.
    A weight of 1 delegates exactly, including the baseline gradient path.
    """
    weight = _lesion_weight(lesion_weight)
    total, bce, dice = baseline_bce_dice_loss(
        logits, target, valid_mask, smooth, empty_target_dice=empty_target_dice)
    if weight == 1.0:
        return total, bce, dice

    valid = torch.ones_like(logits, dtype=torch.float32) if valid_mask is None else valid_mask.float()
    positive_cost = F.softplus(-logits.float()) * target.float() * valid
    extra = (positive_cost.flatten(1).sum(1) / valid.flatten(1).sum(1)).mean()
    weighted_bce = bce + (weight - 1.0) * extra
    return weighted_bce + dice, weighted_bce, dice
