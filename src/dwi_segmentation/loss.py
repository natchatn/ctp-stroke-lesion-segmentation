"""Mean per-image BCE plus soft Dice, excluding padding for any batch size."""

import math

import torch
import torch.nn.functional as F


def make_valid_mask(tensor, padding):
    """Mark source pixels in [B, 1, H, W]; padding is [B, 4] in L/R/T/B order."""
    if tensor.ndim != 4 or tensor.shape[1] != 1:
        raise ValueError("Expected a [B, 1, H, W] tensor.")
    padding = torch.as_tensor(padding)
    integer_types = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
    if padding.dtype not in integer_types or tuple(padding.shape) != (tensor.shape[0], 4):
        raise ValueError("Expected integer padding metadata with shape [B, 4].")
    valid = torch.zeros_like(tensor, dtype=torch.bool)
    height, width = tensor.shape[-2:]
    for index, (left, right, top, bottom) in enumerate(padding.tolist()):
        if min(left, right, top, bottom) < 0 or left + right >= width or top + bottom >= height:
            raise ValueError("Padding leaves no source pixels or contains negative values.")
        valid[index, :, top:height-bottom, left:width-right] = True
    return valid


def bce_dice_loss(logits, target, valid_mask=None, smooth=1.0, *, empty_target_dice="include"):
    """Return total, BCE and soft-Dice loss; logits must not be sigmoid outputs."""
    if logits.shape != target.shape or logits.ndim != 4 or logits.shape[1] != 1:
        raise ValueError("Expected matching [B, 1, H, W] logits and targets.")
    if logits.device != target.device or not torch.is_floating_point(logits):
        raise ValueError("Logits must be floating point and share the target device.")
    if not torch.isfinite(logits).all() or not torch.isfinite(target).all():
        raise ValueError("Logits and targets must be finite.")
    if not ((target == 0) | (target == 1)).all():
        raise ValueError("Target must be a binary follow-up infarct mask.")
    if not math.isfinite(smooth) or smooth <= 0:
        raise ValueError("Soft-Dice smoothing must be finite and positive.")
    if empty_target_dice not in ("include", "skip"):
        raise ValueError("Empty-target Dice policy must be include or skip.")
    if valid_mask is None:
        valid_mask = torch.ones_like(logits, dtype=torch.bool)
    if valid_mask.shape != logits.shape or valid_mask.device != logits.device or valid_mask.dtype != torch.bool:
        raise ValueError("Valid mask must be boolean and match logits shape/device.")
    if not valid_mask.flatten(1).any(dim=1).all():
        raise ValueError("Every image must contain source pixels.")

    # Calculate in float32 while preserving the gradient path to logits.
    logits = logits.float()
    target = target.float()
    weights = valid_mask.float()
    pixel_bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    bce = ((pixel_bce * weights).flatten(1).sum(1) / weights.flatten(1).sum(1)).mean()

    # Use continuous probabilities for differentiable overlap during training.
    probability = torch.sigmoid(logits)
    intersection = (probability * target * weights).flatten(1).sum(1)
    target_sum = (target * weights).flatten(1).sum(1)
    denominator = (probability * weights).flatten(1).sum(1) + target_sum
    soft_dice = (2 * intersection + smooth) / (denominator + smooth)
    dice_loss = 1.0 - soft_dice
    # Empty slices still contribute BCE; their Dice contribution alone is zero.
    if empty_target_dice == "skip":
        dice_loss = torch.where(target_sum > 0, dice_loss, torch.zeros_like(dice_loss))
    dice_loss = dice_loss.mean()
    return bce + dice_loss, bce, dice_loss


def _smoke_test():
    """Check loss behavior and gradients using synthetic logits only."""
    target = torch.zeros(1, 1, 4, 4)
    target[:, :, 1:3, 1:3] = 1
    correct = torch.where(target == 1, 6.0, -6.0)
    cases = [("Correct prediction", correct), ("Uncertain prediction", torch.zeros_like(target)),
             ("Wrong prediction", -correct)]
    totals = []
    for name, logits in cases:
        total, bce, dice_loss = bce_dice_loss(logits, target)
        totals.append(float(total))
        print(f"{name}: BCE={float(bce):.6f}, soft-Dice loss={float(dice_loss):.6f}, "
              f"total={float(total):.6f}")
    assert totals[0] < totals[1] < totals[2]

    logits = F.pad(torch.zeros_like(target), (1, 1, 1, 1), value=40.0).requires_grad_()
    padded_target = F.pad(target, (1, 1, 1, 1))
    valid = make_valid_mask(logits, torch.tensor([[1, 1, 1, 1]]))
    padded_loss, _, _ = bce_dice_loss(logits, padded_target, valid)
    unpadded_loss, _, _ = bce_dice_loss(torch.zeros_like(target), target)
    torch.testing.assert_close(padded_loss, unpadded_loss, rtol=0, atol=1e-6)
    padded_loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert int(torch.count_nonzero(logits.grad[~valid])) == 0
    assert (logits.grad[valid & (padded_target == 1)] < 0).all()
    assert (logits.grad[valid & (padded_target == 0)] > 0).all()
    print("Padding exclusion check: passed")
    print("Gradient check: passed (source pixels only)")

    empty_target = torch.zeros_like(target)
    empty_loss, _, _ = bce_dice_loss(torch.full_like(target, -6.0), empty_target)
    assert torch.isfinite(empty_loss)
    print("Empty-target check: passed")
    print("Loss smoke check: passed (CPU; synthetic logits; no model training)")


if __name__ == "__main__":
    _smoke_test()
