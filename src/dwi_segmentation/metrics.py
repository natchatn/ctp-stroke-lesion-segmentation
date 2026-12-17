"""Foreground IoU and Dice for aligned, unpadded binary masks."""

from dataclasses import dataclass, field
from numbers import Integral

import numpy as np


def binary_overlap_counts(prediction, reference):
    """Count TP, FP and FN in a 2D slice or 3D volume; inputs are NumPy arrays."""
    prediction = np.asarray(prediction)
    reference = np.asarray(reference)
    if prediction.shape != reference.shape or prediction.ndim not in (2, 3):
        raise ValueError("Expected matching 2D or 3D mask shapes.")
    if prediction.size == 0:
        raise ValueError("Masks must contain pixels or voxels.")
    for mask in (prediction, reference):
        if not np.isfinite(mask).all() or not ((mask == 0) | (mask == 1)).all():
            raise ValueError("Expected finite binary masks; threshold probabilities first.")

    predicted_lesion = prediction.astype(bool, copy=False)
    reference_lesion = reference.astype(bool, copy=False)
    true_positive = int(np.count_nonzero(predicted_lesion & reference_lesion))
    false_positive = int(np.count_nonzero(predicted_lesion)) - true_positive
    false_negative = int(np.count_nonzero(reference_lesion)) - true_positive
    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
    }


def foreground_scores(true_positive, false_positive, false_negative):
    """Compute overlap without smoothing; two empty masks receive score 1."""
    counts = (true_positive, false_positive, false_negative)
    if any(not isinstance(value, Integral) or isinstance(value, bool) or value < 0 for value in counts):
        raise ValueError("Overlap counts must be non-negative integers.")
    tp, fp, fn = map(int, counts)
    union = tp + fp + fn
    dice_denominator = 2 * tp + fp + fn
    return {
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "iou": tp / union if union else 1.0,
        "dice": 2 * tp / dice_denominator if dice_denominator else 1.0,
        "empty_reference": tp + fn == 0,
        "empty_prediction": tp + fp == 0,
    }


def foreground_overlap(prediction, reference):
    """Evaluate binary masks after unpadding on a matching spatial grid."""
    return foreground_scores(**binary_overlap_counts(prediction, reference))


@dataclass
class ForegroundOverlapAccumulator:
    """Use one instance per patient and update once per unpadded source slice."""

    true_positive: int = 0
    false_positive: int = 0
    false_negative: int = 0
    _updates: int = field(default=0, init=False, repr=False)

    def update(self, prediction, reference):
        counts = binary_overlap_counts(prediction, reference)
        self.true_positive += counts["true_positive"]
        self.false_positive += counts["false_positive"]
        self.false_negative += counts["false_negative"]
        self._updates += 1

    def compute(self):
        if self._updates == 0:
            raise ValueError("No masks have been evaluated for this patient.")
        # Sum voxel counts before calculating the patient's overlap scores.
        return foreground_scores(self.true_positive, self.false_positive, self.false_negative)


def _smoke_test():
    """Check hand-calculable masks without medical data or a model."""
    reference = np.array([[1, 1, 1, 1], [0, 0, 0, 0]], dtype=np.uint8)
    partial = np.array([[1, 1, 1, 0], [1, 0, 0, 0]], dtype=np.uint8)
    empty = np.zeros_like(reference)
    cases = [
        ("Perfect overlap", reference, reference, 1.0, 1.0),
        ("Partial overlap", partial, reference, 0.6, 0.75),
        ("Missed lesion", empty, reference, 0.0, 0.0),
        ("Both masks empty", empty, empty, 1.0, 1.0),
        ("Empty reference with FP", partial, empty, 0.0, 0.0),
    ]
    for name, prediction, target, expected_iou, expected_dice in cases:
        result = foreground_overlap(prediction, target)
        assert result["iou"] == expected_iou and result["dice"] == expected_dice
        print(f"{name}: TP={result['true_positive']}, FP={result['false_positive']}, "
              f"FN={result['false_negative']} | IoU={result['iou']:.6f}, Dice={result['dice']:.6f}")

    target_volume = np.zeros((4, 4, 3), dtype=np.uint8)
    prediction_volume = np.zeros_like(target_volume)
    target_volume[0, 0, 0] = prediction_volume[0, 0, 0] = 1
    target_volume[:2, :, 1] = 1
    accumulator = ForegroundOverlapAccumulator()
    slice_ious = []
    for z in range(target_volume.shape[2]):
        prediction, target = prediction_volume[:, :, z], target_volume[:, :, z]
        accumulator.update(prediction, target)
        slice_ious.append(foreground_overlap(prediction, target)["iou"])
    result = accumulator.compute()
    assert result == foreground_overlap(prediction_volume, target_volume)
    assert result["true_positive"] == 1 and result["false_negative"] == 8
    print(f"Patient counts: TP={result['true_positive']}, FP={result['false_positive']}, "
          f"FN={result['false_negative']}")
    print(f"Patient IoU={result['iou']:.6f}, Dice={result['dice']:.6f}")
    print(f"Mean slice IoU={np.mean(slice_ious):.6f} (a different aggregation)")
    print("Slice accumulation matches direct 3D calculation: passed")
    print("Metrics smoke check: passed (synthetic masks; no training)")


if __name__ == "__main__":
    _smoke_test()
