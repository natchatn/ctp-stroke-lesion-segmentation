"""Shared source-grid training and patient-volume validation loops."""

import time
from itertools import groupby

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from dwi_segmentation.loss import bce_dice_loss, make_valid_mask
from dwi_segmentation.metrics import ForegroundOverlapAccumulator, foreground_overlap
from dwi_segmentation.spatial import restore_source_grid
from dwi_segmentation.utils import synchronize_device, unpad_prediction, restore_native_prediction


TRAINING_DATA_ORDER = "patient_then_slice"
TRAINING_BATCHING = "within_patient_keep_last"


class PatientBatchSampler:
    """Batch consecutive selected slices of one patient, retaining every final batch."""

    def __init__(self, dataset, batch_size):
        self.batches = []
        for _, group in groupby(enumerate(dataset.slice_index), key=lambda row: row[1][0]):
            indices = [index for index, _ in group]
            self.batches.extend(indices[start:start + batch_size]
                                for start in range(0, len(indices), batch_size))

    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)


def make_training_loader(dataset, sampler=None, *, batch_size=1):
    """Use recorded patient/slice order unless an existing caller supplies a sampler."""
    if dataset.split != "train":
        raise ValueError("The training loader requires the training split.")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Batch size must be a positive integer.")
    if sampler is None:
        subject_order = {subject: index for index, subject in enumerate(dataset.subjects)}
        if not subject_order or len(subject_order) != len(dataset.subjects):
            raise RuntimeError("Training requires unique, non-empty patient IDs.")
        previous_key, visited = None, set()
        for subject, z in dataset.slice_index:
            if subject not in subject_order or type(z) is not int or z < 0:
                raise RuntimeError("Invalid patient or slice ID in the training index.")
            key = (subject_order[subject], z)
            if previous_key is not None and key <= previous_key:
                raise RuntimeError("Training slices must follow recorded patient order with increasing slice IDs.")
            previous_key = key
            visited.add(subject)
        if visited != set(subject_order) or len(dataset.slice_index) != len(dataset):
            raise RuntimeError("The training index must contain selected slices for every training patient.")
    if sampler is None and batch_size > 1:
        return DataLoader(dataset, batch_sampler=PatientBatchSampler(dataset, batch_size),
                          num_workers=0, pin_memory=False)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, sampler=sampler,
                      num_workers=0, pin_memory=False)


def train_one_epoch(model, optimizer, dataset, sampler, device, epoch, log_every=100,
                    empty_target_dice="include", *, seed=42, batch_size=1):
    """Use every selected training slice once; average loss over slices."""
    if sampler is not None:
        sampler.set_epoch(epoch - 1)
        seed = sampler.seed
    dataset.set_augmentation_epoch(epoch - 1, seed)
    loader = make_training_loader(dataset, sampler=sampler, batch_size=batch_size)
    model.train()
    totals = np.zeros(3, dtype=np.float64)
    visited = set()
    seen_slices = set()
    previous_subject = None
    slices, lost_targets, step = 0, 0, 0
    synchronize_device(device)
    started = time.perf_counter()
    print(f"\nTraining epoch {epoch}: {len(loader)} updates", flush=True)
    for step, batch in enumerate(loader, start=1):
        subjects = list(batch["subject"])
        current_batch_size = len(subjects)
        if sampler is None and len(set(subjects)) != 1:
            raise RuntimeError("A sequential training batch contains more than one patient.")
        for offset, subject in enumerate(subjects):
            if subject not in dataset.subjects:
                raise RuntimeError("Training patient is outside the recorded split.")
            key = (subject, int(batch["slice_id"][offset]))
            index = slices + offset
            if sampler is None and (index >= len(dataset.slice_index) or key != dataset.slice_index[index]):
                raise RuntimeError("Training batch order differs from the recorded patient/slice index.")
            if key in seen_slices:
                raise RuntimeError("A selected training slice was used twice in this epoch.")
            seen_slices.add(key)
            if subject != previous_subject:
                if getattr(sampler, "patient_window", 1) == 1 and subject in visited:
                    raise RuntimeError("Patient blocks are not contiguous.")
                previous_subject = subject
            if subject not in visited:
                visited.add(subject)
                print(f"  Patient {len(visited)}/{len(dataset.subjects)}: {subject}", flush=True)
        image, target = batch["image"].to(device), batch["target"].to(device)
        valid = make_valid_mask(image, batch["padding"])
        optimizer.zero_grad(set_to_none=True)
        logits = model(image)
        loss, bce, dice_loss = bce_dice_loss(logits, target, valid,
                                           empty_target_dice=empty_target_dice)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss at {subject}, slice {int(batch['slice_id'][0])}.")
        loss.backward()
        if step == 1 or step % log_every == 0:
            for name, parameter in model.named_parameters():
                if parameter.requires_grad and (parameter.grad is None or not torch.isfinite(parameter.grad).all()):
                    raise RuntimeError(f"Missing or non-finite gradient: {name}")
        optimizer.step()
        slices += current_batch_size
        if "target_lost_after_resize" in batch:
            lost_targets += int(batch["target_lost_after_resize"].sum())
        totals += np.array([float(loss.detach()), float(bce.detach()), float(dice_loss.detach())]) * current_batch_size
        if step == 1 or step % log_every == 0 or step == len(loader):
            print(f"  Update {step}/{len(loader)} | slices={slices}/{len(dataset)} | mean loss={totals[0]/slices:.6f} | "
                  f"elapsed={time.perf_counter()-started:.1f}s", flush=True)
    synchronize_device(device)
    if (visited != set(dataset.subjects) or slices != len(dataset) or step != len(loader)
            or seen_slices != set(dataset.slice_index)):
        raise RuntimeError("The epoch did not cover the selected training index.")
    if not all(torch.isfinite(parameter).all() for parameter in model.parameters()):
        raise RuntimeError("Non-finite parameters at the end of the epoch.")
    optimizer.zero_grad(set_to_none=True)
    dataset.volume_cache.clear()
    return {
        "mean_loss": float(totals[0]/slices), "mean_bce": float(totals[1]/slices),
        "mean_dice_loss": float(totals[2]/slices), "optimizer_updates": step,
        "slices": slices, "batch_size": batch_size, "target_lost_after_resize_slices": lost_targets,
        "subjects": len(visited), "elapsed_seconds": time.perf_counter()-started,
    }


@torch.inference_mode()
def validate_patients(model, dataset, device, empty_target_dice="include", *, batch_size=1):
    """Predict every validation slice, restore source axes and score each patient."""
    if dataset.split != "validation":
        raise ValueError("This function is reserved for the validation split.")
    expected_keys = [
        (subject, z) for subject in dataset.subjects
        for z in range(dataset.plans[subject]["reoriented_shape"][2])
    ]
    if dataset.slice_index != expected_keys:
        raise RuntimeError("Validation must contain all source slices in recorded order.")
    model.eval()
    indices_by_subject = {subject: [] for subject in dataset.subjects}
    for index, (subject, _) in enumerate(dataset.slice_index):
        indices_by_subject[subject].append(index)
    started = time.perf_counter()
    rows, total_loss, slices = [], 0.0, 0
    for patient_number, subject in enumerate(dataset.subjects, start=1):
        _, ras_reference, _ = dataset._get_volume(subject)
        prediction_volume = np.zeros(ras_reference.shape, dtype=np.uint8)
        seen = np.zeros(ras_reference.shape[2], dtype=bool)
        accumulator = ForegroundOverlapAccumulator()
        loader = DataLoader(Subset(dataset, indices_by_subject[subject]), batch_size=batch_size,
                            shuffle=False, num_workers=0, pin_memory=False)
        patient_loss = 0.0
        print(f"  Validation patient {patient_number}/{len(dataset.subjects)}: {subject}", flush=True)
        for batch in loader:
            image, target = batch["image"].to(device), batch["target"].to(device)
            logits = model(image)
            loss, _, _ = bce_dice_loss(logits, target, make_valid_mask(image, batch["padding"]),
                                     empty_target_dice=empty_target_dice)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite validation loss at {subject}.")
            patient_loss += float(loss) * image.shape[0]
            for index in range(image.shape[0]):
                z = int(batch["slice_id"][index])
                if batch["subject"][index] != subject or seen[z]:
                    raise RuntimeError("A validation batch contains a wrong patient or a repeated slice.")
                padding, hw = batch["padding"][index], batch["source_hw"][index]
                resized_hw = batch.get("resized_hw", batch["source_hw"])[index]
                source_logits = restore_source_grid(logits[index, 0], padding, hw, resized_hw)
                predicted_array = (torch.sigmoid(source_logits) >= dataset.config[
                    "prediction_probability_threshold"]).cpu().numpy().astype(np.uint8)
                # Score against the untouched source reference, never an inverse-resized target.
                reference_array = ras_reference[:, :, z].T
                if getattr(dataset, "spatial_config", None) is None:
                    source_target = unpad_prediction(batch["target"][index, 0], padding, hw).numpy()
                    if not np.array_equal(source_target, reference_array):
                        raise RuntimeError("Validation target is not aligned with the recorded RAS reference.")
                if predicted_array.shape != reference_array.shape:
                    raise RuntimeError("Validation prediction was not restored to the source grid.")
                prediction_volume[:, :, z] = predicted_array.T
                accumulator.update(predicted_array, reference_array)
                seen[z] = True
        if not seen.all():
            raise RuntimeError("A validation source slice is missing.")
        plan = dataset.plans[subject]
        native_prediction = restore_native_prediction(
            prediction_volume, plan["inverse_transform"], plan["native_shape"])
        native_reference = restore_native_prediction(
            ras_reference, plan["inverse_transform"], plan["native_shape"])
        scores = foreground_overlap(native_prediction, native_reference)
        if scores != accumulator.compute():
            raise RuntimeError("Source-volume scores disagree with slice accumulation.")
        count = int(seen.sum())
        rows.append({"subject": subject, "slices": count, "source_shape": list(plan["native_shape"]),
                     "mean_loss": patient_loss/count, **scores})
        total_loss += patient_loss
        slices += count
        print(f"    IoU={scores['iou']:.6f} | Dice={scores['dice']:.6f}", flush=True)
    dataset.volume_cache.clear()
    synchronize_device(device)
    return {
        "mean_patient_iou": float(np.mean([row["iou"] for row in rows])),
        "mean_patient_dice": float(np.mean([row["dice"] for row in rows])),
        "mean_slice_loss": total_loss/slices, "subjects": len(rows), "slices": slices,
        "empty_reference_subjects": [row["subject"] for row in rows if row["empty_reference"]],
        "elapsed_seconds": time.perf_counter()-started, "patients": rows,
    }
