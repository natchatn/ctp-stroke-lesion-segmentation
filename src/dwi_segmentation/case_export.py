"""Write the cached paired CTP viewer result and its report as one local export."""

from pathlib import Path
import re
from tempfile import TemporaryDirectory
from uuid import uuid4

import nibabel as nib
import numpy as np

from dwi_segmentation.metrics import foreground_overlap
from dwi_segmentation.utils import restore_native_prediction, write_json


MASK_NAME = "prediction.nii.gz"
REPORT_NAME = "case_report.json"


def _score_scope(prediction, reference, unavailable, processed, slices, definition):
    scope = {"definition": definition, "slice_count": len(slices), "ras_slice_indices": slices}
    if reference is None:
        return {**scope, "available": False, "reason": unavailable}
    if not slices:
        return {**scope, "available": False, "reason": "No slices in this scope."}
    if not processed[slices].all():
        return {**scope, "available": False, "reason": "Some slices in this scope were not processed."}
    return {**scope, "available": True, **foreground_overlap(prediction[:, :, slices], reference[:, :, slices])}


def export_paired_case(output_root, case):
    """Export one case from memory. Publish the directory only after both writes succeed."""
    subject = case["subject"]
    if re.fullmatch(r"sub-stroke[0-9]+", subject) is None:
        raise ValueError("Expected a de-identified ISLES subject ID.")
    plan, source = case["source_plan"], case["source_cbv"]
    prediction, processed = case["prediction"], case["processed"]
    if (prediction.shape != plan["reoriented_shape"] or prediction.dtype != np.uint8
            or prediction.max() > 1 or processed.shape != (prediction.shape[2],)
            or processed.dtype != bool or not processed.any()):
        raise ValueError("Cached prediction or processed slice coverage is invalid.")
    lesion = prediction.any(axis=(0, 1))
    if (lesion & ~processed).any():
        raise ValueError("The mask contains predictions on slices marked unprocessed.")
    native = restore_native_prediction(prediction, plan["inverse_transform"], plan["native_shape"])
    native_affine = plan["reoriented_affine"] @ nib.orientations.inv_ornt_aff(
        plan["inverse_transform"], prediction.shape)
    if native.shape != source.shape or not np.allclose(native_affine, source.affine, rtol=0, atol=1e-5):
        raise ValueError("Prediction could not be restored to the source CBV shape and affine.")

    # Use a fresh header, preserving the grid and spatial unit without source annotations or scaling.
    image_type = nib.Nifti2Image if isinstance(source, nib.Nifti2Image) else nib.Nifti1Image
    image = image_type(native, source.affine)
    image.set_data_dtype(np.uint8)
    image.set_sform(source.affine, code=int(source.header["sform_code"]) or 2)
    image.header.set_xyzt_units(xyz=source.header.get_xyzt_units()[0])

    full = list(range(prediction.shape[2]))
    shared = case["shared_slices"]
    if shared != sorted(set(shared)) or any(z not in range(len(full)) for z in shared):
        raise ValueError("Cached shared coverage is invalid.")
    reference, unavailable = case["reference"], case["reference_unavailable"]
    score_args = (prediction, reference, unavailable, processed)
    native_slice_axis = int(np.flatnonzero(plan["transform"][:, 0] == 2)[0])
    checkpoint = case["checkpoint"]
    report = {
        "schema_version": 1,
        "case_id": subject,
        "dataset": "ISLES'24",
        "split": "validation",
        "split_sha256": case["split_sha256"],
        "input_maps": ["CBV", "CBF"],
        "checkpoint": checkpoint,
        "preprocessing": case["preprocessing"],
        "prediction_probability_threshold": case["threshold"],
        "mask_file": MASK_NAME,
        "mask_grid": {
            "source": "CBV",
            "shape": list(source.shape),
            "affine": source.affine.tolist(),
            "orientation": list(nib.aff2axcodes(source.affine)),
            "dtype": "uint8",
        },
        "coverage": {
            "slice_index_space": "zero-based RAS axial slice indices (viewer slider)",
            "ras_z_axis_in_native_array": native_slice_axis,
            "ras_z_increases_with_native_index": bool(plan["transform"][native_slice_axis, 1] == 1),
            "source_slice_count": len(full),
            "processed_slice_count": int(processed.sum()),
            "processed_ras_slices": np.flatnonzero(processed).tolist(),
            "unprocessed_ras_slices": np.flatnonzero(~processed).tolist(),
            "processed_without_predicted_lesion_ras_slices": np.flatnonzero(processed & ~lesion).tolist(),
            "unprocessed_slice_mask_value": 0,
        },
        "reference": {
            "type": "Follow-up MRI infarct mask in NCCT space",
            "available": reference is not None,
            "unavailable_reason": unavailable,
        },
        "scores": {
            "full": _score_scope(*score_args, full, "All source slices of the CBV grid."),
            "shared": _score_scope(*score_args, shared, "Source slices with at least one finite positive voxel "
                                   "in each of CBV and CBF before brain masking and intensity preprocessing."),
        },
    }

    root = Path(output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    folder = root / f"{subject}_epoch{checkpoint['epoch']:03d}_{uuid4().hex}"
    with TemporaryDirectory(prefix=".export-", dir=root) as temporary:
        staged = Path(temporary) / "case"
        staged.mkdir()
        mask_path = staged / MASK_NAME
        nib.save(image, mask_path)
        saved = nib.load(mask_path)
        if (saved.shape != source.shape or saved.get_data_dtype() != np.uint8
                or not np.allclose(saved.affine, source.affine, rtol=0, atol=1e-5)):
            raise ValueError("Written mask geometry or dtype does not match the expected CBV export.")
        write_json(staged / REPORT_NAME, report)
        staged.rename(folder)
    return folder / MASK_NAME, folder / REPORT_NAME
