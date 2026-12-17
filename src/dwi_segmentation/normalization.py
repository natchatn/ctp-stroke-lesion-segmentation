"""Versioned brain-supported DWI statistics and resumable SynthStrip preparation.

Run this module once before training. Masks select percentile statistics only;
the complete DWI, training slice index and lesion targets remain unchanged.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import nibabel as nib
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dwi_segmentation.utils import write_json

CACHE_DIRECTORY = "outputs/dwi_brain_masks_synthstrip_v1"
CONFIG_FILES = ("dwi_patient_split_seed42.json", "dwi_preprocessing_native_baseline.json",
                "dwi_native_training_slices_seed42.json", "dwi_geometry_review.json")
SCRIPT_SHA256 = "291c253ab2f7c0cbcb84afa769ae10909549537e727db5b92d268754b7cc7871"
MODEL_SHA256 = "37417f802196186441aae3e7f385d94f8a98c64a88acaeaa2723af995c653e33"
COMPAT_SHA256 = "16c39d8c04a5571e6d3260f5fac8c98fd0cddf7316cc61be8eaedda27065c19c"

# The reviewed Surfa 0.6.3 compatibility fixes are confined to a subprocess.
# Neither the official SynthStrip script nor installed packages are edited.
SYNTHSTRIP_BOOTSTRAP = '''import inspect
import runpy
import sys
import textwrap
import surfa

# Surfa 0.6.3: convert the one-element axis index to a scalar for NumPy 2.4.
# This patch exists only in this subprocess; installed packages remain intact.
original = surfa.Volume.reorient
source = textwrap.dedent(inspect.getsource(original))
old_index = "swapped_axis_idx = np.where(world_axes_src == world_axes_trg[i])"
old_swap = "world_axes_src[swapped_axis_idx], world_axes_src[i] = world_axes_src[i], world_axes_src[swapped_axis_idx]"
assert source.count(old_index) == source.count(old_swap) == 1, "Unexpected Surfa reorient implementation"
source = source.replace(old_index, "swapped_axis_idx = int(np.flatnonzero(world_axes_src == world_axes_trg[i])[0])")
source = source.replace(old_swap, "world_axes_src[swapped_axis_idx], world_axes_src[i] = int(world_axes_src[i]), int(world_axes_src[swapped_axis_idx])")
namespace = original.__globals__.copy()
exec(compile(source, "<surfa_reorient_numpy_scalar_v1>", "exec"), namespace)
surfa.Volume.reorient = namespace["reorient"]
# SciPy find_objects requires integer labels, not numpy.bool scalars.
bbox = surfa.Volume.bbox
bbox_source = textwrap.dedent(inspect.getsource(bbox))
old_bbox = "cropping = find_objects(mask)[0]"
assert bbox_source.count(old_bbox) == 1, "Unexpected Surfa bbox implementation"
bbox_source = bbox_source.replace(old_bbox, "cropping = find_objects(mask.astype(np.uint8), max_label=1)[0]")
bbox_namespace = bbox.__globals__.copy()
exec(compile(bbox_source, "<surfa_bbox_integer_labels_v1>", "exec"), bbox_namespace)
surfa.Volume.bbox = bbox_namespace["bbox"]
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
'''


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalization_settings(policy=None):
    if policy is None or isinstance(policy, str) and policy == "none":
        return None
    config = {
        "name": "brain_mask_v1", "version": 1, "percentiles": [1.0, 99.0],
        "support": "finite_positive_dwi_inside_synthstrip_mask",
        "scope": "per_volume_train_validation_inference", "apply_to": "complete_source_image",
        "mask_usage": "statistics_only", "training_selection": "original_frozen_slice_index",
        "mask_generator": {"name": "SynthStrip_main_v1", "border_mm": 1.0, "no_csf": False,
                           "script_sha256": SCRIPT_SHA256, "model_sha256": MODEL_SHA256,
                           "compatibility": "surfa_numpy24_compat_v1", "compatibility_sha256": COMPAT_SHA256},
    }
    if policy == "brain_mask_v1" or isinstance(policy, dict) and policy == config:
        return config
    raise ValueError("Unknown or changed normalization policy; expected brain_mask_v1.")


def config_hashes(root):
    return {name: sha256_file(Path(root)/"configs"/name) for name in CONFIG_FILES}


def cohort_digest(manifest):
    # Paths, timestamps and preparation hardware are not part of the identity.
    identity = {key: manifest[key] for key in ("policy", "source_config_hashes", "patients")}
    return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_brain_mask(image_obj, mask_path):
    mask_obj = nib.load(mask_path)
    if mask_obj.shape != image_obj.shape or not np.allclose(mask_obj.affine, image_obj.affine, rtol=0, atol=1e-5):
        raise ValueError(f"Brain mask is not on the exact source DWI grid: {mask_path}")
    mask = np.asanyarray(mask_obj.dataobj)
    if not np.isfinite(mask).all() or not ((mask == 0) | (mask == 1)).all() or not np.any(mask):
        raise ValueError(f"Brain mask must be finite, nonempty and binary: {mask_path}")
    return mask.astype(bool)


class BrainNormalization:
    """Validate a prepared cohort and derive limits from each unchanged volume."""

    def __init__(self, root, policy, expected_cohort=None):
        self.policy = normalization_settings(policy)
        self.directory = Path(root)/CACHE_DIRECTORY
        self.manifest_path = self.directory/"manifest.json"
        if not self.manifest_path.is_file():
            raise ValueError("Brain masks are not prepared; run normalization.py --prepare first.")
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        record = self.manifest
        if (record["policy"] != self.policy or record["status"] != "ready"
                or record["source_config_hashes"] != config_hashes(root)
                or record["cohort_sha256"] != cohort_digest(record)):
            raise ValueError("Brain normalization manifest is stale, incomplete or unreviewed.")
        self.cohort_sha256 = record["cohort_sha256"]
        if expected_cohort is not None and expected_cohort != self.cohort_sha256:
            raise ValueError("Brain mask cohort differs from the checkpoint; restore its recorded masks.")
        self.verified_files = {}

    def limits(self, subject, source_path, image_obj, native_dwi):
        from dwi_segmentation.dataset import dwi_normalization_limits
        row = self.manifest["patients"].get(subject)
        if row is None:
            raise ValueError(f"No prepared brain mask for {subject}; no baseline fallback is allowed.")
        mask_path = self.directory/f"{subject}_brain_mask.nii.gz"
        for path, expected in ((Path(source_path), row["source_sha256"]), (mask_path, row["mask_sha256"])):
            signature = (path.stat().st_size, path.stat().st_mtime_ns)
            if self.verified_files.get(path) != signature:
                if sha256_file(path) != expected:
                    raise ValueError(f"Changed DWI or brain mask: {path}")
                self.verified_files[path] = signature
        mask = read_brain_mask(image_obj, mask_path)
        limits = dwi_normalization_limits(native_dwi, self.policy["percentiles"], mask)
        if not np.allclose(limits, row["limits"], rtol=0, atol=1e-5):
            raise ValueError(f"Recorded normalization limits differ for {subject}.")
        return limits


def _reuse_reviewed_candidate(root, subject, source_sha, destination):
    directory = Path(root)/"outputs/dwi_brain_mask_normalization_qc_v1"
    record_path, mask_path = directory/f"{subject}_mask_record.json", directory/f"{subject}_brain_mask.nii.gz"
    if not record_path.exists() or not mask_path.exists():
        return False
    record = json.loads(record_path.read_text(encoding="utf-8"))
    candidate = record["fingerprint"]["policy"]
    files = candidate["tool_provenance"]["files"]
    compatible = (record["fingerprint"]["source_sha256"] == source_sha
                  and candidate["border_mm"] == 1.0 and candidate["no_csf"] is False
                  and files["mri_synthstrip"]["sha256"] == SCRIPT_SHA256
                  and files["synthstrip.1.pt"]["sha256"] == MODEL_SHA256
                  and candidate["runtime"]["compatibility_patch_sha256"] == COMPAT_SHA256)
    if not compatible or sha256_file(mask_path) != record["mask_sha256"]:
        raise ValueError(f"Changed candidate mask/provenance for {subject}; inspect before reuse.")
    shutil.copyfile(mask_path, destination)
    return True


def prepare_brain_masks(root, threads=2):
    """Read only training/validation DWI; reuse exact candidate masks and audit slices."""
    from dwi_segmentation.dataset import dwi_normalization_limits, normalize_dwi_slice, plan_ras_orientation
    root = Path(root).resolve()
    if type(threads) is not int or threads < 1:
        raise ValueError("CPU threads must be positive.")
    tool = root/"pretrained_ckpt/synthstrip"
    for name, expected in (("mri_synthstrip", SCRIPT_SHA256), ("synthstrip.1.pt", MODEL_SHA256)):
        if sha256_file(tool/name) != expected:
            raise ValueError(f"SynthStrip file does not match the reviewed version: {name}")
    if hashlib.sha256(SYNTHSTRIP_BOOTSTRAP.encode()).hexdigest() != COMPAT_SHA256:
        raise ValueError("SynthStrip compatibility bootstrap differs from the reviewed version.")
    if version("surfa") != "0.6.3":
        raise ValueError("Mask preparation requires the reviewed Surfa 0.6.3 version.")
    policy = normalization_settings("brain_mask_v1")
    splits = json.loads((root/"configs/dwi_patient_split_seed42.json").read_text(encoding="utf-8"))["subject_ids"]
    selection = json.loads((root/"configs/dwi_native_training_slices_seed42.json").read_text(encoding="utf-8"))
    geometry = json.loads((root/"configs/dwi_geometry_review.json").read_text(encoding="utf-8"))
    reviews = {row["subject"]: row for row in geometry["rows"]}
    subjects = splits["train"] + splits["validation"]
    if set(splits["train"]) & set(splits["validation"]) or set(subjects) & set(splits["test"]):
        raise ValueError("Patient splits overlap.")
    directory = root/CACHE_DIRECTORY
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {"policy": policy, "source_config_hashes": config_hashes(root), "patients": {},
                "status": "preparing", "test_arrays_read": False}
    previous = (json.loads((directory/"manifest.json").read_text(encoding="utf-8"))
                if (directory/"manifest.json").exists() else None)
    started = time.perf_counter()
    issues = []
    for index, subject in enumerate(subjects, 1):
        source = Path(reviews[subject]["files"][0]["path"])
        stat = source.stat()
        if {"path": str(source.resolve()), "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns} != reviews[subject]["files"][0]:
            raise ValueError(f"Stale DWI source review: {subject}")
        source_sha = sha256_file(source)
        mask_path = directory/f"{subject}_brain_mask.nii.gz"
        record_path = directory/f"{subject}_mask_record.json"
        if mask_path.exists() and record_path.exists():
            record = json.loads(record_path.read_text(encoding="utf-8"))
            if (record["source_sha256"] != source_sha or record["generator"] != policy["mask_generator"]
                    or sha256_file(mask_path) != record["mask_sha256"]):
                raise ValueError(f"Stale prepared mask for {subject}; inspect before regeneration.")
            action = "reused"
        else:
            action = "reused reviewed candidate" if _reuse_reviewed_candidate(root, subject, source_sha, mask_path) else "generated"
            if action == "generated":
                command = [sys.executable, "-c", SYNTHSTRIP_BOOTSTRAP, str(tool/"mri_synthstrip"),
                           "-i", str(source), "-m", str(mask_path), "--model", str(tool/"synthstrip.1.pt"),
                           "-b", "1", "-t", str(threads)]
                with (directory/f"{subject}_synthstrip.log").open("w", encoding="utf-8") as log:
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            record = {"source_sha256": source_sha, "mask_sha256": sha256_file(mask_path),
                      "generator": policy["mask_generator"], "origin": action,
                      "runtime": {name: version(name) for name in ("torch", "numpy", "surfa", "scipy")}}
            write_json(record_path, record)
        image_obj = nib.load(source)
        data = image_obj.get_fdata(dtype=np.float32, caching="unchanged")
        mask = read_brain_mask(image_obj, mask_path)
        limits = dwi_normalization_limits(data, policy["percentiles"], mask)
        plan = plan_ras_orientation(image_obj)
        ras = nib.orientations.apply_orientation(data, plan["transform"])
        chosen = (selection["slice_ids_by_subject"][subject] if subject in splits["train"]
                  else list(range(ras.shape[2])))
        zero_slices = [z for z in chosen if not np.any(normalize_dwi_slice(ras[:, :, z], limits))]
        if subject in splits["train"] and zero_slices:
            issues.append({"subject": subject, "selected_training_slices_became_zero": zero_slices})
        manifest["patients"][subject] = {"split": "train" if subject in splits["train"] else "validation",
            "source_sha256": source_sha, "mask_sha256": record["mask_sha256"], "limits": list(limits),
            "old_limits": list(dwi_normalization_limits(data, policy["percentiles"])),
            "native_shape": list(data.shape), "brain_voxels": int(mask.sum()),
            "positive_brain_voxels": int(np.count_nonzero((data > 0) & mask)),
            "source_slices": ras.shape[2], "selected_slices": len(chosen), "zero_input_slices": zero_slices}
        manifest.update(issues=issues, elapsed_seconds=time.perf_counter()-started)
        write_json(directory/"manifest.json", manifest)
        print(f"{index}/{len(subjects)} {subject}: {action}; P1/P99={limits[0]:.3f}/{limits[1]:.3f}; elapsed={manifest['elapsed_seconds']:.1f}s", flush=True)
    manifest["status"] = "audit_failed" if issues else "awaiting_cohort_review"
    manifest["cohort_sha256"] = cohort_digest(manifest)
    if manifest["source_config_hashes"] != config_hashes(root):
        raise ValueError("Frozen configs changed during mask preparation.")
    if previous and previous["status"] == "ready" and previous["cohort_sha256"] == manifest["cohort_sha256"]:
        manifest.update(status="ready", cohort_review=previous["cohort_review"],
                        issues=previous["issues"], selection_observations=previous.get("selection_observations", []))
    write_json(directory/"manifest.json", manifest)
    print(f"Prepared {len(subjects)} masks. Status: {manifest['status']}. Test arrays were not read.", flush=True)
    return manifest


def audit_brain_masks(root, cases_per_page=5, preview=False):
    """Export before/after overlays for every prepared patient, then audit targets.

    Reference arrays are used only after percentile estimation for this report;
    they do not change masks, limits, selected slices or training settings.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from dwi_segmentation.dataset import normalize_dwi_slice, plan_ras_orientation
    root = Path(root)
    directory = root/CACHE_DIRECTORY
    manifest = json.loads((directory/"manifest.json").read_text(encoding="utf-8"))
    selection_flags_only = all(set(issue) == {"subject", "selected_training_slices_became_zero"}
                               for issue in manifest.get("issues", []))
    if preview and manifest["status"] == "preparing":
        manifest["cohort_sha256"] = cohort_digest(manifest)
    allowed_statuses = ("audit_failed", "awaiting_cohort_review", "ready") + (("preparing",) if preview else ())
    if (manifest["status"] not in allowed_statuses
            or not selection_flags_only or manifest["cohort_sha256"] != cohort_digest(manifest)):
        raise ValueError("Complete the DWI-only mask/selection audit before visual review.")
    geometry = json.loads((root/"configs/dwi_geometry_review.json").read_text(encoding="utf-8"))
    reviews = {row["subject"]: row for row in geometry["rows"]}
    result = {"cohort_sha256": manifest["cohort_sha256"], "patients": [], "issues": [], "pages": [],
              "test_arrays_read": False, "reference_usage": "QC_only_after_limits_fixed",
              "status": "preliminary" if preview else "complete"}
    cases = list(manifest["patients"])
    for start in range(0, len(cases), cases_per_page):
        page_cases = cases[start:start+cases_per_page]
        figure, axes = plt.subplots(len(page_cases), 5, figsize=(16, 3*len(page_cases)), squeeze=False)
        for row_index, subject in enumerate(page_cases):
            record = manifest["patients"][subject]
            image_path, reference_path = [Path(f["path"]) for f in reviews[subject]["files"]]
            for path, frozen in zip((image_path, reference_path), reviews[subject]["files"]):
                stat = path.stat()
                if {"path": str(path.resolve()), "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns} != frozen:
                    raise ValueError(f"Changed source geometry record during QC: {subject}")
            if sha256_file(image_path) != record["source_sha256"]:
                raise ValueError(f"Changed DWI during QC: {subject}")
            image_obj = nib.load(image_path)
            plan = plan_ras_orientation(image_obj)
            mask_path = directory/f"{subject}_brain_mask.nii.gz"
            if sha256_file(mask_path) != record["mask_sha256"]:
                raise ValueError(f"Changed mask during QC: {subject}")
            mask = nib.orientations.apply_orientation(read_brain_mask(image_obj, mask_path), plan["transform"])
            data = nib.orientations.apply_orientation(image_obj.get_fdata(dtype=np.float32), plan["transform"])
            reference_obj = nib.load(reference_path)
            if reference_obj.shape != image_obj.shape:
                raise ValueError(f"Different QC reference grid: {subject}")
            reference = nib.orientations.apply_orientation(np.asanyarray(reference_obj.dataobj), plan["transform"])
            if not np.isfinite(reference).all() or not ((reference == 0) | (reference == 1)).all():
                raise ValueError(f"Nonbinary QC reference: {subject}")
            counts = reference.sum(axis=(0, 1))
            mask_counts = mask.sum(axis=(0, 1))
            z = int(np.argmax(counts if counts.any() else mask_counts))
            positive_zero = [k for k in record["zero_input_slices"] if counts[k] > 0]
            if positive_zero:
                result["issues"].append({"subject": subject, "positive_reference_zero_input_slices": positive_zero})
            outside = int(np.count_nonzero((reference > 0) & ~mask))
            result["patients"].append({"subject": subject, "qc_slice": z,
                "reference_voxels": int(counts.sum()), "reference_outside_brain_mask": outside,
                "outside_fraction": outside/max(1, int(counts.sum())), "positive_reference_zero_input_slices": positive_zero})
            x, y = [int(np.argmax(mask.sum(axis=axis))) for axis in ((1, 2), (0, 2))]
            spacing = nib.affines.voxel_sizes(plan["reoriented_affine"])
            slices = [(data[:, :, z].T, mask[:, :, z].T, reference[:, :, z].T, 1., "Old normalization", record["old_limits"], False),
                      (data[:, :, z].T, mask[:, :, z].T, reference[:, :, z].T, 1., "Mask cyan / reference red", record["limits"], True),
                      (data[:, :, z].T, mask[:, :, z].T, reference[:, :, z].T, 1., "Brain-supported normalization", record["limits"], False),
                      (data[:, y, :].T, mask[:, y, :].T, reference[:, y, :].T, spacing[2]/spacing[0], "Coronal coverage", record["limits"], True),
                      (data[x, :, :].T, mask[x, :, :].T, reference[x, :, :].T, spacing[2]/spacing[1], "Sagittal coverage", record["limits"], True)]
            for column, (image, support, target, aspect, title, limits, overlay) in enumerate(slices):
                axis = axes[row_index, column]
                axis.imshow(normalize_dwi_slice(image, limits), cmap="gray", origin="lower", vmin=0, vmax=1, aspect=aspect)
                if overlay and support.any():
                    axis.contour(support, levels=[.5], colors="cyan", linewidths=.6)
                if target.any():
                    axis.contour(target, levels=[.5], colors="red", linewidths=.6)
                if column < 4:
                    axis.invert_xaxis()
                axis.set_title(f"{subject} | {title}\nQC axial z={z}; outside reference={outside}", fontsize=8)
                axis.axis("off")
        figure.suptitle("Brain normalization cohort QC | masks select statistics only | fixed 0-to-1 display scale")
        figure.tight_layout(rect=(0, 0, 1, .98))
        prefix = "partial_review" if preview else "cohort_review"
        page = directory/f"{prefix}_{start//cases_per_page+1:03d}.png"
        figure.savefig(page, dpi=110)
        plt.close(figure)
        result["pages"].append(page.name)
        print(f"QC figures: {min(start+cases_per_page, len(cases))}/{len(cases)} patients", flush=True)
    write_json(directory/("cohort_review_partial.json" if preview else "cohort_review.json"), result)
    return result


def record_cohort_review(root, reviewed_subjects, notes):
    """Enable the cohort only after all exported masks have been inspected."""
    directory = Path(root)/CACHE_DIRECTORY
    manifest = json.loads((directory/"manifest.json").read_text(encoding="utf-8"))
    review = json.loads((directory/"cohort_review.json").read_text(encoding="utf-8"))
    subjects = set(manifest["patients"])
    selection_flags_only = all(set(issue) == {"subject", "selected_training_slices_became_zero"}
                               for issue in manifest.get("issues", []))
    if (manifest["status"] not in ("audit_failed", "awaiting_cohort_review", "ready") or not notes.strip()
            or manifest["source_config_hashes"] != config_hashes(root)
            or manifest["cohort_sha256"] != cohort_digest(manifest)
            or review["cohort_sha256"] != manifest["cohort_sha256"]
            or review["status"] != "complete"
            or subjects != set(reviewed_subjects) or subjects != {r["subject"] for r in review["patients"]}
            or not selection_flags_only or review["issues"]):
        raise ValueError("Cohort review is incomplete or has unresolved zero-input issues.")
    # The original slice index is retained. Newly blank background slices are
    # allowed only after the QC audit established that their targets are empty.
    manifest["selection_observations"] = manifest.get("selection_observations", manifest["issues"])
    manifest["issues"] = []
    manifest.update(status="ready", cohort_review={"subjects": sorted(subjects), "notes": notes,
                                                   "report_sha256": sha256_file(directory/"cohort_review.json")})
    write_json(directory/"manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", required=True)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--threads", type=int, default=2)
    arguments = parser.parse_args()
    prepare_brain_masks(arguments.project_root, arguments.threads)
