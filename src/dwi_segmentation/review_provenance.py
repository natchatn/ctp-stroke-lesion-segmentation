"""Read-only checks for reviewing runs copied between machines.

Training/resume retains its strict byte-hash checks. A viewer may accept changed
file locations and modification times only after checking the run's original
config snapshots. This establishes metadata compatibility, not image-byte identity.
"""

from copy import deepcopy
import hashlib
import json
from pathlib import Path, PurePosixPath


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _portable_record(record, name):
    """Keep filenames, sizes, slice selection and geometry; remove host metadata."""
    record = deepcopy(record)
    if name == "dwi_geometry_review.json":
        groups = [row["files"] for row in record["rows"]]
    elif name == "dwi_native_training_slices_seed42.json":
        groups = [row["files"] for row in record["source_fingerprints"].values()]
    else:
        return record
    for files in groups:
        for entry in files:
            entry["path"] = PurePosixPath(entry["path"].replace("\\", "/")).name
            entry.pop("mtime_ns", None)
    return record


def check_review_dataset_records(project_root, run_dir, expected_hashes):
    """Return relocated config names; reject changes beyond paths/timestamps.

    Exact matches do not require snapshots. Every differing config needs an
    original snapshot whose bytes match the hash stored by the selected run.
    The Dataset must still validate local files against the local records.
    No configuration, source file, checkpoint or hash is rewritten.
    """
    root, run = Path(project_root), Path(run_dir)
    relocated = []
    for name, expected in expected_hashes.items():
        if Path(name).name != name or "\\" in name:
            raise ValueError(f"Invalid dataset config name: {name}")
        current = root / "configs" / name
        if not current.is_file():
            raise ValueError(f"Missing local dataset config: {current}")
        if _hash(current) == expected:
            continue
        snapshot = run / "config_snapshot" / name
        if not snapshot.is_file() or _hash(snapshot) != expected:
            raise ValueError(f"Cannot verify original dataset snapshot: {snapshot}")
        original = json.loads(snapshot.read_text(encoding="utf-8"))
        local = json.loads(current.read_text(encoding="utf-8"))
        if _portable_record(original, name) != _portable_record(local, name):
            raise ValueError(
                f"Dataset records differ beyond file paths/modification times: {name}. "
                "Review the data/split/geometry before viewing this run."
            )
        relocated.append(name)
    return relocated
