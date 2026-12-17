"""Viewer portability must retain split, slice, geometry and snapshot checks."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dwi_segmentation.review_provenance import check_review_dataset_records


class ReviewProvenanceChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.run = self.root / "run"
        (self.root / "configs").mkdir()
        (self.run / "config_snapshot").mkdir(parents=True)
        files = [{"path": "/workspace/data/sub-001_dwi.nii.gz", "mtime_ns": 1,
                  "size_bytes": 100}]
        self.records = {
            "dwi_geometry_review.json": {"rows": [{"files": files, "shape": [2, 3, 4]}]},
            "dwi_native_training_slices_seed42.json": {
                "source_fingerprints": {"sub-001": {"files": files}},
                "slice_ids_by_subject": {"sub-001": [0, 1]}},
            "dwi_patient_split_seed42.json": {"train": ["sub-001"], "validation": ["sub-002"]},
        }
        self.hashes = {}
        for name, record in self.records.items():
            data = json.dumps(record).encode()
            (self.root / "configs" / name).write_bytes(data)
            (self.run / "config_snapshot" / name).write_bytes(data)
            self.hashes[name] = hashlib.sha256(data).hexdigest()

    def change(self, name, edit):
        path = self.root / "configs" / name
        record = json.loads(path.read_text())
        edit(record)
        path.write_text(json.dumps(record))

    def check(self):
        return check_review_dataset_records(self.root, self.run, self.hashes)

    def test_exact_match_without_snapshots(self):
        for path in (self.run / "config_snapshot").iterdir():
            path.unlink()
        self.assertEqual(self.check(), [])

    def test_linux_to_windows_and_timestamp_relocation(self):
        for name in list(self.hashes)[:2]:
            def relocate(record):
                files = (record["rows"][0]["files"] if "rows" in record
                         else record["source_fingerprints"]["sub-001"]["files"])
                files[0].update(path=r"D:\data\sub-001_dwi.nii.gz", mtime_ns=999)
            self.change(name, relocate)
        self.assertEqual(set(self.check()), set(list(self.hashes)[:2]))

    def test_reject_changed_geometry_size_or_filename(self):
        name = "dwi_geometry_review.json"
        for edit in (
            lambda r: r["rows"][0].update(shape=[2, 3, 5]),
            lambda r: r["rows"][0]["files"][0].update(size_bytes=101),
            lambda r: r["rows"][0]["files"][0].update(path="/data/other_dwi.nii.gz"),
        ):
            with self.subTest(edit=edit):
                (self.root / "configs" / name).write_bytes(
                    (self.run / "config_snapshot" / name).read_bytes())
                self.change(name, edit)
                with self.assertRaisesRegex(ValueError, "beyond"):
                    self.check()

    def test_reject_changed_selected_slices_and_split(self):
        for name, edit in (
            ("dwi_native_training_slices_seed42.json",
             lambda r: r["slice_ids_by_subject"].update({"sub-001": [1, 2]})),
            ("dwi_patient_split_seed42.json", lambda r: r.update(train=["sub-002"])),
        ):
            with self.subTest(name=name):
                self.change(name, edit)
                with self.assertRaisesRegex(ValueError, "beyond"):
                    self.check()
                (self.root / "configs" / name).write_bytes(
                    (self.run / "config_snapshot" / name).read_bytes())

    def test_require_authentic_snapshot_for_differing_config(self):
        name = "dwi_geometry_review.json"
        self.change(name, lambda r: r["rows"][0]["files"][0].update(mtime_ns=20))
        snapshot = self.run / "config_snapshot" / name
        snapshot.write_text("{}")
        with self.assertRaisesRegex(ValueError, "original dataset snapshot"):
            self.check()
        snapshot.unlink()
        with self.assertRaisesRegex(ValueError, "original dataset snapshot"):
            self.check()


if __name__ == "__main__":
    unittest.main()
