"""Fetch the recorded upstream MedSAM2 checkpoint and check its SHA-256."""

import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def main():
    spec = json.loads((ROOT / "configs" / "medsam2_pretrained.json").read_bytes())
    destination = ROOT / "pretrained_ckpt" / spec["filename"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        with destination.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != spec["sha256"]:
            raise ValueError(f"Existing file differs from the recorded checkpoint: {destination}")
    else:
        url = f'https://huggingface.co/{spec["repo_id"]}/resolve/{spec["revision"]}/{spec["filename"]}'
        partial = destination.with_suffix(".download")
        digest = hashlib.sha256()
        with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as stream:
            while chunk := response.read(4 * 1024 * 1024):
                stream.write(chunk)
                digest.update(chunk)
        if digest.hexdigest() != spec["sha256"] or partial.stat().st_size != spec["size_bytes"]:
            raise ValueError(f"Checkpoint download does not match the recorded hash or size: {partial}")
        partial.replace(destination)
    print(destination)


if __name__ == "__main__":
    main()
