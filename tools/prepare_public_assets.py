"""Reassemble the byte-identical native 10 m raster from Git-friendly parts."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

ASSET_DIR = Path(__file__).resolve().parents[1] / "data/public_assets"


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ensure_native_image(asset_dir=None):
    directory = Path(asset_dir) if asset_dir is not None else ASSET_DIR
    parts_dir = directory / "shenzhen_s2_2025_10m.tif.parts"
    manifest = json.loads((parts_dir / "manifest.json").read_text(encoding="utf-8"))
    filename = manifest["filename"]
    if Path(filename).name != filename or filename in {"", ".", ".."}:
        raise ValueError("Unsafe raster filename in manifest")
    target = directory / filename
    if target.exists():
        if target.stat().st_size != manifest["bytes"] or file_sha256(target) != manifest["sha256"]:
            raise ValueError(f"Existing raster differs from the published original: {target.name}")
        return target

    temporary = None
    try:
        digest = hashlib.sha256()
        total = 0
        with tempfile.NamedTemporaryFile(dir=directory, prefix="image-", suffix=".tmp", delete=False) as dst:
            temporary = Path(dst.name)
            for part in manifest["parts"]:
                name = part["filename"]
                if Path(name).name != name or name in {"", ".", ".."}:
                    raise ValueError("Unsafe part filename in manifest")
                path = parts_dir / name
                if not path.is_file():
                    raise FileNotFoundError(f"Missing public raster part: {name}")
                part_hash = hashlib.sha256()
                part_size = 0
                with path.open("rb") as src:
                    while block := src.read(1024 * 1024):
                        dst.write(block)
                        digest.update(block)
                        part_hash.update(block)
                        total += len(block)
                        part_size += len(block)
                if part_size != part["bytes"] or part_hash.hexdigest() != part["sha256"]:
                    raise ValueError(f"Corrupt public raster part: {name}")
        if total != manifest["bytes"] or digest.hexdigest() != manifest["sha256"]:
            raise ValueError("Reassembled raster checksum mismatch")
        os.replace(temporary, target)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"Prepared native 10 m image: {target.name}; SHA-256 verified")
    return target


if __name__ == "__main__":
    ensure_native_image()
