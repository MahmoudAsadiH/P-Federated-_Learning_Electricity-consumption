"""Download the Fluvius archives into the raw data folder."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import requests

from fedload.data.sources import RAW_FILES, RawFile

log = logging.getLogger(__name__)

CHUNK = 1 << 20


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def is_complete(path: Path, raw: RawFile, check_hash: bool = True) -> bool:
    """True when the file is there with the expected size (and checksum)."""
    if not path.exists() or path.stat().st_size != raw.size:
        return False
    return not check_hash or sha256_of(path) == raw.sha256


def fetch(raw: RawFile, dest: Path, timeout: int = 60) -> None:
    """Stream one attachment to ``dest`` through a temporary ``.part`` file."""
    tmp = dest.with_name(dest.name + ".part")
    with requests.get(raw.url, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        with tmp.open("wb") as fh:
            for block in response.iter_content(chunk_size=CHUNK):
                fh.write(block)
    tmp.replace(dest)


def download_raw(raw_dir: Path, check_hash: bool = True, force: bool = False) -> list[Path]:
    """Download all files that are missing or incomplete.

    With ``check_hash`` the SHA-256 of each file is compared with the one
    recorded in ``sources.py``. A mismatch means Fluvius published a new version
    of the file; the results of this project were made with the recorded version.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for raw in RAW_FILES:
        dest = raw_dir / raw.filename
        if force or not is_complete(dest, raw, check_hash):
            log.info("downloading %s (%.0f MB)", raw.filename, raw.size / 1e6)
            fetch(raw, dest)
            if check_hash and not is_complete(dest, raw):
                raise RuntimeError(
                    f"{raw.filename} does not match the recorded size/checksum. "
                    "Fluvius may have updated the dataset; skip the hash check to use it anyway."
                )
        else:
            log.info("%s already present", raw.filename)
        paths.append(dest)
    return paths
