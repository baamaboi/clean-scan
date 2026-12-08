"""Download-once cache for pinned, checksum-verified model checkpoints."""

from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

from tqdm import tqdm


def cache_path(env_var: str, filename: str) -> Path:
    """Return ``$env_var`` if set, else ``$XDG_CACHE_HOME/clean_scan/<filename>``."""
    env_path = os.environ.get(env_var)
    if env_path:
        return Path(env_path).expanduser()
    cache_home = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return cache_home / "clean_scan" / filename


def download_once(url: str, target: Path, sha256: str) -> Path:
    """Download ``url`` to ``target`` unless it exists; keep it only if its SHA-256 matches."""
    if target.is_file() and target.stat().st_size > 0:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    # A unique temp file per process, so parallel first runs cannot corrupt each other.
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".part")
    try:
        digest = hashlib.sha256()
        with os.fdopen(fd, "wb") as out_file, urllib.request.urlopen(url) as response:
            total = int(response.headers.get("Content-Length", 0)) or None
            with tqdm(
                total=total,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=f"Downloading {target.name}",
            ) as bar:
                while chunk := response.read(1024 * 1024):
                    out_file.write(chunk)
                    digest.update(chunk)
                    bar.update(len(chunk))
        if digest.hexdigest() != sha256:
            raise ValueError(
                f"Checksum mismatch for {url} (incomplete or changed download); retry the run."
            )
        os.replace(tmp_name, target)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return target
