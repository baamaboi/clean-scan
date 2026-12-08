"""Tests for checksum-verified checkpoint downloads."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from clean_scan.docres.weights import download_once


def test_download_once_caches_only_checksum_verified_files(tmp_path: Path) -> None:
    src = tmp_path / "remote.pkl"
    src.write_bytes(b"weights" * 1000)
    good_sha = hashlib.sha256(src.read_bytes()).hexdigest()
    cache = tmp_path / "cache"

    with pytest.raises(ValueError, match="Checksum mismatch"):
        download_once(src.as_uri(), cache / "bad.pkl", "0" * 64)
    assert list(cache.iterdir()) == []  # neither the target nor a temp file is left behind

    target = cache / "good.pkl"
    assert download_once(src.as_uri(), target, good_sha) == target
    assert target.read_bytes() == src.read_bytes()
    src.unlink()
    assert download_once(src.as_uri(), target, good_sha) == target  # cached, no download
