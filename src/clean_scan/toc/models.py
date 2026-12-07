"""Data models and extractor protocol for Table of Contents extraction & bookmarking."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import numpy as np

TocMethod = Literal["vlm", "ocr"]


@dataclass(slots=True)
class TocEntry:
    """Represents a single Table of Contents entry and its resolved PDF page target."""

    title: str
    printed_page: int | None
    pdf_page: int | None
    level: int = 1


@dataclass(slots=True)
class TocConfig:
    """Configuration for ToC extraction, page mapping, and PDF outline injection."""

    toc_pages: str = ""
    method: TocMethod = "vlm"
    page_offset: int | None = None
    body_start_page: int | None = None
    vlm_url: str | None = None
    vlm_model: str | None = None
    vlm_api_key: str | None = None
    vlm_max_context: int = 4096
    export_toc: Path | None = None
    apply_toc: Path | None = None


class TocExtractor(Protocol):
    """Protocol implemented by ToC extraction backends (VLM, OCR)."""

    def extract(self, page_images: list[np.ndarray], config: TocConfig) -> list[TocEntry]:
        """Extract raw ToC entries from ordered page images."""
        ...
