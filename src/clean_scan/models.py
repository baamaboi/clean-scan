"""Core configuration and per-page metadata dataclasses."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from clean_scan.toc.models import TocConfig

DewarpMode = Literal["auto", "on", "off"]
DeblurMode = Literal["auto", "on", "off"]
TextEnhanceMode = Literal["off", "supersample", "neural", "auto"]
BinarizeMode = Literal["sauvola", "docres", "mixed", "off"]
PageType = Literal["blank", "text", "mixed", "plate"]
PageSide = Literal["full", "left", "right"]
EncodedFormat = Literal["tiff_g4", "jpeg"]


@dataclass(slots=True)
class PipelineConfig:
    """Configuration for the hybrid scanned-book restoration pipeline."""

    input_pdf: Path
    output_pdf: Path
    pages: str | None = None
    dpi: int = 300
    split_spreads: bool = False
    dewarp: DewarpMode = "auto"
    deblur: DeblurMode = "auto"
    text_enhance: TextEnhanceMode = "supersample"
    sr_model: Path | None = None
    figure_sr_model: Path | None = None
    tile_size: int = 512
    tile_overlap: int = 64
    binarize: BinarizeMode = "mixed"
    margins: float = 0.5
    gutter_margin: float | None = None
    device: str | None = None
    workers: int = 4
    ocr: bool = False
    keep_temp: bool = False
    temp_dir: Path | None = None
    work_dir: Path | None = None
    resume: bool = False
    force_restart: bool = False
    toc: TocConfig | None = None

    @property
    def effective_gutter_margin(self) -> float:
        """Return inner gutter margin in inches, defaulting to ``margins``."""
        return self.margins if self.gutter_margin is None else self.gutter_margin


@dataclass(slots=True)
class PageMetadata:
    """Tracks intermediate disk artifacts and measurements for a logical page."""

    page_index: int
    source_page_index: int
    side: PageSide = "full"
    page_type: PageType = "text"
    raw_path: Path | None = None
    geometry_path: Path | None = None
    restored_path: Path | None = None
    segmented_path: Path | None = None
    mask_path: Path | None = None
    normalized_path: Path | None = None
    encoded_path: Path | None = None
    encoded_format: EncodedFormat = "jpeg"
    is_binary: bool = False
    width_px: int = 0
    height_px: int = 0
    effective_dpi: int = 0
    content_bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    skew_angle: float = 0.0
    dewarped: bool = False
    deblurred: bool = False
