"""Automatic Table of Contents (ToC) extraction and lossless PDF bookmarking."""

from clean_scan.toc.inject import (
    clear_bookmarks,
    compute_page_offset,
    extract_toc_from_images,
    index_pdf,
    inject_bookmarks,
    resolve_pdf_pages,
)
from clean_scan.toc.io import export_toc, load_toc
from clean_scan.toc.models import TocConfig, TocEntry, TocExtractor, TocMethod
from clean_scan.toc.ocr import OcrTocExtractor
from clean_scan.toc.validate import validate_toc_entries
from clean_scan.toc.vlm import VlmTocExtractor

__all__ = [
    "OcrTocExtractor",
    "TocConfig",
    "TocEntry",
    "TocExtractor",
    "TocMethod",
    "VlmTocExtractor",
    "clear_bookmarks",
    "compute_page_offset",
    "export_toc",
    "extract_toc_from_images",
    "index_pdf",
    "inject_bookmarks",
    "load_toc",
    "resolve_pdf_pages",
    "validate_toc_entries",
]
