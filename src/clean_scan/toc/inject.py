"""Page offset mapping, lossless pikepdf outline injection, and standalone PDF indexing."""

from __future__ import annotations

import os
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pikepdf
import pypdfium2 as pdfium

from clean_scan.pages import parse_page_spec
from clean_scan.toc.io import export_toc, load_toc
from clean_scan.toc.models import TocConfig, TocEntry, TocExtractor
from clean_scan.toc.ocr import OcrTocExtractor
from clean_scan.toc.validate import normalize_math_title, validate_toc_entries
from clean_scan.toc.vlm import VlmTocExtractor


def compute_page_offset(
    *,
    page_offset: int | None = None,
    body_start_page: int | None = None,
) -> int:
    """Resolve printed-to-PDF 1-based page offset."""
    if page_offset is not None and body_start_page is not None:
        raise ValueError("Specify either --page-offset or --body-start, not both.")
    if page_offset is not None:
        return page_offset
    if body_start_page is not None:
        if body_start_page < 1:
            raise ValueError("--body-start must be >= 1.")
        return body_start_page - 1

    warnings.warn(
        "Neither --body-start nor --page-offset was specified; defaulting to offset 0. "
        "Pass --body-start if front-matter shifts printed page numbers.",
        UserWarning,
        stacklevel=2,
    )
    return 0


def resolve_pdf_pages(
    entries: list[TocEntry],
    total_pages: int,
    *,
    page_offset: int | None = None,
    body_start_page: int | None = None,
) -> list[TocEntry]:
    """Map printed page numbers to 1-based PDF pages and drop out-of-range entries."""
    if total_pages < 1:
        raise ValueError("Cannot resolve ToC entries for a PDF with 0 pages.")

    has_explicit_offset = page_offset is not None or body_start_page is not None
    needs_offset = has_explicit_offset or any(
        e.pdf_page is None and e.printed_page is not None for e in entries
    )
    offset = (
        compute_page_offset(page_offset=page_offset, body_start_page=body_start_page)
        if needs_offset
        else 0
    )

    prelim: list[TocEntry] = []
    for entry in entries:
        if has_explicit_offset and entry.printed_page is not None:
            target_page: int | None = entry.printed_page + offset
        else:
            target_page = entry.pdf_page
            if target_page is None and entry.printed_page is not None:
                target_page = entry.printed_page + offset

        if target_page is not None and (target_page < 1 or target_page > total_pages):
            warnings.warn(
                f"Skipping out-of-range ToC entry {entry.title!r} -> PDF page {target_page} "
                f"(valid range 1..{total_pages}).",
                UserWarning,
                stacklevel=2,
            )
            continue

        prelim.append(
            TocEntry(
                title=entry.title,
                printed_page=entry.printed_page,
                pdf_page=target_page,
                level=entry.level,
            )
        )

    # Inherit the start pdf_page for unnumbered heading entries (e.g. "CHAPTER II." lines)
    # from the next resolved child/following entry so bookmark clicks land on the chapter.
    filled: list[TocEntry] = []
    for i, entry in enumerate(prelim):
        pdf_page = entry.pdf_page
        if pdf_page is None:
            for nxt in prelim[i + 1 :]:
                if nxt.pdf_page is not None:
                    pdf_page = nxt.pdf_page
                    break
        filled.append(
            TocEntry(
                title=entry.title,
                printed_page=entry.printed_page,
                pdf_page=pdf_page,
                level=entry.level,
            )
        )

    return validate_toc_entries(filled)


def ensure_contents_entry(entries: list[TocEntry], first_toc_pdf_page: int) -> list[TocEntry]:
    """Ensure a top-level Contents bookmark targets the first Table of Contents page."""
    updated: list[TocEntry] = []
    found = False
    for entry in entries:
        label = entry.title.strip().rstrip(".:").lower()
        if not found and label in {"contents", "table of contents"}:
            found = True
            if entry.pdf_page is None and entry.printed_page is None:
                entry = TocEntry(
                    title=entry.title,
                    printed_page=None,
                    pdf_page=first_toc_pdf_page,
                    level=1,
                )
        updated.append(entry)

    if found:
        return updated

    return [
        TocEntry(title="Contents", printed_page=None, pdf_page=first_toc_pdf_page, level=1),
        *updated,
    ]


def _atomic_save_pikepdf(pdf: pikepdf.Pdf, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent,
            prefix=f".{target.stem}_toc_",
            suffix=".pdf",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
        pdf.save(tmp_path)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    os.replace(tmp_path, target)


def clear_bookmarks(input_pdf: Path, output_pdf: Path) -> None:
    """Losslessly remove all existing PDF outline bookmarks and write to ``output_pdf``."""
    with pikepdf.open(input_pdf) as pdf:
        with pdf.open_outline() as outline:
            outline.root.clear()
        _atomic_save_pikepdf(pdf, output_pdf)


def inject_bookmarks(
    pdf_path: Path,
    entries: list[TocEntry],
    output_path: Path | None = None,
    *,
    page_offset: int | None = None,
    body_start_page: int | None = None,
) -> list[TocEntry]:
    """Losslessly inject nested PDF outline bookmarks into ``pdf_path`` via pikepdf."""
    target = output_path or pdf_path

    with pikepdf.open(pdf_path) as pdf:
        total_pages = len(pdf.pages)
        resolved = resolve_pdf_pages(
            entries,
            total_pages,
            page_offset=page_offset,
            body_start_page=body_start_page,
        )

        root_items: list[pikepdf.OutlineItem] = []
        stack: list[tuple[int, pikepdf.OutlineItem]] = []

        for entry in resolved:
            dest_index = entry.pdf_page - 1 if entry.pdf_page is not None else None
            item = pikepdf.OutlineItem(normalize_math_title(entry.title), destination=dest_index)
            while stack and stack[-1][0] >= entry.level:
                stack.pop()
            if stack:
                stack[-1][1].children.append(item)
            else:
                root_items.append(item)
            stack.append((entry.level, item))

        with pdf.open_outline() as outline:
            outline.root.clear()
            outline.root.extend(root_items)

        _atomic_save_pikepdf(pdf, target)

    return resolved


def extract_toc_from_images(
    page_images: list[np.ndarray],
    toc_config: TocConfig,
    *,
    extractor: TocExtractor | None = None,
) -> list[TocEntry]:
    """Run the configured ToC extractor on ordered page images."""
    active_extractor: TocExtractor
    if extractor is not None:
        active_extractor = extractor
    elif toc_config.method == "ocr":
        active_extractor = OcrTocExtractor()
    else:
        active_extractor = VlmTocExtractor()

    extracted = active_extractor.extract(page_images, toc_config)
    return validate_toc_entries(extracted) if extractor is not None else extracted


def index_pdf(
    input_pdf: Path,
    output_pdf: Path | None,
    toc_config: TocConfig,
    *,
    dpi: int = 200,
    extractor: TocExtractor | None = None,
) -> list[TocEntry]:
    """Standalone ToC extraction and lossless bookmark injection on an existing PDF."""
    default_target = input_pdf.with_name(f"{input_pdf.stem}_indexed.pdf")

    if toc_config.apply_toc is not None:
        entries = load_toc(toc_config.apply_toc)
        target = output_pdf or default_target
        return inject_bookmarks(
            input_pdf,
            entries,
            target,
            page_offset=toc_config.page_offset,
            body_start_page=toc_config.body_start_page,
        )

    if not toc_config.toc_pages.strip():
        raise ValueError("--toc-pages is required unless --apply-toc is provided.")

    entries: list[TocEntry] | None = None
    src_pdf = pdfium.PdfDocument(input_pdf)
    try:
        total_pages = len(src_pdf)
        toc_indices = parse_page_spec(toc_config.toc_pages, total_pages)
        if not toc_indices:
            raise ValueError("No ToC pages selected.")

        if extractor is None and toc_config.method == "ocr":
            entries = OcrTocExtractor().extract_from_pdf(src_pdf, toc_indices)

        if entries is None:
            from clean_scan.stages.ingest import rasterize_pdf_page

            images = [rasterize_pdf_page(src_pdf, idx, dpi) for idx in toc_indices]
            entries = extract_toc_from_images(images, toc_config, extractor=extractor)
    finally:
        src_pdf.close()

    entries = ensure_contents_entry(entries, toc_indices[0] + 1)

    if toc_config.body_start_page is not None or toc_config.page_offset is not None:
        entries = resolve_pdf_pages(
            entries,
            total_pages,
            page_offset=toc_config.page_offset,
            body_start_page=toc_config.body_start_page,
        )

    if toc_config.export_toc is not None:
        export_toc(entries, toc_config.export_toc)
        if output_pdf is None:
            return entries

    target = output_pdf or default_target
    return inject_bookmarks(
        input_pdf,
        entries,
        target,
        page_offset=toc_config.page_offset,
        body_start_page=toc_config.body_start_page,
    )
