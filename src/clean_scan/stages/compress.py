"""Stage 6: Content-aware stream encoding (CCITT Group 4 / JPEG) and PDF assembly."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import click
import cv2
import img2pdf
import numpy as np
from PIL import Image

from clean_scan.models import PageMetadata
from clean_scan.toc.inject import inject_bookmarks
from clean_scan.toc.models import TocEntry


def encode_page(
    img: np.ndarray,
    meta: PageMetadata,
    out_dir: Path,
    dpi: int,
    *,
    jpeg_quality: int = 88,
) -> Path:
    """Encode a normalized page as lossless 1-bit CCITT Group 4 TIFF or JPEG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    effective_dpi = meta.effective_dpi if meta.effective_dpi > 0 else dpi
    is_binary = img.ndim == 2

    if is_binary:
        target = out_dir / f"page_{meta.page_index:05d}.tiff"
        tmp_target = out_dir / f".page_{meta.page_index:05d}.tiff.tmp"
        gray_pil = Image.fromarray(img, mode="L")
        mono_pil = gray_pil.point(lambda px: 255 if px > 127 else 0, mode="1")
        try:
            mono_pil.save(
                tmp_target,
                format="TIFF",
                compression="group4",
                dpi=(effective_dpi, effective_dpi),
            )
            os.replace(tmp_target, target)
        except Exception:
            tmp_target.unlink(missing_ok=True)
            raise
        meta.encoded_format = "tiff_g4"
        meta.encoded_path = target
        return target

    target = out_dir / f"page_{meta.page_index:05d}.jpg"
    tmp_target = out_dir / f".page_{meta.page_index:05d}.jpg.tmp"
    if img.ndim == 2:
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    try:
        Image.fromarray(rgb, mode="RGB").save(
            tmp_target,
            format="JPEG",
            quality=jpeg_quality,
            optimize=True,
            dpi=(effective_dpi, effective_dpi),
        )
        os.replace(tmp_target, target)
    except Exception:
        tmp_target.unlink(missing_ok=True)
        raise
    meta.encoded_format = "jpeg"
    meta.encoded_path = target
    return target


def assemble_raw_pdf(
    encoded_paths: list[Path],
    raw_pdf_path: Path,
    *,
    toc_entries: list[TocEntry] | None = None,
    page_offset: int | None = None,
    body_start_page: int | None = None,
) -> Path:
    """Assemble encoded streams into ``raw_pdf_path`` atomically, injecting any ToC outline."""
    if not encoded_paths:
        raise ValueError("No encoded pages to assemble into PDF.")

    raw_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=raw_pdf_path.parent,
            prefix=f".{raw_pdf_path.stem}_",
            suffix=".pdf",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            img2pdf.convert([str(p) for p in encoded_paths], outputstream=tmp_file)

        if toc_entries:
            inject_bookmarks(
                tmp_path,
                toc_entries,
                tmp_path,
                page_offset=page_offset,
                body_start_page=body_start_page,
            )

        os.replace(tmp_path, raw_pdf_path)
        return raw_pdf_path
    except Exception:
        if tmp_path is not None:
            tmp_target = tmp_path
            tmp_target.unlink(missing_ok=True)
        raise


def finalize_pdf(
    raw_pdf_path: Path,
    output_pdf: Path,
    *,
    run_ocr: bool = False,
) -> None:
    """Optionally run ``ocrmypdf`` on ``raw_pdf_path`` and atomically move to ``output_pdf``."""
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    if not run_ocr:
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=output_pdf.parent,
                prefix=f".{output_pdf.stem}_",
                suffix=".pdf",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
            shutil.copyfile(raw_pdf_path, tmp_path)
            os.replace(tmp_path, output_pdf)
            return
        except Exception:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            raise

    ocrmypdf_bin = shutil.which("ocrmypdf")
    if ocrmypdf_bin is None:
        click.echo(
            "Warning: --ocr requested but 'ocrmypdf' was not found on PATH; "
            "writing compressed PDF without OCR layer.",
            err=True,
        )
        finalize_pdf(raw_pdf_path, output_pdf, run_ocr=False)
        return

    with tempfile.NamedTemporaryFile(
        dir=output_pdf.parent,
        prefix=f".{output_pdf.stem}_",
        suffix=".ocr.pdf",
        delete=False,
    ) as tmp_file:
        ocr_tmp = Path(tmp_file.name)
    try:
        subprocess.run(
            [
                ocrmypdf_bin,
                "--optimize",
                "3",
                "--skip-text",
                str(raw_pdf_path),
                str(ocr_tmp),
            ],
            check=True,
        )
        os.replace(ocr_tmp, output_pdf)
    except Exception:
        ocr_tmp.unlink(missing_ok=True)
        raise


def assemble_pdf(
    encoded_paths: list[Path],
    output_pdf: Path,
    *,
    run_ocr: bool = False,
    toc_entries: list[TocEntry] | None = None,
    page_offset: int | None = None,
    body_start_page: int | None = None,
) -> None:
    """Assemble encoded CCITT Group 4 TIFF / JPEG streams into one PDF without re-encoding."""
    with tempfile.NamedTemporaryFile(
        dir=output_pdf.parent,
        prefix=f".{output_pdf.stem}_raw_",
        suffix=".pdf",
        delete=False,
    ) as tmp_raw:
        raw_tmp = Path(tmp_raw.name)
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    try:
        assemble_raw_pdf(
            encoded_paths,
            raw_tmp,
            toc_entries=toc_entries,
            page_offset=page_offset,
            body_start_page=body_start_page,
        )
        finalize_pdf(raw_tmp, output_pdf, run_ocr=run_ocr)
    finally:
        raw_tmp.unlink(missing_ok=True)
