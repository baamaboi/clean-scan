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
    is_binary = img.ndim == 2

    if is_binary:
        target = out_dir / f"page_{meta.page_index:05d}.tiff"
        gray_pil = Image.fromarray(img, mode="L")
        mono_pil = gray_pil.point(lambda px: 255 if px > 127 else 0, mode="1")
        mono_pil.save(target, format="TIFF", compression="group4", dpi=(dpi, dpi))
        meta.encoded_format = "tiff_g4"
        meta.encoded_path = target
        return target

    target = out_dir / f"page_{meta.page_index:05d}.jpg"
    if img.ndim == 2:
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb, mode="RGB").save(
        target, format="JPEG", quality=jpeg_quality, optimize=True, dpi=(dpi, dpi)
    )
    meta.encoded_format = "jpeg"
    meta.encoded_path = target
    return target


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
    if not encoded_paths:
        raise ValueError("No encoded pages to assemble into PDF.")

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=output_pdf.parent,
            prefix=f".{output_pdf.stem}_",
            suffix=".pdf",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            img2pdf.convert([str(p) for p in encoded_paths], outputstream=tmp_file)

        # Inject outline before ocrmypdf so ocrmypdf preserves the bookmark tree.
        if toc_entries:
            inject_bookmarks(
                tmp_path,
                toc_entries,
                tmp_path,
                page_offset=page_offset,
                body_start_page=body_start_page,
            )

        if run_ocr:
            ocrmypdf_bin = shutil.which("ocrmypdf")
            if ocrmypdf_bin is None:
                click.echo(
                    "Warning: --ocr requested but 'ocrmypdf' was not found on PATH; "
                    "writing compressed PDF without OCR layer.",
                    err=True,
                )
            else:
                ocr_tmp = tmp_path.with_suffix(".ocr.pdf")
                try:
                    subprocess.run(
                        [
                            ocrmypdf_bin,
                            "--optimize",
                            "3",
                            "--skip-text",
                            str(tmp_path),
                            str(ocr_tmp),
                        ],
                        check=True,
                    )
                    os.replace(ocr_tmp, tmp_path)
                except Exception:
                    ocr_tmp.unlink(missing_ok=True)
                    raise

        os.replace(tmp_path, output_pdf)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
