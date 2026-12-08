"""Integration tests for bounded pipeline orchestrator and Click CLI."""

from __future__ import annotations

import threading
from io import BytesIO
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from click.testing import CliRunner
from PIL import Image, ImageDraw

from clean_scan.cli import main
from clean_scan.models import PipelineConfig
from clean_scan.pipeline import run_pipeline


class _IdentityRestorer:
    """Mock Restorer avoiding GPU checkpoint loading in fast CI tests."""

    def restore_global_illumination(self, img_bgr: np.ndarray) -> np.ndarray:
        return img_bgr

    def restore_tiles(self, tiles_bgr: list[np.ndarray]) -> list[np.ndarray]:
        return tiles_bgr


def _create_book_pdf(path: Path, *, landscape_spread: bool = False) -> None:
    doc = pdfium.PdfDocument.new()
    try:
        size = (600, 360) if landscape_spread else (300, 400)
        for page_idx in range(2):
            img = Image.new("RGB", size, (242, 238, 230))
            draw = ImageDraw.Draw(img)
            if landscape_spread:
                for y in range(40, 320, 28):
                    draw.line([(40, y), (250, y)], fill=(25, 25, 25), width=3)
                    draw.line([(350, y), (560, y)], fill=(25, 25, 25), width=3)
            elif page_idx == 0:
                for y in range(40, 350, 28):
                    draw.line([(40, y), (260, y)], fill=(25, 25, 25), width=3)
            else:
                # Page 2 has a large colored illustration -> plate/mixed
                draw.rectangle([40, 40, 260, 340], fill=(70, 120, 190))

            buf = BytesIO()
            img.save(buf, format="JPEG", quality=92)
            buf.seek(0)
            page = doc.new_page(*size)
            pdf_img = pdfium.PdfImage.new(doc)
            pdf_img.load_jpeg(buf, autoclose=False)
            pdf_img.set_matrix(pdfium.PdfMatrix().scale(*size))
            page.insert_obj(pdf_img)
            page.gen_content()
            page.close()
        doc.save(path)
    finally:
        doc.close()


def test_run_pipeline_text_and_plate_end_to_end(tmp_path: Path) -> None:
    in_pdf = tmp_path / "book.pdf"
    out_pdf = tmp_path / "out.pdf"
    _create_book_pdf(in_pdf, landscape_spread=False)

    cfg = PipelineConfig(
        input_pdf=in_pdf,
        output_pdf=out_pdf,
        dpi=100,
        dewarp="off",
        tile_size=256,
        tile_overlap=32,
        binarize="mixed",
        margins=0.25,
        gutter_margin=0.5,
        workers=2,
    )
    metas, canvas = run_pipeline(cfg, restorer=_IdentityRestorer())

    assert len(metas) == 2
    assert metas[0].encoded_format == "tiff_g4"
    assert metas[1].encoded_format == "jpeg"
    assert canvas.canvas_width > 0
    assert out_pdf.is_file()

    doc = pdfium.PdfDocument(out_pdf)
    try:
        assert len(doc) == 2
    finally:
        doc.close()


def test_run_pipeline_split_spreads_and_keep_temp(tmp_path: Path) -> None:
    in_pdf = tmp_path / "spreads.pdf"
    out_pdf = tmp_path / "split_out.pdf"
    work_dir = tmp_path / "work"
    _create_book_pdf(in_pdf, landscape_spread=True)

    cfg = PipelineConfig(
        input_pdf=in_pdf,
        output_pdf=out_pdf,
        pages="1",
        dpi=100,
        split_spreads=True,
        dewarp="off",
        tile_size=256,
        tile_overlap=32,
        binarize="sauvola",
        keep_temp=True,
        work_dir=work_dir,
        workers=2,
    )
    metas, _ = run_pipeline(cfg, restorer=_IdentityRestorer())

    assert len(metas) == 2
    assert [m.side for m in metas] == ["left", "right"]
    assert (work_dir / "segmented" / "page_00000.png").is_file()
    assert (work_dir / "encoded" / "page_00001.tiff").is_file()


def test_cli_flags_and_validation(tmp_path: Path, monkeypatch) -> None:
    in_pdf = tmp_path / "cli_book.pdf"
    _create_book_pdf(in_pdf, landscape_spread=False)

    def _fake_run_pipeline(config: PipelineConfig, cancel_event: threading.Event | None = None):
        return run_pipeline(config, restorer=_IdentityRestorer(), cancel_event=cancel_event)

    monkeypatch.setattr("clean_scan.cli.run_pipeline", _fake_run_pipeline)

    runner = CliRunner()
    res = runner.invoke(
        main,
        [
            str(in_pdf),
            "--dpi",
            "100",
            "--dewarp",
            "off",
            "--tile-size",
            "256",
            "--tile-overlap",
            "32",
            "--binarize",
            "mixed",
            "--margins",
            "0.25",
            "--gutter-margin",
            "0.4",
            "--workers",
            "2",
            "--pages",
            "1",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "Restored 1 page(s)" in res.output
    assert (tmp_path / "cli_book_cleaned.pdf").is_file()

    bad = runner.invoke(
        main,
        [str(in_pdf), "--tile-size", "128", "--tile-overlap", "128"],
    )
    assert bad.exit_code == 2
    assert "must be less than --tile-size" in bad.output
