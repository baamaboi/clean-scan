"""Focused tests for Phase 2 and Phase 3 performance optimizations."""

from __future__ import annotations

import threading
import time
from io import BytesIO
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
import torch
from PIL import Image, ImageDraw
from skimage.filters import threshold_sauvola

from clean_scan.docres.engine import DocResEngine
from clean_scan.models import PipelineConfig
from clean_scan.pipeline import run_pipeline
from clean_scan.stages.ingest import rasterize_pdf_page
from clean_scan.stages.restore import compute_tile_boxes, hybrid_restore, is_tile_dirty
from clean_scan.stages.segment import sauvola_threshold


class _RecordingRestorer:
    """Fake Restorer recording tile batches and returning distinctive tinted tiles."""

    def __init__(self) -> None:
        self.received_tiles: list[np.ndarray] = []

    def restore_global_illumination(self, img_bgr: np.ndarray) -> np.ndarray:
        return img_bgr

    def restore_tiles(self, tiles_bgr: list[np.ndarray]) -> list[np.ndarray]:
        self.received_tiles.extend(tiles_bgr)
        # Mark restored tiles cleanly by brightening mid-tones toward white.
        return [np.clip(t.astype(np.int16) + 30, 0, 255).astype(np.uint8) for t in tiles_bgr]


def test_tile_gating_passthrough_and_ordering() -> None:
    # Build a 512x1024 image: left half clean white+black ink, right half stained midtone/yellow.
    img = np.full((512, 1024, 3), 250, dtype=np.uint8)
    img[100:110, 50:350] = 15  # crisp neutral ink on left (clean tile)
    img[:, 520:] = (160, 195, 220)  # yellowed/stained right half (dirty tile)

    boxes = compute_tile_boxes(512, 1024, tile_size=512, tile_overlap=64)
    assert len(boxes) >= 2
    tiles = [img[y0:y1, x0:x1] for y0, y1, x0, x1 in boxes]
    assert is_tile_dirty(tiles[0]) is False
    assert is_tile_dirty(tiles[-1]) is True

    restorer = _RecordingRestorer()
    out = hybrid_restore(img, restorer, tile_size=512, tile_overlap=64, gate_clean_tiles=True)
    # Clean left tile was gated out; only dirty tiles were restored.
    assert len(restorer.received_tiles) < len(tiles)
    assert out.shape == img.shape
    # Left clean interior stays untouched (~250), right dirty interior brightened (+30 -> ~190).
    assert int(out[250, 100, 0]) >= 245
    assert int(out[250, 900, 0]) > 180


def test_lazy_tile_batching_releases_per_microbatch(monkeypatch) -> None:
    engine = object.__new__(DocResEngine)
    engine.device = torch.device("cpu")
    engine._use_half = False

    call_sizes: list[int] = []

    def _fake_forward(tensor: torch.Tensor, *, force_float: bool = False) -> torch.Tensor:
        del force_float
        call_sizes.append(tensor.shape[0])
        return tensor[:, :3, :, :].clone()

    monkeypatch.setattr(engine, "_forward_tensor", _fake_forward)

    tiles = [np.full((64, 64, 3), 100 + i * 10, dtype=np.uint8) for i in range(5)]
    out = engine.restore_tiles_batch(tiles, task="appearance", batch_size=2)
    assert call_sizes == [2, 2, 1]
    assert len(out) == 5
    for idx, tile in enumerate(out):
        assert tile.shape == (64, 64, 3)
        assert tile.dtype == np.uint8
        assert abs(int(tile[0, 0, 0]) - (100 + idx * 10)) <= 1


def test_bounded_post_processing_queue(tmp_path: Path, monkeypatch) -> None:
    # Create a 6-page non-blank PDF with workers=1 -> post_sem limit is 2 * 1 = 2.
    in_pdf = tmp_path / "multi.pdf"
    out_pdf = tmp_path / "out.pdf"
    doc = pdfium.PdfDocument.new()
    try:
        for _ in range(6):
            img = Image.new("RGB", (200, 260), (245, 245, 245))
            draw = ImageDraw.Draw(img)
            draw.line([(30, 60), (170, 60)], fill=(20, 20, 20), width=4)
            buf = BytesIO()
            img.save(buf, format="JPEG", quality=92)
            buf.seek(0)
            page = doc.new_page(200, 260)
            pimg = pdfium.PdfImage.new(doc)
            pimg.load_jpeg(buf, autoclose=False)
            pimg.set_matrix(pdfium.PdfMatrix().scale(200, 260))
            page.insert_obj(pimg)
            page.gen_content()
            page.close()
        doc.save(in_pdf)
    finally:
        doc.close()

    import clean_scan.pipeline as pipe_mod

    orig_seg = pipe_mod.segment_and_binarize
    active = 0
    max_active = 0
    lock = threading.Lock()

    def _slow_seg(*args, **kwargs):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        try:
            time.sleep(0.02)
            return orig_seg(*args, **kwargs)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(pipe_mod, "segment_and_binarize", _slow_seg)

    cfg = PipelineConfig(
        input_pdf=in_pdf,
        output_pdf=out_pdf,
        dpi=72,
        dewarp="off",
        tile_size=256,
        tile_overlap=32,
        binarize="sauvola",
        workers=1,
    )
    metas, _ = run_pipeline(cfg, restorer=_RecordingRestorer())
    assert len(metas) == 6
    assert max_active <= 2


def test_blank_page_skips_segmented_disk_io(tmp_path: Path) -> None:
    in_pdf = tmp_path / "blank.pdf"
    doc = pdfium.PdfDocument.new()
    try:
        page = doc.new_page(200, 300)
        buf = BytesIO()
        Image.new("RGB", (200, 300), (255, 255, 255)).save(buf, format="JPEG", quality=95)
        buf.seek(0)
        pimg = pdfium.PdfImage.new(doc)
        pimg.load_jpeg(buf, autoclose=False)
        pimg.set_matrix(pdfium.PdfMatrix().scale(200, 300))
        page.insert_obj(pimg)
        page.gen_content()
        page.close()
        doc.save(in_pdf)
    finally:
        doc.close()

    for binarize_mode, expected_fmt, expected_binary in [
        ("mixed", "tiff_g4", True),
        ("off", "jpeg", False),
    ]:
        work_dir = tmp_path / f"work_{binarize_mode}"
        out_pdf = tmp_path / f"out_{binarize_mode}.pdf"
        cfg = PipelineConfig(
            input_pdf=in_pdf,
            output_pdf=out_pdf,
            dpi=72,
            dewarp="off",
            binarize=binarize_mode,  # type: ignore[arg-type]
            keep_temp=True,
            temp_dir=work_dir,
            workers=2,
        )
        metas, _ = run_pipeline(cfg, restorer=_RecordingRestorer())
        assert len(metas) == 1
        assert metas[0].page_type == "blank"
        assert metas[0].segmented_path is None
        assert metas[0].is_binary is expected_binary
        assert metas[0].encoded_format == expected_fmt
        assert not (work_dir / "segmented" / "page_00000.png").exists()
        assert out_pdf.is_file()


def test_direct_pdfium_bgr_rasterize_and_sauvola_parity(tmp_path: Path) -> None:
    pdf_path = tmp_path / "color.pdf"
    doc = pdfium.PdfDocument.new()
    try:
        page = doc.new_page(100, 120)
        buf = BytesIO()
        # RGB (15, 90, 210) -> BGR should be (210, 90, 15).
        Image.new("RGB", (100, 120), (15, 90, 210)).save(buf, format="JPEG", quality=100)
        buf.seek(0)
        pimg = pdfium.PdfImage.new(doc)
        pimg.load_jpeg(buf, autoclose=False)
        pimg.set_matrix(pdfium.PdfMatrix().scale(100, 120))
        page.insert_obj(pimg)
        page.gen_content()
        page.close()
        doc.save(pdf_path)
    finally:
        doc.close()

    src_doc = pdfium.PdfDocument(pdf_path)
    try:
        arr = rasterize_pdf_page(src_doc, 0, dpi=72)
    finally:
        src_doc.close()

    assert arr.shape == (120, 100, 3)
    assert arr.dtype == np.uint8
    assert arr.flags["OWNDATA"] is True
    assert arr[60, 50, 0] > 195  # B
    assert arr[60, 50, 2] < 30  # R

    rng = np.random.default_rng(123)
    gray = rng.integers(0, 256, (256, 256), dtype=np.uint8)
    t_sk = threshold_sauvola(gray, window_size=37, k=0.2)
    t_cv = sauvola_threshold(gray, window_size=37, k=0.2)
    agreement = float(np.mean((gray > t_sk) == (gray > t_cv)))
    assert agreement > 0.995
