"""Unit and integration tests for blur detection, 2x supersampling, and spandrel SR."""

from __future__ import annotations

import builtins
import sys
import threading
import types
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pypdfium2 as pdfium
import pytest
import torch
from PIL import Image, ImageDraw

from clean_scan.models import PageMetadata, PipelineConfig
from clean_scan.pipeline import run_pipeline
from clean_scan.stages.compress import assemble_pdf, encode_page
from clean_scan.stages.enhance import SpandrelEnhancer, enhance_figures_ssaa
from clean_scan.stages.normalize import (
    compute_canonical_canvas,
    measure_content_bbox,
    place_on_canvas,
)
from clean_scan.stages.restore import (
    DEFAULT_DEBLUR_THRESHOLD,
    estimate_blur_score,
    maybe_deblur_image,
)
from clean_scan.stages.segment import segment_and_binarize


class _IdentityRestorer:
    def restore_global_illumination(self, img_bgr: np.ndarray) -> np.ndarray:
        return img_bgr

    def restore_tiles(self, tiles_bgr: list[np.ndarray]) -> list[np.ndarray]:
        return tiles_bgr


def _synthetic_text_bgr(width: int = 800, height: int = 400) -> np.ndarray:
    img = np.full((height, width, 3), 245, dtype=np.uint8)
    for y in range(60, height - 40, 48):
        cv2.putText(
            img,
            "Differential equations and algebraic series",
            (40, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (20, 20, 20),
            2,
            cv2.LINE_AA,
        )
    return img


def test_blur_detection_and_conditional_deblur() -> None:
    sharp = _synthetic_text_bgr()
    blurry = cv2.GaussianBlur(sharp, (9, 9), 2.5)

    sharp_score = estimate_blur_score(sharp)
    blurry_score = estimate_blur_score(blurry)
    assert sharp_score > DEFAULT_DEBLUR_THRESHOLD
    assert blurry_score < DEFAULT_DEBLUR_THRESHOLD
    assert sharp_score > blurry_score * 3.0

    class _FakeDeblurEngine:
        def __init__(self) -> None:
            self.calls: list[tuple[str, int]] = []

        def restore_tiles_batch(
            self,
            tiles_bgr: list[np.ndarray],
            task: str = "appearance",
            batch_size: int = 2,
        ) -> list[np.ndarray]:
            del batch_size
            self.calls.append((task, len(tiles_bgr)))
            return [t.copy() for t in tiles_bgr]

    engine = _FakeDeblurEngine()

    # Auto skips sharp image, runs deblurring on blurry image.
    _, did_sharp = maybe_deblur_image(sharp, engine, deblur_mode="auto")  # type: ignore[arg-type]
    assert did_sharp is False
    assert engine.calls == []

    _, did_blurry = maybe_deblur_image(blurry, engine, deblur_mode="auto")  # type: ignore[arg-type]
    assert did_blurry is True
    assert engine.calls
    assert engine.calls[-1][0] == "deblurring"

    # Off never runs even on blurry; on always runs even on sharp.
    engine.calls.clear()
    _, did_off = maybe_deblur_image(blurry, engine, deblur_mode="off")  # type: ignore[arg-type]
    assert did_off is False
    assert engine.calls == []

    _, did_on = maybe_deblur_image(sharp, engine, deblur_mode="on")  # type: ignore[arg-type]
    assert did_on is True
    assert engine.calls
    assert engine.calls[-1][0] == "deblurring"


def test_supersample_2x_preserves_physical_pdf_page_size(tmp_path: Path) -> None:
    dpi = 150
    base_text = _synthetic_text_bgr(width=300, height=400)
    plate = np.full((400, 300, 3), 240, dtype=np.uint8)
    plate[60:320, 50:250] = (60, 110, 180)

    meta_ss = PageMetadata(page_index=0, source_page_index=0, page_type="text")
    seg_ss, is_bin_ss = segment_and_binarize(
        base_text, meta_ss, "mixed", dpi=dpi, text_enhance="supersample"
    )
    assert is_bin_ss is True
    assert seg_ss.shape == (800, 600)
    assert meta_ss.effective_dpi == 300
    meta_ss.height_px, meta_ss.width_px = seg_ss.shape[:2]
    meta_ss.content_bbox = measure_content_bbox(seg_ss, already_despeckled=True)

    meta_1x = PageMetadata(page_index=1, source_page_index=1, page_type="text")
    seg_1x, is_bin_1x = segment_and_binarize(
        base_text, meta_1x, "mixed", dpi=dpi, text_enhance="off"
    )
    assert is_bin_1x is True
    assert seg_1x.shape == (400, 300)
    assert meta_1x.effective_dpi == 150
    meta_1x.height_px, meta_1x.width_px = seg_1x.shape[:2]
    meta_1x.content_bbox = measure_content_bbox(seg_1x, already_despeckled=True)

    meta_plate = PageMetadata(page_index=2, source_page_index=2, page_type="plate")
    seg_plate, is_bin_plate = segment_and_binarize(
        plate, meta_plate, "mixed", dpi=dpi, text_enhance="supersample"
    )
    assert is_bin_plate is False
    assert seg_plate.shape == (400, 300, 3)
    assert meta_plate.effective_dpi == 150
    meta_plate.height_px, meta_plate.width_px = seg_plate.shape[:2]
    meta_plate.content_bbox = measure_content_bbox(seg_plate, already_despeckled=False)

    cfg = PipelineConfig(
        input_pdf=tmp_path / "in.pdf",
        output_pdf=tmp_path / "out.pdf",
        dpi=dpi,
        margins=0.5,
        gutter_margin=0.5,
    )
    canvas = compute_canonical_canvas([meta_ss, meta_1x, meta_plate], cfg)
    norm_ss = place_on_canvas(seg_ss, meta_ss, canvas)
    norm_1x = place_on_canvas(seg_1x, meta_1x, canvas)
    norm_plate = place_on_canvas(seg_plate, meta_plate, canvas)

    assert norm_ss.shape == (canvas.canvas_height * 2, canvas.canvas_width * 2)
    assert norm_1x.shape == (canvas.canvas_height, canvas.canvas_width)
    assert norm_plate.shape == (canvas.canvas_height, canvas.canvas_width, 3)

    enc_dir = tmp_path / "enc"
    p_ss = encode_page(norm_ss, meta_ss, enc_dir, dpi=dpi)
    p_1x = encode_page(norm_1x, meta_1x, enc_dir, dpi=dpi)
    p_plate = encode_page(norm_plate, meta_plate, enc_dir, dpi=dpi)

    out_pdf = tmp_path / "physical_match.pdf"
    assemble_pdf([p_ss, p_1x, p_plate], out_pdf, run_ocr=False)

    doc = pdfium.PdfDocument(out_pdf)
    try:
        assert len(doc) == 3
        sizes = [doc[i].get_size() for i in range(3)]
        for w_pt, h_pt in sizes:
            assert abs(w_pt - sizes[0][0]) < 0.25
            assert abs(h_pt - sizes[0][1]) < 0.25
    finally:
        doc.close()


def test_mixed_page_supersample_composites_without_alignment_drift() -> None:
    mixed = _synthetic_text_bgr(width=320, height=400)
    mixed[220:360, 40:280] = (50, 90, 180)
    meta = PageMetadata(page_index=0, source_page_index=0, page_type="mixed")

    out, is_bin = segment_and_binarize(mixed, meta, "mixed", dpi=150, text_enhance="supersample")
    assert is_bin is False
    assert out.shape == (400, 320, 3)
    assert meta.effective_dpi == 150
    # Interior figure color remains preserved cleanly.
    assert np.mean(out[250:330, 80:240, 2]) > 140


def test_spandrel_lazy_import_error_and_mocked_tiled_gpu_execution(
    tmp_path: Path, monkeypatch
) -> None:
    # 1. Missing spandrel produces clear ValueError with install instructions.
    real_import = builtins.__import__

    def _block_spandrel(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "spandrel":
            raise ImportError("No module named 'spandrel'")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "spandrel", raising=False)
    monkeypatch.setattr(builtins, "__import__", _block_spandrel)

    dummy_model = tmp_path / "text_2x.pth"
    dummy_model.write_bytes(b"weights")
    with pytest.raises(ValueError, match="uv sync --extra sr"):
        SpandrelEnhancer(dummy_model, device="cpu")

    # Restore real __import__ and install a fake spandrel module for tiled execution verification.
    monkeypatch.setattr(builtins, "__import__", real_import)
    loader_calls: list[tuple[str, tuple[int, ...], str]] = []

    class _FakeTorchModel(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            loader_calls.append(("forward", tuple(x.shape), threading.current_thread().name))
            return torch.nn.functional.interpolate(
                x, scale_factor=2, mode="bilinear", align_corners=False
            )

    class _FakeDescriptor:
        scale = 2
        input_channels = 3
        supports_half = False
        size_requirements = types.SimpleNamespace(multiple_of=8, minimum=16)

        def __init__(self) -> None:
            self.model = _FakeTorchModel()

    class _FakeModelLoader:
        def __init__(self, device: torch.device) -> None:
            self.device = device

        def load_from_file(self, path: Path) -> _FakeDescriptor:
            loader_calls.append(("load", (0,), str(path)))
            return _FakeDescriptor()

    fake_spandrel = types.SimpleNamespace(ModelLoader=_FakeModelLoader)
    monkeypatch.setitem(sys.modules, "spandrel", fake_spandrel)

    enhancer = SpandrelEnhancer(dummy_model, device="cpu")
    assert enhancer.scale == 2

    img = _synthetic_text_bgr(width=180, height=160)
    upscaled = enhancer.enhance_image(img, tile_size=128, tile_overlap=16)
    assert upscaled.shape == (320, 360, 3)
    assert any(c[0] == "forward" for c in loader_calls)

    # Verify figure SSAA crops graphics region and downsamples back cleanly.
    mixed = np.full((320, 320, 3), 245, dtype=np.uint8)
    cv2.putText(mixed, "Top caption", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1)
    mixed[160:280, 40:280] = (40, 100, 190)
    loader_calls.clear()
    ssaa_out = enhance_figures_ssaa(
        mixed, enhancer, page_type="mixed", tile_size=128, tile_overlap=16
    )
    assert ssaa_out.shape == (320, 320, 3)
    # Text region at top wasn't altered outside graphics ROI.
    assert np.array_equal(ssaa_out[:80, :, :], mixed[:80, :, :])

    # Verify run_pipeline invokes SpandrelEnhancer exclusively on gpu-consumer thread.
    in_pdf = tmp_path / "sr_book.pdf"
    doc = pdfium.PdfDocument.new()
    try:
        pil_im = Image.new("RGB", (240, 320), (245, 242, 236))
        draw = ImageDraw.Draw(pil_im)
        for y in range(40, 280, 30):
            draw.line([(30, y), (210, y)], fill=(20, 20, 20), width=3)
        buf = BytesIO()
        pil_im.save(buf, format="JPEG", quality=92)
        buf.seek(0)
        pg = doc.new_page(240, 320)
        pimg = pdfium.PdfImage.new(doc)
        pimg.load_jpeg(buf, autoclose=False)
        pimg.set_matrix(pdfium.PdfMatrix().scale(240, 320))
        pg.insert_obj(pimg)
        pg.gen_content()
        pg.close()
        doc.save(in_pdf)
    finally:
        doc.close()

    loader_calls.clear()
    out_pdf = tmp_path / "sr_out.pdf"
    cfg = PipelineConfig(
        input_pdf=in_pdf,
        output_pdf=out_pdf,
        dpi=100,
        dewarp="off",
        deblur="off",
        text_enhance="neural",
        sr_model=dummy_model,
        tile_size=128,
        tile_overlap=16,
        workers=2,
    )
    metas, _ = run_pipeline(cfg, restorer=_IdentityRestorer())
    forward_threads = {c[2] for c in loader_calls if c[0] == "forward"}
    assert forward_threads == {"gpu-consumer"}
    assert metas[0].effective_dpi == 200
    assert metas[0].encoded_format == "tiff_g4"
