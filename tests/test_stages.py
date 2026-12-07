"""Unit tests for all 6 pipeline stages."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pypdfium2 as pdfium
from PIL import Image

from clean_scan.models import PageMetadata, PipelineConfig
from clean_scan.stages.compress import assemble_pdf, encode_page
from clean_scan.stages.geometry import (
    AUTO_DEWARP_THRESHOLD,
    deskew_image,
    estimate_page_curvature,
    estimate_skew_angle,
)
from clean_scan.stages.ingest import (
    classify_page,
    crop_black_borders,
    rasterize_pdf_page,
    split_spread,
)
from clean_scan.stages.normalize import (
    compute_canonical_canvas,
    measure_content_bbox,
    place_on_canvas,
)
from clean_scan.stages.restore import blend_tiles, compute_tile_boxes, hybrid_restore
from clean_scan.stages.segment import despeckle_binary, sauvola_binarize, segment_and_binarize


class _IdentityRestorer:
    """Fast deterministic Restorer for testing hybrid frequency-split & Hann blending."""

    def restore_global_illumination(self, img_bgr: np.ndarray) -> np.ndarray:
        return img_bgr

    def restore_tiles(self, tiles_bgr: list[np.ndarray]) -> list[np.ndarray]:
        return tiles_bgr


def test_split_spread_finds_gutter() -> None:
    spread = np.full((600, 1000, 3), 245, dtype=np.uint8)
    # Left page text lines (x: 60..440) and right page text lines (x: 560..940).
    for y in range(80, 520, 30):
        cv2.line(spread, (60, y), (440, y), (20, 20, 20), 4)
        cv2.line(spread, (560, y), (940, y), (20, 20, 20), 4)

    halves = split_spread(spread)
    assert len(halves) == 2
    assert halves[0][0] == "left"
    assert halves[1][0] == "right"
    split_x = halves[0][1].shape[1]
    assert 440 <= split_x <= 560


def test_crop_black_borders_removes_scanner_frame() -> None:
    img = np.full((500, 400, 3), 245, dtype=np.uint8)
    # Add dark scanner border on top, left, right.
    img[:25, :] = 10
    img[:, :20] = 10
    img[:, -15:] = 10
    # Add interior text line.
    cv2.putText(img, "CHAPTER 1", (70, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)

    cropped = crop_black_borders(img)
    assert cropped.shape[0] < 485
    assert cropped.shape[1] < 380
    assert cropped.shape[0] > 350


def test_classify_page_blank_vs_text_vs_plate() -> None:
    blank = np.full((600, 450, 3), 250, dtype=np.uint8)
    assert classify_page(blank) == "blank"

    text = np.full((800, 600, 3), 250, dtype=np.uint8)
    for y in range(80, 720, 28):
        cv2.line(text, (60, y), (540, y), (20, 20, 20), 2)
    assert classify_page(text) == "text"

    plate = np.full((600, 450, 3), 250, dtype=np.uint8)
    cv2.rectangle(plate, (50, 60), (400, 540), (40, 120, 200), -1)
    assert classify_page(plate) == "plate"


def test_deskew_recovers_small_tilt() -> None:
    page = np.full((700, 550, 3), 255, dtype=np.uint8)
    for y in range(100, 600, 35):
        cv2.line(page, (80, y), (470, y), (15, 15, 15), 3)

    rot = cv2.getRotationMatrix2D((275.0, 350.0), 3.0, 1.0)
    tilted = cv2.warpAffine(page, rot, (550, 700), borderValue=(255, 255, 255))

    estimated = estimate_skew_angle(tilted, max_angle=5.0)
    assert -4.0 <= estimated <= -2.0

    corrected = deskew_image(tilted, estimated)
    residual = estimate_skew_angle(corrected, max_angle=5.0)
    assert abs(residual) < 0.6


def test_hann_blending_preserves_constant_image() -> None:
    img = np.full((700, 600, 3), 180, dtype=np.uint8)
    boxes = compute_tile_boxes(700, 600, tile_size=256, tile_overlap=48)
    tiles = [img[y0:y1, x0:x1] for y0, y1, x0, x1 in boxes]
    reconstructed = blend_tiles(700, 600, boxes, tiles)
    assert np.allclose(reconstructed, img, atol=1)

    restored = hybrid_restore(img, _IdentityRestorer(), tile_size=256, tile_overlap=48)
    assert restored.shape == img.shape


def test_despeckle_and_sauvola_binarization() -> None:
    binary = np.full((100, 100), 255, dtype=np.uint8)
    binary[10, 10] = 0  # 1px dust speck
    binary[20:22, 20] = 0  # 2px dust speck
    binary[40:50, 40:50] = 0  # real glyph
    cleaned = despeckle_binary(binary, max_dust_area=3)
    assert cleaned[10, 10] == 255
    assert cleaned[20, 20] == 255
    assert cleaned[45, 45] == 0

    page = np.full((300, 300, 3), 235, dtype=np.uint8)
    cv2.putText(page, "TEXT", (40, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (25, 25, 25), 3)
    out = sauvola_binarize(page, dpi=150)
    assert set(np.unique(out)).issubset({0, 255})

    meta = PageMetadata(page_index=0, source_page_index=0, page_type="text")
    seg, is_bin = segment_and_binarize(page, meta, "mixed", dpi=150)
    assert is_bin is True
    assert seg.ndim == 2


def test_two_pass_canvas_normalization_no_stretching(tmp_path: Path) -> None:
    p0_img = np.full((400, 300), 255, dtype=np.uint8)
    p0_img[30:350, 40:260] = 0  # content 220x320

    p1_img = np.full((400, 300), 255, dtype=np.uint8)
    p1_img[30:130, 40:260] = 0  # short chapter-end page: content 220x100

    m0 = PageMetadata(
        page_index=0,
        source_page_index=0,
        page_type="text",
        width_px=300,
        height_px=400,
        content_bbox=measure_content_bbox(p0_img),
    )
    m1 = PageMetadata(
        page_index=1,
        source_page_index=1,
        page_type="text",
        width_px=300,
        height_px=400,
        content_bbox=measure_content_bbox(p1_img),
    )

    cfg = PipelineConfig(
        input_pdf=tmp_path / "in.pdf",
        output_pdf=tmp_path / "out.pdf",
        dpi=100,
        margins=0.5,
        gutter_margin=1.0,
    )
    canvas = compute_canonical_canvas([m0, m1], cfg)
    assert canvas.gutter_px == 100
    assert canvas.margin_px == 50

    placed_odd = place_on_canvas(p0_img, m0, canvas)
    placed_even = place_on_canvas(p1_img, m1, canvas)
    assert placed_odd.shape == (canvas.canvas_height, canvas.canvas_width)
    assert placed_even.shape == (canvas.canvas_height, canvas.canvas_width)

    # Odd page (index 0) aligns inner edge at left=100; even page aligns inner edge on right.
    assert np.any(placed_odd[:, 100:110] == 0)
    # Short chapter-end page keeps 100px height (not stretched vertically!).
    even_bbox = measure_content_bbox(placed_even)
    assert even_bbox[3] == 100


def test_compress_ccitt_g4_and_jpeg_assembly(tmp_path: Path) -> None:
    text_img = np.full((300, 200), 255, dtype=np.uint8)
    text_img[50:100, 40:160] = 0
    m0 = PageMetadata(page_index=0, source_page_index=0, page_type="text")
    p0 = encode_page(text_img, m0, tmp_path / "enc", dpi=150)

    plate_img = np.full((300, 200, 3), 200, dtype=np.uint8)
    m1 = PageMetadata(page_index=1, source_page_index=1, page_type="plate")
    p1 = encode_page(plate_img, m1, tmp_path / "enc", dpi=150)

    assert m0.encoded_format == "tiff_g4"
    assert m1.encoded_format == "jpeg"

    out_pdf = tmp_path / "book.pdf"
    assemble_pdf([p0, p1], out_pdf, run_ocr=False)
    doc = pdfium.PdfDocument(out_pdf)
    try:
        assert len(doc) == 2
    finally:
        doc.close()


def test_curvature_ignores_flat_toc_and_detects_bow() -> None:
    toc = np.full((1200, 900, 3), 245, dtype=np.uint8)
    for i, y in enumerate(range(140, 1060, 48)):
        cv2.putText(
            toc,
            f"Chapter {i + 1}: Ratio and Proportion",
            (60, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (20, 20, 20),
            2,
        )
        if i < 4:
            for x in range(540, 820, 40):
                cv2.circle(toc, (x, y - 5), 3, (20, 20, 20), -1)
    assert estimate_page_curvature(toc) <= AUTO_DEWARP_THRESHOLD

    curved_base = np.full((1200, 900, 3), 240, dtype=np.uint8)
    for y in range(140, 1040, 48):
        cv2.putText(
            curved_base,
            "Curved book spine line warping test text.",
            (80, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (20, 20, 20),
            2,
        )
    yy, xx = np.mgrid[0:1200, 0:900].astype(np.float32)
    bow = 70.0 * np.sin(np.pi * xx / 900.0)
    curved = cv2.remap(
        curved_base,
        xx,
        np.clip(yy - bow, 0, 1199),
        cv2.INTER_LINEAR,
        borderValue=(240, 240, 240),
    )
    assert estimate_page_curvature(curved) > AUTO_DEWARP_THRESHOLD


def test_rasterize_caps_pixel_unit_mediabox_at_native_resolution(tmp_path: Path) -> None:
    pdf_path = tmp_path / "pixel_units.pdf"
    doc = pdfium.PdfDocument.new()
    try:
        # 1800x2400 image placed at 1800x2400 pt (72-DPI pixel units -> 25x33 inches).
        page = doc.new_page(1800, 2400)
        buf = BytesIO()
        Image.new("RGB", (1800, 2400), (240, 240, 240)).save(buf, format="JPEG", quality=85)
        buf.seek(0)
        pimg = pdfium.PdfImage.new(doc)
        pimg.load_jpeg(buf, autoclose=False)
        pimg.set_matrix(pdfium.PdfMatrix().scale(1800, 2400))
        page.insert_obj(pimg)
        page.gen_content()
        page.close()
        doc.save(pdf_path)
    finally:
        doc.close()

    src = pdfium.PdfDocument(pdf_path)
    try:
        arr = rasterize_pdf_page(src, 0, dpi=300)
    finally:
        src.close()

    # Must NOT upscale 4.17x to 7500x10000; stays at native 1800x2400.
    assert arr.shape == (2400, 1800, 3)
