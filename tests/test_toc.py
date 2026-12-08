"""Unit and integration tests for Table of Contents extraction and lossless bookmarking."""

from __future__ import annotations

import base64
import json
import urllib.error
import warnings
from io import BytesIO
from pathlib import Path
from typing import Any

import img2pdf
import numpy as np
import pikepdf
import pypdfium2 as pdfium
import pytest
from click.testing import CliRunner
from PIL import Image, ImageDraw

from clean_scan.cli import main
from clean_scan.models import PipelineConfig
from clean_scan.pipeline import run_pipeline
from clean_scan.toc.inject import clear_bookmarks, index_pdf, inject_bookmarks
from clean_scan.toc.io import export_toc, load_toc
from clean_scan.toc.models import TocConfig, TocEntry
from clean_scan.toc.ocr import (
    OcrTocExtractor,
    WordBox,
    extract_lines_to_toc,
    group_words_into_lines,
    parse_tesseract_tsv,
    parse_toc_line,
)
from clean_scan.toc.validate import normalize_math_title
from clean_scan.toc.vlm import (
    DEFAULT_VLM_MODEL,
    VlmTocExtractor,
    _prepare_vlm_image,
    parse_vlm_json_response,
)


class _IdentityRestorer:
    def restore_global_illumination(self, img_bgr: np.ndarray) -> np.ndarray:
        return img_bgr

    def restore_tiles(self, tiles_bgr: list[np.ndarray]) -> list[np.ndarray]:
        return tiles_bgr


class _StubTocExtractor:
    def __init__(self, entries: list[TocEntry]) -> None:
        self.entries = entries
        self.seen_pages = 0

    def extract(self, page_images: list[np.ndarray], config: TocConfig) -> list[TocEntry]:
        del config
        self.seen_pages = len(page_images)
        return list(self.entries)


def _dest_page_obj(item: pikepdf.OutlineItem) -> pikepdf.Object:
    dest = item.destination
    assert isinstance(dest, pikepdf.Array)
    return dest[0]


def _first_image(page: pikepdf.Page) -> pikepdf.PdfImage:
    stream = page.get_images()["/Im0"]
    assert isinstance(stream, pikepdf.Stream)
    return pikepdf.PdfImage(stream)


def _make_mixed_compressed_pdf(tmp_path: Path, num_pages: int = 8) -> Path:
    """Create a multi-page PDF containing CCITT-G4 TIFF and JPEG image streams."""
    paths: list[Path] = []
    for idx in range(num_pages):
        if idx % 2 == 0:
            p = tmp_path / f"src_{idx}.tiff"
            im = Image.new("1", (200, 280), 1)
            im.save(p, format="TIFF", compression="group4", dpi=(150, 150))
        else:
            p = tmp_path / f"src_{idx}.jpg"
            im = Image.new("RGB", (200, 280), (240, 235, 225))
            ImageDraw.Draw(im).line([(20, 40), (180, 40)], fill=(20, 20, 20), width=3)
            im.save(p, format="JPEG", quality=90, dpi=(150, 150))
        paths.append(p)

    out_pdf = tmp_path / "cleaned_book.pdf"
    with out_pdf.open("wb") as f:
        img2pdf.convert([str(p) for p in paths], outputstream=f)
    return out_pdf


def test_vlm_json_parsing_clamping_and_monotonic_warning() -> None:
    raw = """```json
    [
      {"title": "Part I: Foundations", "printed_page": 0, "level": 3},
      {"title": "Chapter 1: Ratio", "printed_page": 1, "level": 5},
      {"title": "1.1 Definitions", "printed_page": "5", "level": 4},
      {"title": "Chapter 2: Backtrack", "printed_page": 3, "level": 2}
    ]
    ```"""
    with pytest.warns(UserWarning, match="Non-monotonic ToC page number"):
        entries = parse_vlm_json_response(raw)

    assert len(entries) == 4
    # First entry clamped to level 1; invalid printed_page=0 stripped to None.
    assert entries[0] == TocEntry("Part I: Foundations", None, None, level=1)
    # Level 5 after 1 clamped to 2.
    assert entries[1] == TocEntry("Chapter 1: Ratio", 1, None, level=2)
    # Level 4 after 2 clamped to 3.
    assert entries[2] == TocEntry("1.1 Definitions", 5, None, level=3)
    # Level 2 stays valid after level 3; non-monotonic page 3 kept with warning.
    assert entries[3] == TocEntry("Chapter 2: Backtrack", 3, None, level=2)


def test_vlm_extractor_http_request_mock(monkeypatch) -> None:
    captured: dict[str, object] = {}
    auth_headers: list[str | None] = []

    class _FakeResponse:
        def __enter__(self) -> _FakeResponse:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            payload = {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                [
                                    {"title": "Chapter 1", "printed_page": 1, "level": 1},
                                    {"title": "Section 1.1", "printed_page": 4, "level": 2},
                                ]
                            )
                        }
                    }
                ]
            }
            return json.dumps(payload).encode("utf-8")

    def _fake_urlopen(req, timeout: float = 0.0):
        captured["url"] = req.full_url
        auth_headers.append(req.headers.get("Authorization"))
        captured["body"] = json.loads(req.data.decode("utf-8"))
        captured["timeout"] = timeout
        return _FakeResponse()

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)

    img = np.full((2400, 1800, 3), 240, dtype=np.uint8)
    cfg = TocConfig(
        toc_pages="1",
        method="vlm",
        vlm_url="https://api.example.com/v1/",
        vlm_model="vision-test",
        vlm_api_key="secret-key",
    )
    entries = VlmTocExtractor().extract([img], cfg)

    assert captured["url"] == "https://api.example.com/v1/chat/completions"
    assert auth_headers == ["Bearer secret-key"]
    assert [e.title for e in entries] == ["Chapter 1", "Section 1.1"]

    # OPENAI_API_KEY is only ever sent to api.openai.com.
    monkeypatch.delenv("CLEAN_SCAN_VLM_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret")
    cfg.vlm_api_key = None
    VlmTocExtractor().extract([img], cfg)
    cfg.vlm_url = "https://api.openai.com/v1"
    VlmTocExtractor().extract([img], cfg)
    assert auth_headers[1:] == [None, "Bearer openai-secret"]


def test_ocr_line_grouping_dot_leaders_and_indentation() -> None:
    tsv = "\n".join(
        [
            "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext",
            "5\t1\t1\t1\t1\t1\t60\t100\t70\t20\t95\tPART",
            "5\t1\t1\t1\t1\t2\t140\t102\t20\t20\t95\tI",
            "5\t1\t1\t1\t2\t1\t110\t150\t90\t18\t95\tPreface",
            "5\t1\t1\t1\t2\t2\t210\t151\t250\t18\t95\t.......",
            "5\t1\t1\t1\t2\t3\t480\t150\t25\t18\t95\tiv",
            "5\t1\t1\t1\t3\t1\t110\t200\t100\t18\t95\tChapter",
            "5\t1\t1\t1\t3\t2\t220\t200\t20\t18\t95\t1",
            "5\t1\t1\t1\t3\t3\t250\t201\t200\t18\t95\t........",
            "5\t1\t1\t1\t3\t4\t470\t200\t25\t18\t95\t1",
            "5\t1\t1\t1\t4\t1\t170\t250\t90\t18\t95\t1.1",
            "5\t1\t1\t1\t4\t2\t270\t250\t90\t18\t95\tBasics",
            "5\t1\t1\t1\t4\t3\t370\t251\t100\t18\t95\t.....",
            "5\t1\t1\t1\t4\t4\t480\t250\t20\t18\t95\t7",
        ]
    )
    words: list[WordBox] = parse_tesseract_tsv(tsv, page_width=600.0)
    lines = group_words_into_lines(words)
    entries = extract_lines_to_toc([lines])

    assert len(entries) == 4
    # "PART I" keeps its structural Roman numeral.
    assert entries[0] == TocEntry("PART I", None, None, level=1)
    assert entries[1] == TocEntry("Preface", None, None, level=2)
    assert entries[2] == TocEntry("Chapter 1", 1, None, level=2)
    assert entries[3] == TocEntry("1.1 Basics", 7, None, level=3)
    assert parse_toc_line("Chapter II ..... 14") == ("Chapter II", 14)


def test_ocr_missing_tesseract_raises_value_error(monkeypatch) -> None:
    monkeypatch.setattr("shutil.which", lambda _: None)
    img = np.full((200, 200, 3), 255, dtype=np.uint8)
    with pytest.raises(ValueError, match="tesseract"):
        OcrTocExtractor().extract([img], TocConfig(toc_pages="1", method="ocr"))


def test_export_and_apply_toc_roundtrip(tmp_path: Path) -> None:
    entries = [
        TocEntry("Part I", None, None, level=1),
        TocEntry("Chapter 1: Ratio", 1, None, level=2),
        TocEntry("1.1 Definitions", 4, 9, level=3),
        TocEntry("Appendix", None, 12, level=2),
    ]

    json_path = tmp_path / "toc.json"
    export_toc(entries, json_path)
    assert load_toc(json_path) == entries

    txt_path = tmp_path / "toc.txt"
    export_toc(entries, txt_path)
    loaded_txt = load_toc(txt_path)
    assert loaded_txt[0] == TocEntry("Part I", None, None, level=1)
    assert loaded_txt[1] == TocEntry("Chapter 1: Ratio", 1, None, level=2)
    assert loaded_txt[2] == TocEntry("1.1 Definitions", 4, None, level=3)
    assert loaded_txt[3] == TocEntry("Appendix", None, 12, level=2)


def test_pikepdf_outline_injection_and_lossless_streams(tmp_path: Path) -> None:
    pdf_path = _make_mixed_compressed_pdf(tmp_path, num_pages=8)

    with pikepdf.open(pdf_path) as before:
        im0_before = _first_image(before.pages[0])
        im1_before = _first_image(before.pages[1])
        raw_p0 = im0_before.obj.read_raw_bytes()
        raw_p1 = im1_before.obj.read_raw_bytes()

    entries = [
        TocEntry("Part I", 1, None, level=1),
        TocEntry("Chapter 1", 2, None, level=2),
        TocEntry("Section 1.1", 4, None, level=3),
        TocEntry("Out of Range", 50, None, level=2),
    ]

    out_pdf = tmp_path / "bookmarked.pdf"
    with pytest.warns(UserWarning, match="Skipping out-of-range"):
        resolved = inject_bookmarks(pdf_path, entries, out_pdf, body_start_page=3)

    assert len(resolved) == 3
    assert [e.pdf_page for e in resolved] == [3, 4, 6]

    with pikepdf.open(out_pdf) as after:
        # Page image streams are preserved byte-for-byte without re-encoding.
        im0_after = _first_image(after.pages[0])
        im1_after = _first_image(after.pages[1])
        assert im0_after.obj.read_raw_bytes() == raw_p0
        assert im1_after.obj.read_raw_bytes() == raw_p1
        assert im0_after.filters == ["/CCITTFaxDecode"]
        assert im1_after.filters == ["/DCTDecode"]

        with after.open_outline() as outline:
            assert len(outline.root) == 1
            part = outline.root[0]
            assert part.title == "Part I"
            assert _dest_page_obj(part) == after.pages[2].obj
            assert len(part.children) == 1
            chap = part.children[0]
            assert chap.title == "Chapter 1"
            assert _dest_page_obj(chap) == after.pages[3].obj
            assert len(chap.children) == 1
            sec = chap.children[0]
            assert sec.title == "Section 1.1"
            assert _dest_page_obj(sec) == after.pages[5].obj


def test_combined_pipeline_and_standalone_cli_with_toc(tmp_path: Path, monkeypatch) -> None:
    # 1. Combined cleaning + ToC extraction with split-spreads (2 spreads -> 4 pages).
    in_pdf = tmp_path / "spreads.pdf"
    doc = pdfium.PdfDocument.new()
    try:
        for _ in range(2):
            img = Image.new("RGB", (600, 360), (242, 238, 230))
            draw = ImageDraw.Draw(img)
            for y in range(40, 320, 28):
                draw.line([(40, y), (250, y)], fill=(25, 25, 25), width=3)
                draw.line([(350, y), (560, y)], fill=(25, 25, 25), width=3)
            buf = BytesIO()
            img.save(buf, format="JPEG", quality=92)
            buf.seek(0)
            page = doc.new_page(600, 360)
            pimg = pdfium.PdfImage.new(doc)
            pimg.load_jpeg(buf, autoclose=False)
            pimg.set_matrix(pdfium.PdfMatrix().scale(600, 360))
            page.insert_obj(pimg)
            page.gen_content()
            page.close()
        doc.save(in_pdf)
    finally:
        doc.close()

    stub = _StubTocExtractor(
        [
            TocEntry("Contents", None, 1, level=1),
            TocEntry("Chapter 1", 1, None, level=1),
        ]
    )
    out_cleaned = tmp_path / "cleaned_toc.pdf"
    exported_toc = tmp_path / "exported.json"
    cfg = PipelineConfig(
        input_pdf=in_pdf,
        output_pdf=out_cleaned,
        dpi=100,
        split_spreads=True,
        dewarp="off",
        tile_size=256,
        tile_overlap=32,
        binarize="sauvola",
        workers=2,
        # Input spread 2 becomes output pages 3-4, so printed page 1 lands on output page 3.
        toc=TocConfig(toc_pages="1", body_start_page=2, export_toc=exported_toc),
    )
    metas, _ = run_pipeline(cfg, restorer=_IdentityRestorer(), toc_extractor=stub)
    assert len(metas) == 4
    # Spread 1 produced 2 logical cleaned ToC pages passed to extractor.
    assert stub.seen_pages == 2
    assert exported_toc.is_file()
    exported_entries = load_toc(exported_toc)
    assert exported_entries == [
        TocEntry("Contents", None, 1, level=1),
        TocEntry("Chapter 1", 1, 3, level=1),
    ]

    with pikepdf.open(out_cleaned) as pk, pk.open_outline() as outline:
        assert [it.title for it in outline.root] == ["Contents", "Chapter 1"]
        assert _dest_page_obj(outline.root[1]) == pk.pages[2].obj

    # 2. Standalone CLI: `clean-scan index ... --apply-toc` and validation.
    runner = CliRunner()
    standalone_out = tmp_path / "standalone_indexed.pdf"
    res = runner.invoke(
        main,
        [
            "index",
            str(out_cleaned),
            str(standalone_out),
            "--apply-toc",
            str(exported_toc),
            "--page-offset",
            "1",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "Injected 2 ToC bookmark(s)" in res.output
    assert standalone_out.is_file()

    # Invalid: both --body-start and --page-offset
    bad = runner.invoke(
        main,
        [
            "index",
            str(out_cleaned),
            "--toc-pages",
            "1",
            "--body-start",
            "2",
            "--page-offset",
            "1",
        ],
    )
    assert bad.exit_code == 2
    assert "not both" in bad.output

    # Invalid on clean command: --body-start without --toc-pages or --apply-toc
    bad_clean = runner.invoke(main, [str(in_pdf), "--body-start", "2"])
    assert bad_clean.exit_code == 2
    assert "Provide --toc-pages or --apply-toc" in bad_clean.output

    # Verify index_pdf export-and-exit when output_pdf is None
    export_only = tmp_path / "only.txt"
    exported_entries = index_pdf(
        out_cleaned,
        None,
        TocConfig(toc_pages="1", export_toc=export_only),
        dpi=100,
        extractor=stub,
    )
    assert len(exported_entries) == 2
    assert export_only.is_file()


def test_apply_toc_reread_on_rerun_and_body_start_counts_input_pages(tmp_path: Path) -> None:
    in_pdf = _make_mixed_compressed_pdf(tmp_path, num_pages=4)
    toc_file = tmp_path / "toc.json"
    export_toc([TocEntry("Old title", 1, None, level=1)], toc_file)
    out_pdf = tmp_path / "out.pdf"
    cfg = PipelineConfig(
        input_pdf=in_pdf,
        output_pdf=out_pdf,
        pages="2-4",
        dpi=72,
        dewarp="off",
        tile_size=256,
        tile_overlap=32,
        keep_temp=True,
        work_dir=tmp_path / "work",
        workers=1,
        toc=TocConfig(apply_toc=toc_file, body_start_page=3),
    )
    run_pipeline(cfg, restorer=_IdentityRestorer())
    with pikepdf.open(out_pdf) as pk, pk.open_outline() as outline:
        assert [it.title for it in outline.root] == ["Old title"]
        # Input page 3 is output page 2 once --pages drops input page 1.
        assert _dest_page_obj(outline.root[0]) == pk.pages[1].obj

    # An edited ToC file must reach the bookmarks on the next run, not a cached copy.
    export_toc([TocEntry("New title", 1, None, level=1)], toc_file)
    cfg.resume = True
    run_pipeline(cfg, restorer=_IdentityRestorer())
    with pikepdf.open(out_pdf) as pk, pk.open_outline() as outline:
        assert [it.title for it in outline.root] == ["New title"]

    assert cfg.toc is not None
    cfg.toc.body_start_page = 1
    with pytest.raises(ValueError, match="--body-start must fall within"):
        run_pipeline(cfg, restorer=_IdentityRestorer())


def test_vlm_whitespace_crop_grayscale_and_1280_cap() -> None:
    # 2400x2000 BGR image with huge white outer margins and a 400x300 dark block in center.
    img = np.full((2400, 2000, 3), 255, dtype=np.uint8)
    img[1000:1300, 800:1200] = (30, 80, 160)

    data_url = _prepare_vlm_image(img)[0]
    assert data_url.startswith("data:image/jpeg;base64,")
    raw_bytes = base64.b64decode(data_url.split(",", 1)[1])
    decoded = Image.open(BytesIO(raw_bytes))
    # Tight-cropped to ~(400+32, 300+32) = (432, 332) and grayscale ('L').
    assert decoded.mode == "L"
    assert decoded.size == (432, 332)

    # Large content (> 1280) is scaled down so long edge <= 1280.
    tall = np.full((2560, 1600, 3), 255, dtype=np.uint8)
    tall[50:2500, 50:1550] = 40
    tall_url = _prepare_vlm_image(tall)[0]
    tall_bytes = base64.b64decode(tall_url.split(",", 1)[1])
    tall_img = Image.open(BytesIO(tall_bytes))
    assert max(tall_img.size) == 1280
    assert tall_img.mode == "L"


def test_vlm_compact_tuple_and_legacy_dict_parsing() -> None:
    compact = '[["Part I", null, 1], ["Chapter 1", 1, 2], ["1.1 Intro", "3", 5]]'
    entries = parse_vlm_json_response(compact)
    assert entries == [
        TocEntry("Part I", None, None, level=1),
        TocEntry("Chapter 1", 1, None, level=2),
        TocEntry("1.1 Intro", 3, None, level=3),
    ]

    legacy = '[{"title": "Chapter 1", "printed_page": 2, "level": 1}]'
    assert parse_vlm_json_response(legacy) == [TocEntry("Chapter 1", 2, None, level=1)]

    unescaped_latex = r'[["Surds \sqrt{a} + \frac{1}{2}", 12, 1]]'
    assert parse_vlm_json_response(unescaped_latex) == [TocEntry("Surds √a + ½", 12, None, level=1)]


def test_vlm_adaptive_chunking_carryover_and_default_model(monkeypatch) -> None:
    requests_seen: list[dict[str, Any]] = []
    chunk_responses = [
        [
            ["Part I", None, 1],
            ["Ch 1", 1, 2],
            ["Sec 1.1", 3, 3],
            ["Sec 1.2", 5, 3],
        ],
        [
            ["Sec 1.3", 8, 3],
            ["Ch 2", 10, 2],
        ],
    ]

    class _ChunkResponse:
        def __init__(self, idx: int) -> None:
            self._idx = idx

        def __enter__(self) -> _ChunkResponse:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps(
                {"choices": [{"message": {"content": json.dumps(chunk_responses[self._idx])}}]}
            ).encode("utf-8")

    def _fake_urlopen(req, timeout: float = 0.0):
        del timeout
        body = json.loads(req.data.decode("utf-8"))
        req_idx = len(requests_seen)
        requests_seen.append(body)
        # On 32768 context test, merge into single response.
        if req_idx >= len(chunk_responses):
            req_idx = 0
        return _ChunkResponse(req_idx)

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)

    # Each image ~900x1280 -> ~1582 estimated vision tokens (> half of 2252 image budget at 4096).
    pages = []
    for _ in range(2):
        im = np.full((1600, 1100, 3), 255, dtype=np.uint8)
        im[50:1550, 50:1050] = 50
        pages.append(im)

    # 1. Default 4096 context -> splits into 2 requests (1 page each) + carryover of last 3 entries.
    entries_4k = VlmTocExtractor().extract(pages, TocConfig(toc_pages="1-2", vlm_max_context=4096))
    assert len(requests_seen) == 2
    assert requests_seen[0]["model"] == DEFAULT_VLM_MODEL == "qwen3-vl:4b"
    chunk1_imgs = [
        p for p in requests_seen[0]["messages"][1]["content"] if p["type"] == "image_url"
    ]
    chunk2_imgs = [
        p for p in requests_seen[1]["messages"][1]["content"] if p["type"] == "image_url"
    ]
    assert len(chunk1_imgs) == 1
    assert len(chunk2_imgs) == 1

    # Last 3 entries from chunk 1 carried into chunk 2 prompt (not all 4).
    chunk2_text = requests_seen[1]["messages"][1]["content"][0]["text"]
    assert "Part I" not in chunk2_text
    assert "Ch 1" in chunk2_text
    assert "Sec 1.1" in chunk2_text
    assert "Sec 1.2" in chunk2_text
    assert len(entries_4k) == 6

    # 2. Large 32768 context -> batches both pages into 1 request.
    requests_seen.clear()
    VlmTocExtractor().extract(pages, TocConfig(toc_pages="1-2", vlm_max_context=32768))
    assert len(requests_seen) == 1
    batched_imgs = [
        p for p in requests_seen[0]["messages"][1]["content"] if p["type"] == "image_url"
    ]
    assert len(batched_imgs) == 2


def test_vlm_http_400_context_overflow_split_and_downscale_retry(monkeypatch) -> None:
    call_log: list[tuple[int, int]] = []

    class _OkResp:
        def __init__(self, content: str) -> None:
            self._content = content

        def __enter__(self) -> _OkResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps({"choices": [{"message": {"content": self._content}}]}).encode(
                "utf-8"
            )

    def _fake_urlopen(req, timeout: float = 0.0):
        del timeout
        body = json.loads(req.data.decode("utf-8"))
        img_parts = [p for p in body["messages"][1]["content"] if p["type"] == "image_url"]
        first_url = img_parts[0]["image_url"]["url"]
        raw = base64.b64decode(first_url.split(",", 1)[1])
        w, h = Image.open(BytesIO(raw)).size
        call_log.append((len(img_parts), max(w, h)))

        # Fail any multi-page batch or full-1280 single page with HTTP 400 context overflow.
        if len(img_parts) > 1 or max(w, h) >= 1200:
            err_body = BytesIO(b'{"error": "maximum context length exceeded"}')
            raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", {}, err_body)  # type: ignore[arg-type]

        return _OkResp(json.dumps([[f"Item {len(call_log)}", len(call_log), 1]]))

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)

    pages = []
    for _ in range(2):
        im = np.full((1400, 1000, 3), 255, dtype=np.uint8)
        im[20:1380, 20:980] = 40
        pages.append(im)

    entries = VlmTocExtractor().extract(pages, TocConfig(toc_pages="1-2", vlm_max_context=32768))
    # Call 1: 2 pages @ 1280 -> HTTP 400 -> split into two 1-page chunks.
    # Each 1-page chunk fails @ 1280 -> downscaled 0.75x (~960) -> succeeds!
    assert call_log[0] == (2, 1280)
    assert any(n == 1 and edge <= 960 for n, edge in call_log)
    assert len(entries) == 2


def test_index_non_destructive_default_and_clear_toc(tmp_path: Path) -> None:
    raw_pdf = _make_mixed_compressed_pdf(tmp_path, num_pages=4)
    toc_file = tmp_path / "toc.json"
    export_toc([TocEntry("Chapter 1", 1, None, level=1)], toc_file)

    runner = CliRunner()
    # Default index output writes <stem>_indexed.pdf without modifying source PDF.
    res = runner.invoke(main, ["index", str(raw_pdf), "--apply-toc", str(toc_file)])
    assert res.exit_code == 0, res.output
    expected_indexed = tmp_path / "cleaned_book_indexed.pdf"
    assert expected_indexed.is_file()
    assert f"-> {expected_indexed}" in res.output

    with pikepdf.open(raw_pdf) as src, src.open_outline() as src_outline:
        assert len(src_outline.root) == 0

    with pikepdf.open(expected_indexed) as idx_pk, idx_pk.open_outline() as idx_outline:
        assert [it.title for it in idx_outline.root] == ["Chapter 1"]

    # clear_bookmarks + --clear-toc strips outline and preserves streams, defaulting to <stem>_notoc.pdf.
    with pikepdf.open(expected_indexed) as before:
        raw_stream_p0 = _first_image(before.pages[0]).obj.read_raw_bytes()

    clear_res = runner.invoke(main, ["index", str(expected_indexed), "--clear-toc"])
    assert clear_res.exit_code == 0, clear_res.output
    expected_notoc = tmp_path / "cleaned_book_indexed_notoc.pdf"
    assert expected_notoc.is_file()
    assert f"Cleared ToC bookmarks -> {expected_notoc}" in clear_res.output

    with pikepdf.open(expected_notoc) as cleared, cleared.open_outline() as cleared_outline:
        assert len(cleared_outline.root) == 0
        assert _first_image(cleared.pages[0]).obj.read_raw_bytes() == raw_stream_p0

    # Also test direct clear_bookmarks helper into custom path.
    custom_notoc = tmp_path / "custom_notoc.pdf"
    clear_bookmarks(expected_indexed, custom_notoc)
    with pikepdf.open(custom_notoc) as custom_pk, custom_pk.open_outline() as custom_outline:
        assert len(custom_outline.root) == 0

    # Conflicting flags with --clear-toc are rejected.
    for bad_flag in (
        ["--toc-pages", "1"],
        ["--apply-toc", str(toc_file)],
        ["--export-toc", "x.txt"],
    ):
        bad = runner.invoke(main, ["index", str(expected_indexed), "--clear-toc", *bad_flag])
        assert bad.exit_code == 2
        assert "--clear-toc cannot be combined" in bad.output


def test_vlm_timeout_splits_multipage_chunk_and_raises_value_error(monkeypatch) -> None:
    pages = [np.full((400, 300, 3), 255, dtype=np.uint8) for _ in range(2)]
    for im in pages:
        im[50:350, 50:250] = 40

    class _OkResp:
        def __init__(self, txt: str) -> None:
            self._txt = txt

        def __enter__(self) -> _OkResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps({"choices": [{"message": {"content": self._txt}}]}).encode("utf-8")

    calls: list[int] = []

    def _split_on_timeout(req, timeout: float = 0.0):
        del timeout
        body = json.loads(req.data.decode("utf-8"))
        n_imgs = sum(1 for p in body["messages"][1]["content"] if p["type"] == "image_url")
        calls.append(n_imgs)
        if n_imgs > 1:
            raise TimeoutError("timed out")
        return _OkResp(json.dumps([[f"Ch {len(calls)}", len(calls), 1]]))

    monkeypatch.setattr("urllib.request.urlopen", _split_on_timeout)
    entries = VlmTocExtractor().extract(pages, TocConfig(toc_pages="1-2", vlm_max_context=32768))
    assert calls == [2, 1, 1]
    assert len(entries) == 2

    def _always_timeout(req, timeout: float = 0.0):
        del req, timeout
        raise TimeoutError("timed out")

    monkeypatch.setattr("urllib.request.urlopen", _always_timeout)
    with pytest.raises(ValueError, match="timed out"):
        VlmTocExtractor().extract(pages[:1], TocConfig(toc_pages="1", vlm_max_context=4096))


def test_vlm_strips_reasoning_effort_when_rejected(monkeypatch) -> None:
    seen_has_effort: list[bool] = []

    class _OkResp:
        def __enter__(self) -> _OkResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps({"choices": [{"message": {"content": '[["Ch 1", 1, 1]]'}}]}).encode(
                "utf-8"
            )

    def _reject_effort(req, timeout: float = 0.0):
        del timeout
        body = json.loads(req.data.decode("utf-8"))
        has_eff = "reasoning_effort" in body
        seen_has_effort.append(has_eff)
        if has_eff:
            err = BytesIO(b'{"error": "Unsupported parameter: reasoning_effort"}')
            raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", {}, err)  # type: ignore[arg-type]
        return _OkResp()

    monkeypatch.setattr("urllib.request.urlopen", _reject_effort)
    img = np.full((300, 300, 3), 255, dtype=np.uint8)
    img[50:250, 50:250] = 40
    entries = VlmTocExtractor().extract([img], TocConfig(toc_pages="1"))
    assert seen_has_effort == [True, False]
    assert entries == [TocEntry("Ch 1", 1, None, level=1)]


def test_normalize_math_title_unicode_and_fallbacks() -> None:
    assert (
        normalize_math_title(
            r"\frac{a}{b} = \left( \frac{p a^n + q c^n}{p b^n + q d^n} \right)^{\frac{1}{n}}"
        )
        == "a/b = ((p aⁿ + q cⁿ) / (p bⁿ + q dⁿ))^(1/n)"
    )
    assert (
        normalize_math_title(
            r"If 1 > x > y > 0, \sqrt[x]{\frac{1+x}{1-x}} > \sqrt[y]{\frac{1+y}{1-y}}"
        )
        == "If 1 > x > y > 0, ˣ√((1+x)/(1-x)) > ʸ√((1+y)/(1-y))"
    )
    assert (
        normalize_math_title(r"\sqrt{-a} \times \sqrt{-b} = -\sqrt{ab}")
        == "√(-a) \u00d7 √(-b) = -√(ab)"
    )
    assert normalize_math_title(r"\frac{f'(x)}{f(x)} + \Sigma \frac{1}{n(\log n)^p}") == (
        "f'(x)/f(x) + Σ 1 / (n(log n)ᵖ)"
    )
    assert normalize_math_title(r"log_a b \times log_b a = 1; Lim \frac{u_n}{u_{n-1}}") == (
        "logₐ b \u00d7 log_b a = 1; Lim uₙ/uₙ₋₁"
    )
    assert (
        normalize_math_title(r"System \begin{bmatrix} a & b \\ c & d \end{bmatrix}")
        == "System [matrix]"
    )
    assert (
        normalize_math_title("snake_case_identifier remains intact")
        == "snake_case_identifier remains intact"
    )


def test_index_export_populates_pdf_page_and_normalizes_applied_bookmarks(tmp_path: Path) -> None:
    pdf_path = tmp_path / "book.pdf"
    doc = pdfium.PdfDocument.new()
    try:
        for _ in range(10):
            doc.new_page(200, 300).close()
        doc.save(pdf_path)
    finally:
        doc.close()

    exported = tmp_path / "toc.json"
    stub = _StubTocExtractor(
        [
            TocEntry("Contents", None, 2, level=1),
            TocEntry("Ch 1", 1, None, level=1),
            TocEntry(r"Surds \sqrt[n]{a} \pm \sqrt[n]{b}", 3, None, level=2),
        ]
    )
    entries = index_pdf(
        pdf_path,
        None,
        TocConfig(toc_pages="2", body_start_page=6, export_toc=exported),
        extractor=stub,
    )
    assert entries == [
        TocEntry("Contents", None, 2, level=1),
        TocEntry("Ch 1", 1, 6, level=1),
        TocEntry("Surds ⁿ√a ± ⁿ√b", 3, 8, level=2),
    ]
    loaded = load_toc(exported)
    assert [e.pdf_page for e in loaded] == [2, 6, 8]

    # Applying an already-exported JSON (even containing raw LaTeX) requires no offset flag
    # and normalizes titles when injecting bookmarks.
    legacy_json = tmp_path / "legacy_toc.json"
    export_toc(
        [
            TocEntry("Contents", None, 2, level=1),
            TocEntry("Ch 1", 1, 6, level=1),
            TocEntry(r"Surds \sqrt[n]{a} \pm \sqrt[n]{b}", 3, 8, level=2),
        ],
        legacy_json,
    )
    applied_pdf = tmp_path / "applied.pdf"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        index_pdf(pdf_path, applied_pdf, TocConfig(toc_pages="", apply_toc=legacy_json))
    assert caught == []

    with pikepdf.open(applied_pdf) as pk, pk.open_outline() as outline:
        assert outline.root[1].title == "Ch 1"
        assert _dest_page_obj(outline.root[1]) == pk.pages[5].obj
        assert outline.root[1].children[0].title == "Surds ⁿ√a ± ⁿ√b"
        assert _dest_page_obj(outline.root[1].children[0]) == pk.pages[7].obj


def test_index_adds_contents_shifts_chapter_levels_and_fills_heading_pages(tmp_path: Path) -> None:
    pdf_path = tmp_path / "book_multi.pdf"
    doc = pdfium.PdfDocument.new()
    try:
        for _ in range(30):
            doc.new_page(200, 300).close()
        doc.save(pdf_path)
    finally:
        doc.close()

    # Raw extraction like a textbook without Parts: all Chapters emitted at level=2 with
    # printed_page=None, and their sections emitted at level=3 with printed_page set.
    stub = _StubTocExtractor(
        [
            TocEntry("CHAPTER I. RATIO.", None, None, level=2),
            TocEntry("Commensurable quantities", 2, None, level=3),
            TocEntry("Ratio of inequality", 3, None, level=3),
            TocEntry("CHAPTER II. PROPORTION.", None, None, level=2),
            TocEntry("Definitions", 13, None, level=3),
        ]
    )
    exported = tmp_path / "toc_auto.json"
    out_pdf = tmp_path / "book_auto_indexed.pdf"
    entries = index_pdf(
        pdf_path,
        out_pdf,
        TocConfig(toc_pages="3-5", body_start_page=10, export_toc=exported),
        extractor=stub,
    )
    assert entries == [
        TocEntry("Contents", None, 3, level=1),
        TocEntry("CHAPTER I. RATIO.", None, 11, level=1),
        TocEntry("Commensurable quantities", 2, 11, level=2),
        TocEntry("Ratio of inequality", 3, 12, level=2),
        TocEntry("CHAPTER II. PROPORTION.", None, 22, level=1),
        TocEntry("Definitions", 13, 22, level=2),
    ]
    assert load_toc(exported) == entries

    with pikepdf.open(out_pdf) as pk, pk.open_outline() as outline:
        assert [it.title for it in outline.root] == [
            "Contents",
            "CHAPTER I. RATIO.",
            "CHAPTER II. PROPORTION.",
        ]
        assert _dest_page_obj(outline.root[0]) == pk.pages[2].obj
        assert _dest_page_obj(outline.root[1]) == pk.pages[10].obj
        assert _dest_page_obj(outline.root[2]) == pk.pages[21].obj
