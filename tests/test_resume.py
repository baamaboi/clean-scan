"""Unit and integration tests for the JSONL state log, pause/resume, and smart invalidation."""

from __future__ import annotations

import json
import sys
import threading
import time
import warnings
from io import BytesIO
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
import pytest
from click.testing import CliRunner
from PIL import Image, ImageDraw

from clean_scan.cli import main
from clean_scan.models import PageMetadata, PipelineConfig
from clean_scan.pipeline import run_pipeline
from clean_scan.state import (
    JsonlStateStore,
    PipelinePausedError,
    ProgressEvent,
    build_run_header,
    validate_resume_header,
    verify_run_state_artifacts,
)


class _IdentityRestorer:
    def restore_global_illumination(self, img_bgr: np.ndarray) -> np.ndarray:
        return img_bgr

    def restore_tiles(self, tiles_bgr: list[np.ndarray]) -> list[np.ndarray]:
        return tiles_bgr


def _make_pdf(path: Path, num_pages: int = 4, *, spreads: bool = False) -> None:
    doc = pdfium.PdfDocument.new()
    try:
        size = (560, 340) if spreads else (260, 340)
        for idx in range(num_pages):
            img = Image.new("RGB", size, (242, 238, 230))
            draw = ImageDraw.Draw(img)
            if spreads:
                for y in range(40, 300, 30):
                    draw.line([(40, y), (220, y)], fill=(20, 20, 20), width=3)
                    draw.line([(330, y), (520, y)], fill=(20, 20, 20), width=3)
            else:
                for y in range(40, 300, 30):
                    draw.line([(30, y), (220, y - (idx % 3))], fill=(20, 20, 20), width=3)
            buf = BytesIO()
            img.save(buf, format="JPEG", quality=92)
            buf.seek(0)
            page = doc.new_page(*size)
            pimg = pdfium.PdfImage.new(doc)
            pimg.load_jpeg(buf, autoclose=False)
            pimg.set_matrix(pdfium.PdfMatrix().scale(*size))
            page.insert_obj(pimg)
            page.gen_content()
            page.close()
        doc.save(path)
    finally:
        doc.close()


def test_jsonl_state_store_replay_truncated_tail_and_artifact_verify(tmp_path: Path) -> None:
    work_dir = tmp_path / "work"
    seg_dir = work_dir / "segmented"
    enc_dir = work_dir / "encoded"
    seg_dir.mkdir(parents=True)
    enc_dir.mkdir(parents=True)

    seg0 = seg_dir / "page_00000.png"
    seg1 = seg_dir / "page_00001.png"
    enc0 = enc_dir / "page_00000.tiff"
    seg0.write_bytes(b"png0")
    seg1.write_bytes(b"png1")
    enc0.write_bytes(b"tiff0")

    state_file = work_dir / "state.jsonl"
    store = JsonlStateStore(state_file, work_dir=work_dir)
    store.write_header({"version": 1, "pass1": {"dpi": 300}, "pass2": {"margins": 0.5}})
    store.record_pass1_source_page(
        0, [PageMetadata(page_index=0, source_page_index=0, segmented_path=seg0, is_binary=True)]
    )
    store.record_pass1_source_page(
        1, [PageMetadata(page_index=1, source_page_index=1, segmented_path=seg1, is_binary=True)]
    )
    store.record_pass2_page(0, enc0, "tiff_g4")

    # Simulate SIGKILL mid-write leaving a truncated final JSONL line.
    with state_file.open("a", encoding="utf-8") as f:
        f.write('{"type": "pass2_page", "page_index": 1')

    with pytest.warns(UserWarning, match="Ignoring truncated trailing line"):
        replayed = store.load_state()
    assert sorted(replayed.pass1_by_source) == [0, 1]
    assert replayed.pass1_by_source[0][0].segmented_path == seg0
    assert list(replayed.pass2_completed) == [0]

    # The partial line was cut, so the next append lands on its own line and replays cleanly.
    store.record_pass2_page(1, enc_dir / "page_00001.tiff", "tiff_g4")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert sorted(store.load_state().pass2_completed) == [0, 1]

    # Verify stored paths use relative coordinates inside work_dir.
    raw_lines = state_file.read_text(encoding="utf-8").splitlines()
    assert json.loads(raw_lines[1])["metas"][0]["segmented_path"] == "segmented/page_00000.png"

    # Deleting seg1 on disk invalidates source page 1 when verifying artifacts.
    seg1.unlink()
    verify_run_state_artifacts(replayed)
    assert sorted(replayed.pass1_by_source) == [0]

    # Corrupt middle line fails cleanly with ValueError.
    corrupt = work_dir / "corrupt.jsonl"
    corrupt.write_text('{"type": "header", "data": {}}\n{broken\n{"type": "phase", "phase": "x"}\n')
    with pytest.raises(ValueError, match="Corrupt record"):
        JsonlStateStore(corrupt).load_state()


def test_smart_invalidation_and_pass1_reuse_when_only_pass2_changes(tmp_path: Path) -> None:
    in_pdf = tmp_path / "book.pdf"
    out_pdf = tmp_path / "out.pdf"
    _make_pdf(in_pdf, num_pages=2)

    work_dir = tmp_path / "work"
    cfg_a = PipelineConfig(
        input_pdf=in_pdf,
        output_pdf=out_pdf,
        dpi=100,
        dewarp="off",
        deblur="off",
        tile_size=256,
        tile_overlap=32,
        margins=0.25,
        keep_temp=True,
        work_dir=work_dir,
        workers=2,
    )
    run_pipeline(cfg_a, restorer=_IdentityRestorer())

    # Change ONLY Pass 2 option (margins); Pass 1 must be skipped cleanly on resume.
    class _ForbiddenRestorer:
        def restore_global_illumination(self, img_bgr: np.ndarray) -> np.ndarray:
            raise AssertionError("Pass 1 should have been reused!")

        def restore_tiles(self, tiles_bgr: list[np.ndarray]) -> list[np.ndarray]:
            raise AssertionError("Pass 1 should have been reused!")

    cfg_b = PipelineConfig(
        input_pdf=in_pdf,
        output_pdf=out_pdf,
        dpi=100,
        dewarp="off",
        deblur="off",
        tile_size=256,
        tile_overlap=32,
        margins=0.75,
        resume=True,
        keep_temp=True,
        work_dir=work_dir,
        workers=2,
    )
    events: list[ProgressEvent] = []
    metas_b, canvas_b = run_pipeline(
        cfg_b,
        restorer=_ForbiddenRestorer(),
        progress_callback=events.append,
    )
    assert len(metas_b) == 2
    assert canvas_b.margin_px == 75
    assert any(ev.phase == "pass1" and "Resumed" in ev.message for ev in events)

    # Change Pass 1 config (dpi) -> ValueError without --force-restart.
    cfg_bad_p1 = PipelineConfig(
        input_pdf=in_pdf,
        output_pdf=out_pdf,
        dpi=150,
        dewarp="off",
        deblur="off",
        resume=True,
        work_dir=work_dir,
    )
    with pytest.raises(ValueError, match="Pass 1 settings changed"):
        run_pipeline(cfg_bad_p1, restorer=_IdentityRestorer())

    # Validate input PDF change invalidates cleanly too.
    h1 = build_run_header(cfg_b)
    h2 = build_run_header(cfg_b)
    h2["input_fingerprint"]["size"] += 10
    with pytest.raises(ValueError, match="Input PDF changed"):
        validate_resume_header(h1, h2)


def test_cancel_event_pause_and_resume_completes_identically_with_spreads(tmp_path: Path) -> None:
    in_pdf = tmp_path / "spread_book.pdf"
    out_pdf = tmp_path / "resumed.pdf"
    _make_pdf(in_pdf, num_pages=4, spreads=True)

    cancel_event = threading.Event()
    seen_pass1 = 0

    class _SlowRestorer:
        def restore_global_illumination(self, img_bgr: np.ndarray) -> np.ndarray:
            time.sleep(0.03)
            return img_bgr

        def restore_tiles(self, tiles_bgr: list[np.ndarray]) -> list[np.ndarray]:
            return tiles_bgr

    def _on_progress(ev: ProgressEvent) -> None:
        nonlocal seen_pass1
        if ev.phase == "pass1":
            seen_pass1 = ev.completed
            if ev.completed >= 1:
                cancel_event.set()

    cfg_pause = PipelineConfig(
        input_pdf=in_pdf,
        output_pdf=out_pdf,
        dpi=100,
        split_spreads=True,
        dewarp="off",
        deblur="off",
        tile_size=256,
        tile_overlap=32,
        workers=1,
    )
    with pytest.raises(PipelinePausedError) as exc_info:
        run_pipeline(
            cfg_pause,
            restorer=_SlowRestorer(),
            cancel_event=cancel_event,
            progress_callback=_on_progress,
        )

    assert seen_pass1 >= 1
    assert not out_pdf.exists()
    work_dir = exc_info.value.work_dir
    assert work_dir is not None
    assert (work_dir / "state.jsonl").is_file()

    # A plain re-run must not silently throw away the paused progress.
    with pytest.raises(ValueError, match="Unfinished run"):
        run_pipeline(cfg_pause, restorer=_IdentityRestorer())

    # Resume using --resume and verify default work_dir cleans up once finalized.
    cfg_resume = PipelineConfig(
        input_pdf=in_pdf,
        output_pdf=out_pdf,
        dpi=100,
        split_spreads=True,
        dewarp="off",
        deblur="off",
        tile_size=256,
        tile_overlap=32,
        resume=True,
        workers=2,
    )
    resumed_events: list[ProgressEvent] = []
    metas, _ = run_pipeline(
        cfg_resume,
        restorer=_IdentityRestorer(),
        progress_callback=resumed_events.append,
    )
    assert len(metas) == 8
    assert [m.page_index for m in metas] == list(range(8))
    assert [m.side for m in metas] == ["left", "right"] * 4
    assert out_pdf.is_file()
    assert not work_dir.exists()

    doc = pdfium.PdfDocument(out_pdf)
    try:
        assert len(doc) == 8
    finally:
        doc.close()


def test_cli_pause_exit_130_and_validation(tmp_path: Path, monkeypatch) -> None:
    in_pdf = tmp_path / "cli.pdf"
    out_pdf = tmp_path / "cli_out.pdf"
    _make_pdf(in_pdf, num_pages=2)
    work_dir = tmp_path / "custom_work"

    def _pausing_pipeline(
        config: PipelineConfig, **kwargs: object
    ) -> tuple[list[PageMetadata], object]:
        del kwargs
        raise PipelinePausedError(
            1, 2, work_dir, input_pdf=config.input_pdf, output_pdf=config.output_pdf
        )

    monkeypatch.setattr("clean_scan.cli.run_pipeline", _pausing_pipeline)
    runner = CliRunner()
    args = [
        str(in_pdf),
        str(out_pdf),
        "--work-dir",
        str(work_dir),
        "--margins",
        "0.25",
        "--force-restart",
        "--toc-pages",
        "1",
        "--vlm-api-key",
        "sk-secret",
    ]
    monkeypatch.setattr(sys, "argv", ["clean-scan", *args])
    res = runner.invoke(main, args)
    assert res.exit_code == 130
    # The resume hint repeats every user flag (resume rejects changed settings)...
    assert "--margins 0.25" in res.output
    assert "--work-dir" in res.output
    assert res.output.rstrip().endswith("--resume")
    # ...but never restarts from scratch or prints the API key.
    assert "--force-restart" not in res.output
    assert "sk-secret" not in res.output

    # --text-enhance neural requires --sr-model.
    bad_sr = runner.invoke(main, [str(in_pdf), "--text-enhance", "neural"])
    assert bad_sr.exit_code == 2
    assert "--sr-model" in bad_sr.output


def test_cleanup_and_force_restart_keep_unrelated_work_dir_files(tmp_path: Path) -> None:
    in_pdf = tmp_path / "book.pdf"
    _make_pdf(in_pdf, num_pages=1)
    work_dir = tmp_path / "shared"
    work_dir.mkdir()
    notes = work_dir / "notes.txt"
    notes.write_text("mine")
    cfg = PipelineConfig(
        input_pdf=in_pdf,
        output_pdf=tmp_path / "out.pdf",
        dpi=100,
        dewarp="off",
        deblur="off",
        tile_size=256,
        tile_overlap=32,
        keep_temp=True,
        work_dir=work_dir,
        workers=1,
    )
    run_pipeline(cfg, restorer=_IdentityRestorer())
    assert (work_dir / "state.jsonl").is_file()

    # --force-restart and the final cleanup delete only clean-scan's own files.
    cfg.keep_temp = False
    cfg.force_restart = True
    run_pipeline(cfg, restorer=_IdentityRestorer())
    assert [p.name for p in work_dir.iterdir()] == ["notes.txt"]
    assert notes.read_text() == "mine"
