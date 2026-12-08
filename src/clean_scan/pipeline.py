"""Bounded, crash-safe, resumable orchestrator for the 6-stage restoration pipeline."""

from __future__ import annotations

import contextlib
import gc
import os
import queue
import shutil
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pypdfium2 as pdfium
import torch
from tqdm import tqdm

from clean_scan.docres.engine import DocResEngine
from clean_scan.models import PageMetadata, PageSide, PipelineConfig
from clean_scan.pages import parse_page_spec
from clean_scan.stages.compress import assemble_raw_pdf, encode_page, finalize_pdf
from clean_scan.stages.enhance import SpandrelEnhancer, enhance_figures_ssaa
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
    CanonicalCanvas,
    compute_canonical_canvas,
    measure_content_bbox,
    place_on_canvas,
)
from clean_scan.stages.restore import (
    DocResRestorer,
    Restorer,
    hybrid_restore,
    maybe_deblur_image,
)
from clean_scan.stages.segment import despeckle_binary, segment_and_binarize
from clean_scan.state import (
    JsonlStateStore,
    PipelinePausedError,
    ProgressEvent,
    RunState,
    build_run_header,
    deserialize_toc_entries,
    serialize_page_metadata,
    serialize_toc_entries,
    validate_resume_header,
    verify_run_state_artifacts,
)
from clean_scan.toc.inject import (
    compute_page_offset,
    ensure_contents_entry,
    extract_toc_from_images,
    resolve_pdf_pages,
)
from clean_scan.toc.io import export_toc, load_toc
from clean_scan.toc.models import TocEntry, TocExtractor


class _GpuJob:
    __slots__ = ("expected_halves", "img_bgr", "meta")

    def __init__(self, meta: PageMetadata, img_bgr: np.ndarray, expected_halves: int) -> None:
        self.meta = meta
        self.img_bgr = img_bgr
        self.expected_halves = expected_halves


def _default_work_dir(config: PipelineConfig) -> Path:
    if config.work_dir is not None:
        return config.work_dir
    return config.output_pdf.with_name(f"{config.output_pdf.stem}.clean_scan_work")


def _remove_work_artifacts(work_dir: Path) -> None:
    """Delete only files this tool creates, so a user-chosen --work-dir keeps unrelated files."""
    for name in ("segmented", "encoded"):
        shutil.rmtree(work_dir / name, ignore_errors=True)
    for name in ("state.jsonl", ".state.jsonl.tmp", "assembled_raw.pdf"):
        (work_dir / name).unlink(missing_ok=True)
    with contextlib.suppress(OSError):
        work_dir.rmdir()


def _emit_progress(
    callback: Callable[[ProgressEvent], None] | None,
    event: ProgressEvent,
) -> None:
    if callback is not None:
        callback(event)


def _atomic_write_png(path: Path, img: np.ndarray) -> None:
    tmp_path = path.with_name(f".{path.name}.tmp.png")
    try:
        ok = cv2.imwrite(str(tmp_path), img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise RuntimeError(f"Failed to encode segmented PNG artifact: {path}")
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _init_run_state(
    config: PipelineConfig,
    work_dir: Path,
    seg_dir: Path,
    enc_dir: Path,
    store: JsonlStateStore,
) -> RunState:
    current_header = build_run_header(config)

    if config.force_restart:
        _remove_work_artifacts(work_dir)
    elif not config.resume:
        prior = store.load_state()
        if prior.header is not None and "completed" not in prior.completed_phases:
            raise ValueError(
                f"Unfinished run in {work_dir}: pass --resume to continue "
                "or --force-restart to start over."
            )

    seg_dir.mkdir(parents=True, exist_ok=True)
    enc_dir.mkdir(parents=True, exist_ok=True)

    if config.resume and not config.force_restart:
        state = store.load_state()
        if state.header is not None:
            pass2_changed = validate_resume_header(state.header, current_header)
            if pass2_changed:
                clear_toc = state.header.get("pass2", {}).get("toc") != current_header["pass2"].get(
                    "toc"
                )
                store.record_phase("pass2_invalidated", {"clear_toc": clear_toc})
                state.pass2_completed.clear()
                state.completed_phases.discard("pass2")
                state.phase_data.pop("pass2", None)
                if clear_toc:
                    state.completed_phases.discard("toc")
                    state.phase_data.pop("toc", None)
            verify_run_state_artifacts(state)
            return state

    # Fresh run: clean any prior run artifacts inside seg_dir/enc_dir/assembled_raw.pdf.
    for stale in seg_dir.glob("page_*.png"):
        stale.unlink(missing_ok=True)
    for stale in enc_dir.glob("page_*.*"):
        stale.unlink(missing_ok=True)
    (work_dir / "assembled_raw.pdf").unlink(missing_ok=True)

    store.write_header(current_header)
    return RunState(header=current_header)


def run_pipeline(
    config: PipelineConfig,
    *,
    restorer: Restorer | None = None,
    engine: DocResEngine | None = None,
    toc_extractor: TocExtractor | None = None,
    text_enhancer: SpandrelEnhancer | None = None,
    figure_enhancer: SpandrelEnhancer | None = None,
    cancel_event: threading.Event | None = None,
    progress_callback: Callable[[ProgressEvent], None] | None = None,
) -> tuple[list[PageMetadata], CanonicalCanvas]:
    """Execute the 6-stage restoration pipeline on ``config.input_pdf``.

    Supports pausable, crash-safe resumable runs backed by a single ``state.jsonl`` log,
    conditional DocRes deblurring, 2x supersampled text anti-aliasing, and optional
    ``spandrel`` super-resolution.
    """
    if config.tile_size <= config.tile_overlap:
        raise ValueError("tile_size must be greater than tile_overlap")
    if config.dpi <= 0:
        raise ValueError("dpi must be positive")
    if config.workers <= 0:
        raise ValueError("workers must be positive")
    if config.text_enhance == "neural" and config.sr_model is None and text_enhancer is None:
        raise ValueError(
            "Specify --sr-model (or CLEAN_SCAN_SR_MODEL) when using --text-enhance neural."
        )
    if config.toc is not None:
        if config.toc.page_offset is not None or config.toc.body_start_page is not None:
            compute_page_offset(
                page_offset=config.toc.page_offset,
                body_start_page=config.toc.body_start_page,
            )
        if config.toc.apply_toc is None and not config.toc.toc_pages.strip():
            raise ValueError("--toc-pages is required unless --apply-toc is provided.")

    work_dir = _default_work_dir(config)
    seg_dir = work_dir / "segmented"
    enc_dir = work_dir / "encoded"
    store = JsonlStateStore(work_dir / "state.jsonl", work_dir=work_dir)
    run_state = _init_run_state(config, work_dir, seg_dir, enc_dir, store)

    prev_cv_threads = cv2.getNumThreads()
    if config.workers > 1:
        cv2.setNumThreads(1)

    finished_cleanly = False
    try:
        metas, gpu_engine, toc_src_indices = _run_pass_one_streaming(
            config=config,
            work_dir=work_dir,
            seg_dir=seg_dir,
            restorer=restorer,
            engine=engine,
            text_enhancer=text_enhancer,
            figure_enhancer=figure_enhancer,
            store=store,
            run_state=run_state,
            cancel_event=cancel_event,
            progress_callback=progress_callback,
        )
        del gpu_engine
        if config.toc is not None and config.toc.apply_toc is None and config.toc.method == "vlm":
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif config.device == "mps":
                torch.mps.empty_cache()

        toc_entries: list[TocEntry] | None = None
        body_start_out: int | None = None
        if config.toc is not None:
            if config.toc.body_start_page is not None:
                # --body-start counts input-PDF pages; bookmarks point at output-PDF pages.
                body_src = config.toc.body_start_page - 1
                body_start_out = next(
                    idx + 1 for idx, meta in enumerate(metas) if meta.source_page_index == body_src
                )
            if config.toc.apply_toc is not None:
                # Re-read on every run so edits to the file reach the bookmarks.
                toc_entries = load_toc(config.toc.apply_toc)
            elif "toc" in run_state.completed_phases and "entries" in run_state.phase_data.get(
                "toc", {}
            ):
                toc_entries = deserialize_toc_entries(run_state.phase_data["toc"]["entries"])
            else:
                toc_src_set = set(toc_src_indices)
                toc_images: list[np.ndarray] = []
                for meta in metas:
                    if meta.source_page_index in toc_src_set and meta.segmented_path is not None:
                        img = cv2.imread(str(meta.segmented_path), cv2.IMREAD_UNCHANGED)
                        if img is not None:
                            toc_images.append(img)
                toc_entries = extract_toc_from_images(
                    toc_images, config.toc, extractor=toc_extractor
                )
                del toc_images
                first_toc_out_page = next(
                    (
                        idx + 1
                        for idx, meta in enumerate(metas)
                        if meta.source_page_index in toc_src_set
                    ),
                    toc_src_indices[0] + 1 if toc_src_indices else 1,
                )
                toc_entries = ensure_contents_entry(toc_entries, first_toc_out_page)
                if config.toc.body_start_page is not None or config.toc.page_offset is not None:
                    toc_entries = resolve_pdf_pages(
                        toc_entries,
                        len(metas),
                        page_offset=config.toc.page_offset,
                        body_start_page=body_start_out,
                    )
                if config.toc.export_toc is not None:
                    export_toc(toc_entries, config.toc.export_toc)
                store.record_phase("toc", {"entries": serialize_toc_entries(toc_entries)})

        canvas = compute_canonical_canvas(metas, config)
        _run_pass_two_normalize_and_encode(
            metas=metas,
            canvas=canvas,
            enc_dir=enc_dir,
            work_dir=work_dir,
            config=config,
            store=store,
            run_state=run_state,
            cancel_event=cancel_event,
            progress_callback=progress_callback,
        )

        # Always re-assemble (cheap) so bookmarks follow the current ToC settings.
        raw_pdf_path = work_dir / "assembled_raw.pdf"
        assemble_raw_pdf(
            [m.encoded_path for m in metas if m.encoded_path is not None],
            raw_pdf_path,
            toc_entries=toc_entries,
            page_offset=config.toc.page_offset if config.toc else None,
            body_start_page=body_start_out,
        )

        if cancel_event is not None and cancel_event.is_set():
            raise PipelinePausedError(
                completed=len(metas),
                total=len(metas),
                work_dir=work_dir,
                input_pdf=config.input_pdf,
                output_pdf=config.output_pdf,
            )

        _emit_progress(
            progress_callback,
            ProgressEvent(phase="finalize", completed=len(metas), total=len(metas)),
        )
        finalize_pdf(raw_pdf_path, config.output_pdf, run_ocr=config.ocr)
        store.record_phase("completed", {"output_pdf": str(config.output_pdf)})
        finished_cleanly = True
        return metas, canvas
    finally:
        if config.workers > 1:
            cv2.setNumThreads(prev_cv_threads)
        if finished_cleanly and not config.keep_temp:
            _remove_work_artifacts(work_dir)


def _reorder_pass1_metas(
    metas_by_source: dict[int, list[PageMetadata]],
    selected_indices: list[int],
) -> list[PageMetadata]:
    ordered: list[PageMetadata] = []
    next_idx = 0
    for src_idx in selected_indices:
        group = sorted(
            metas_by_source[src_idx],
            key=lambda m: (0 if m.side in ("full", "left") else 1, m.page_index),
        )
        for meta in group:
            meta.page_index = next_idx
            next_idx += 1
            ordered.append(meta)
    return ordered


def _run_pass_one_streaming(
    *,
    config: PipelineConfig,
    work_dir: Path,
    seg_dir: Path,
    restorer: Restorer | None,
    engine: DocResEngine | None,
    text_enhancer: SpandrelEnhancer | None,
    figure_enhancer: SpandrelEnhancer | None,
    store: JsonlStateStore,
    run_state: RunState,
    cancel_event: threading.Event | None,
    progress_callback: Callable[[ProgressEvent], None] | None,
) -> tuple[list[PageMetadata], DocResEngine | None, list[int]]:
    """Pass 1: Bounded producer-consumer execution of Stages 1-4 with resume & pause."""
    src_pdf = pdfium.PdfDocument(config.input_pdf)
    try:
        total_pdf_pages = len(src_pdf)
        selected_indices = parse_page_spec(config.pages, total_pdf_pages)
        toc_src_indices: list[int] = []
        if config.toc is not None and config.toc.apply_toc is None:
            toc_src_indices = parse_page_spec(config.toc.toc_pages, total_pdf_pages)
            if not set(toc_src_indices).issubset(set(selected_indices)):
                raise ValueError("--toc-pages must fall within the selected --pages range.")
        body_start = config.toc.body_start_page if config.toc is not None else None
        if body_start is not None and body_start - 1 not in selected_indices:
            raise ValueError("--body-start must fall within the selected --pages range.")
    except Exception:
        src_pdf.close()
        raise

    if not selected_indices:
        src_pdf.close()
        raise ValueError("No pages selected for processing.")

    completed_sources = dict(run_state.pass1_by_source)
    remaining_indices = [idx for idx in selected_indices if idx not in completed_sources]

    if not remaining_indices:
        src_pdf.close()
        ordered = _reorder_pass1_metas(completed_sources, selected_indices)
        if "pass1" not in run_state.completed_phases:
            store.record_phase(
                "pass1",
                {"metas": [serialize_page_metadata(m, work_dir) for m in ordered]},
            )
        _emit_progress(
            progress_callback,
            ProgressEvent(
                phase="pass1",
                completed=len(selected_indices),
                total=len(selected_indices),
                message="Resumed completed Pass 1",
            ),
        )
        return ordered, engine, toc_src_indices

    needs_engine = (
        restorer is None
        or config.dewarp == "on"
        or config.binarize == "docres"
        or config.deblur == "on"
    )
    active_engine = engine
    if active_engine is None and needs_engine:
        active_engine = DocResEngine(device=config.device)

    active_restorer: Restorer
    if restorer is not None:
        active_restorer = restorer
    else:
        assert active_engine is not None
        active_restorer = DocResRestorer(active_engine)

    use_text_sr = config.text_enhance == "neural" or (
        config.text_enhance == "auto" and (config.sr_model is not None or text_enhancer is not None)
    )
    active_text_enhancer = text_enhancer
    if active_text_enhancer is None and use_text_sr and config.sr_model is not None:
        active_text_enhancer = SpandrelEnhancer(config.sr_model, device=config.device)

    active_figure_enhancer = figure_enhancer
    if active_figure_enhancer is None and config.figure_sr_model is not None:
        active_figure_enhancer = SpandrelEnhancer(config.figure_sr_model, device=config.device)

    queue_cap = max(2, min(4, config.workers))
    gpu_queue: queue.Queue[_GpuJob | None] = queue.Queue(maxsize=queue_cap)
    errors: list[BaseException] = []
    error_lock = threading.Lock()
    source_lock = threading.Lock()
    expected_halves_by_source: dict[int, int] = {}
    collected_by_source: dict[int, list[PageMetadata]] = {}
    post_futures: list[Future[None]] = []

    # Allocate file IDs strictly past any existing Pass 1 files to avoid collisions on resume.
    existing_ids = [m.page_index for metas in completed_sources.values() for m in metas]
    next_logical_id = (max(existing_ids) + 1) if existing_ids else 0

    def _record_error(exc: BaseException) -> None:
        with error_lock:
            errors.append(exc)

    def _has_error() -> bool:
        with error_lock:
            return len(errors) > 0

    def _commit_logical_page(meta: PageMetadata) -> None:
        done_group: list[PageMetadata] | None = None
        completed_total = 0
        with source_lock:
            bucket = collected_by_source.setdefault(meta.source_page_index, [])
            bucket.append(meta)
            expected = expected_halves_by_source.get(meta.source_page_index, 1)
            if len(bucket) == expected:
                done_group = sorted(
                    bucket,
                    key=lambda m: (0 if m.side in ("full", "left") else 1, m.page_index),
                )
                completed_sources[meta.source_page_index] = done_group
            completed_total = len(completed_sources)

        if done_group is not None:
            store.record_pass1_source_page(meta.source_page_index, done_group)
            _emit_progress(
                progress_callback,
                ProgressEvent(
                    phase="pass1",
                    completed=completed_total,
                    total=len(selected_indices),
                    source_page_index=meta.source_page_index,
                ),
            )

    post_pool = ThreadPoolExecutor(max_workers=config.workers, thread_name_prefix="post-cpu")
    prep_pool = ThreadPoolExecutor(max_workers=config.workers, thread_name_prefix="prep-cpu")
    post_sem = threading.Semaphore(max(2, config.workers))
    progress = tqdm(
        total=len(selected_indices),
        initial=len(completed_sources),
        desc="Stage 1-4 (ingest/restore/segment)",
        unit="src-page",
    )

    def _finish_page(
        meta: PageMetadata,
        img_bgr: np.ndarray,
        pre_binarized: np.ndarray | None,
        sr_scale: int,
    ) -> None:
        try:
            if pre_binarized is not None:
                seg_img = pre_binarized
                is_binary = True
                meta.effective_dpi = config.dpi * sr_scale
            else:
                seg_img, is_binary = segment_and_binarize(
                    img_bgr,
                    meta,
                    config.binarize,
                    dpi=config.dpi,
                    text_enhance=config.text_enhance,
                    pre_upscaled_scale=sr_scale,
                )
            meta.is_binary = is_binary
            meta.height_px, meta.width_px = seg_img.shape[:2]
            if meta.effective_dpi <= 0:
                meta.effective_dpi = config.dpi
            meta.content_bbox = measure_content_bbox(seg_img, already_despeckled=is_binary)
            seg_path = seg_dir / f"page_{meta.page_index:05d}.png"
            _atomic_write_png(seg_path, seg_img)
            meta.segmented_path = seg_path
            _commit_logical_page(meta)
        except BaseException as exc:
            _record_error(exc)
        finally:
            post_sem.release()

    def _submit_post(
        meta: PageMetadata,
        img_bgr: np.ndarray,
        pre_binarized: np.ndarray | None,
        sr_scale: int,
    ) -> None:
        still_pending: list[Future[None]] = []
        for f in post_futures:
            if f.done():
                f.result()
            else:
                still_pending.append(f)
        post_futures[:] = still_pending

        post_sem.acquire()
        try:
            fut = post_pool.submit(_finish_page, meta, img_bgr, pre_binarized, sr_scale)
            post_futures.append(fut)
        except BaseException:
            post_sem.release()
            raise

    def _maybe_trim_vram() -> None:
        if active_engine is not None and active_engine.device.type == "cuda":
            total_mem = torch.cuda.get_device_properties(active_engine.device).total_memory
            if torch.cuda.memory_reserved(active_engine.device) > int(0.70 * total_mem):
                torch.cuda.empty_cache()

    def _gpu_consumer() -> None:
        try:
            while True:
                job = gpu_queue.get()
                if job is None:
                    gpu_queue.task_done()
                    break
                try:
                    if _has_error():
                        continue
                    meta = job.meta
                    img = job.img_bgr
                    job.img_bgr = np.empty((0, 0, 3), dtype=np.uint8)

                    if meta.page_type == "blank":
                        meta.is_binary = config.binarize != "off"
                        meta.height_px, meta.width_px = img.shape[:2]
                        meta.effective_dpi = config.dpi
                        meta.content_bbox = (0, 0, 0, 0)
                        meta.segmented_path = None
                        del img
                        _commit_logical_page(meta)
                        continue

                    should_dewarp = False
                    if config.dewarp == "on":
                        should_dewarp = True
                    elif config.dewarp == "auto":
                        should_dewarp = estimate_page_curvature(img) > AUTO_DEWARP_THRESHOLD

                    if should_dewarp and active_engine is not None:
                        img = active_engine.dewarp(img)
                        meta.dewarped = True
                        if active_engine.device.type == "cuda":
                            torch.cuda.empty_cache()

                    restored = hybrid_restore(
                        img,
                        active_restorer,
                        tile_size=config.tile_size,
                        tile_overlap=config.tile_overlap,
                    )
                    del img

                    restored, did_deblur = maybe_deblur_image(
                        restored,
                        active_engine,
                        deblur_mode=config.deblur,
                        tile_size=config.tile_size,
                        tile_overlap=config.tile_overlap,
                    )
                    meta.deblurred = did_deblur

                    sr_scale = 1
                    if (
                        meta.page_type == "text"
                        and use_text_sr
                        and active_text_enhancer is not None
                    ):
                        sr_scale = active_text_enhancer.scale
                        if config.binarize != "off":
                            sr_scale = min(sr_scale, 2)
                        restored = active_text_enhancer.enhance_image(
                            restored,
                            tile_size=config.tile_size,
                            tile_overlap=config.tile_overlap,
                            out_scale=sr_scale,
                        )
                    elif (
                        meta.page_type in ("plate", "mixed") and active_figure_enhancer is not None
                    ):
                        restored = enhance_figures_ssaa(
                            restored,
                            active_figure_enhancer,
                            page_type=meta.page_type,
                            tile_size=config.tile_size,
                            tile_overlap=config.tile_overlap,
                        )

                    pre_bin: np.ndarray | None = None
                    if config.binarize == "docres" and meta.page_type != "plate":
                        if active_engine is None:
                            raise RuntimeError("DocResEngine required for binarize='docres'")
                        raw_bin = active_engine.binarize(restored)
                        eff_dpi = config.dpi * sr_scale
                        max_dust = max(2, int((eff_dpi / 300.0) ** 2 * 3))
                        pre_bin = despeckle_binary(raw_bin, max_dust_area=max_dust)

                    _submit_post(meta, restored, pre_bin, sr_scale)
                    del restored, pre_bin
                    _maybe_trim_vram()
                except BaseException as exc:
                    _record_error(exc)
                finally:
                    gpu_queue.task_done()
        except BaseException as exc:
            _record_error(exc)

    consumer_thread = threading.Thread(target=_gpu_consumer, name="gpu-consumer", daemon=True)
    consumer_thread.start()

    def _prep_logical_page(
        page_index: int,
        source_page_index: int,
        side: PageSide,
        raw_bgr: np.ndarray,
        expected_halves: int,
    ) -> _GpuJob:
        cropped = crop_black_borders(raw_bgr)
        page_type = classify_page(cropped)
        angle = 0.0 if page_type == "blank" else estimate_skew_angle(cropped)
        deskewed = cropped if abs(angle) < 0.15 else deskew_image(cropped, angle)
        meta = PageMetadata(
            page_index=page_index,
            source_page_index=source_page_index,
            side=side,
            page_type=page_type,
            width_px=deskewed.shape[1],
            height_px=deskewed.shape[0],
            effective_dpi=config.dpi,
            skew_angle=angle,
        )
        return _GpuJob(meta=meta, img_bgr=deskewed, expected_halves=expected_halves)

    paused = False
    try:
        logical_idx = next_logical_id
        pending_prep: list[Future[_GpuJob]] = []

        def _drain_one_prep() -> None:
            fut = pending_prep.pop(0)
            job = fut.result()
            while not _has_error():
                try:
                    gpu_queue.put(job, timeout=0.2)
                    break
                except queue.Full:
                    continue

        for src_idx in remaining_indices:
            if _has_error():
                break
            if cancel_event is not None and cancel_event.is_set():
                paused = True
                break
            raw_bgr = rasterize_pdf_page(
                src_pdf,
                src_idx,
                config.dpi,
                split_spreads=config.split_spreads,
            )
            halves = split_spread(raw_bgr) if config.split_spreads else [("full", raw_bgr)]
            with source_lock:
                expected_halves_by_source[src_idx] = len(halves)
            for side, half_img in halves:
                pending_prep.append(
                    prep_pool.submit(
                        _prep_logical_page,
                        logical_idx,
                        src_idx,
                        side,
                        half_img,
                        len(halves),
                    )
                )
                logical_idx += 1
                if len(pending_prep) >= queue_cap:
                    _drain_one_prep()
            progress.update(1)

        while pending_prep and not _has_error():
            _drain_one_prep()
    except BaseException as exc:
        _record_error(exc)
    finally:
        src_pdf.close()
        progress.close()
        prep_pool.shutdown(wait=True)
        while True:
            try:
                gpu_queue.put(None, timeout=0.2)
                break
            except queue.Full:
                if not consumer_thread.is_alive():
                    break
        consumer_thread.join()
        for fut in post_futures:
            try:
                fut.result()
            except BaseException as exc:
                _record_error(exc)
        post_pool.shutdown(wait=True)

    if errors:
        raise errors[0]

    if paused or (cancel_event is not None and cancel_event.is_set()):
        raise PipelinePausedError(
            completed=len(completed_sources),
            total=len(selected_indices),
            work_dir=work_dir,
            input_pdf=config.input_pdf,
            output_pdf=config.output_pdf,
        )

    ordered_metas = _reorder_pass1_metas(completed_sources, selected_indices)
    store.record_phase(
        "pass1",
        {"metas": [serialize_page_metadata(m, work_dir) for m in ordered_metas]},
    )
    return ordered_metas, active_engine, toc_src_indices


def _run_pass_two_normalize_and_encode(
    *,
    metas: list[PageMetadata],
    canvas: CanonicalCanvas,
    enc_dir: Path,
    work_dir: Path,
    config: PipelineConfig,
    store: JsonlStateStore,
    run_state: RunState,
    cancel_event: threading.Event | None,
    progress_callback: Callable[[ProgressEvent], None] | None,
) -> None:
    """Pass 2: Place every page onto canonical canvas and encode stream to disk."""
    completed_map = dict(run_state.pass2_completed)
    for meta in metas:
        if meta.page_index in completed_map:
            enc_path, enc_fmt = completed_map[meta.page_index]
            meta.encoded_path = enc_path
            meta.encoded_format = enc_fmt

    remaining = [m for m in metas if m.page_index not in completed_map]
    if not remaining:
        if "pass2" not in run_state.completed_phases:
            store.record_phase("pass2")
        _emit_progress(
            progress_callback,
            ProgressEvent(phase="pass2", completed=len(metas), total=len(metas)),
        )
        return

    done_lock = threading.Lock()
    done_count = len(metas) - len(remaining)

    def _process_one(meta: PageMetadata) -> Path:
        if meta.page_type == "blank" and meta.segmented_path is None:
            shape = (
                (canvas.canvas_height, canvas.canvas_width)
                if meta.is_binary
                else (canvas.canvas_height, canvas.canvas_width, 3)
            )
            normalized = np.full(shape, 255, dtype=np.uint8)
        else:
            assert meta.segmented_path is not None
            seg_img = cv2.imread(str(meta.segmented_path), cv2.IMREAD_UNCHANGED)
            if seg_img is None:
                raise RuntimeError(f"Failed to read segmented artifact: {meta.segmented_path}")
            normalized = place_on_canvas(seg_img, meta, canvas)
        out_path = encode_page(normalized, meta, enc_dir, config.dpi)
        store.record_pass2_page(meta.page_index, out_path, meta.encoded_format)
        with done_lock:
            nonlocal done_count
            done_count += 1
            cur_done = done_count
        _emit_progress(
            progress_callback,
            ProgressEvent(
                phase="pass2",
                completed=cur_done,
                total=len(metas),
                page_index=meta.page_index,
            ),
        )
        return out_path

    paused = False
    chunk_size = max(1, config.workers * 2)
    with (
        ThreadPoolExecutor(max_workers=config.workers, thread_name_prefix="norm-enc") as pool,
        tqdm(
            total=len(metas),
            initial=done_count,
            desc="Stage 5-6 (normalize/encode)",
            unit="page",
        ) as bar,
    ):
        for start in range(0, len(remaining), chunk_size):
            if cancel_event is not None and cancel_event.is_set():
                paused = True
                break
            batch = remaining[start : start + chunk_size]
            futures = [pool.submit(_process_one, meta) for meta in batch]
            for fut in futures:
                fut.result()
                bar.update(1)

    if paused or (cancel_event is not None and cancel_event.is_set()):
        raise PipelinePausedError(
            completed=done_count,
            total=len(metas),
            work_dir=work_dir,
            input_pdf=config.input_pdf,
            output_pdf=config.output_pdf,
        )

    store.record_phase("pass2")
