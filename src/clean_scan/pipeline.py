"""Bounded producer-consumer orchestrator for the 6-stage book restoration pipeline."""

from __future__ import annotations

import gc
import queue
import shutil
import tempfile
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pypdfium2 as pdfium
import torch
from tqdm import tqdm

from clean_scan.docres.engine import DocResEngine
from clean_scan.models import PageMetadata, PageSide, PipelineConfig
from clean_scan.pages import parse_page_spec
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
    CanonicalCanvas,
    compute_canonical_canvas,
    measure_content_bbox,
    place_on_canvas,
)
from clean_scan.stages.restore import DocResRestorer, Restorer, hybrid_restore
from clean_scan.stages.segment import segment_and_binarize
from clean_scan.toc.inject import (
    compute_page_offset,
    ensure_contents_entry,
    extract_toc_from_images,
    resolve_pdf_pages,
)
from clean_scan.toc.io import export_toc, load_toc
from clean_scan.toc.models import TocEntry, TocExtractor


@dataclass(slots=True)
class _GpuJob:
    meta: PageMetadata
    img_bgr: np.ndarray


def run_pipeline(
    config: PipelineConfig,
    *,
    restorer: Restorer | None = None,
    engine: DocResEngine | None = None,
    toc_extractor: TocExtractor | None = None,
) -> tuple[list[PageMetadata], CanonicalCanvas]:
    """Execute the 6-stage restoration pipeline on ``config.input_pdf``.

    Streams intermediate page artifacts to disk under a temporary directory using a
    bounded CPU producer -> GPU consumer -> CPU segmenter pipeline so large books do not
    exhaust RAM or VRAM.
    """
    if config.tile_size <= config.tile_overlap:
        raise ValueError("tile_size must be greater than tile_overlap")
    if config.dpi <= 0:
        raise ValueError("dpi must be positive")
    if config.workers <= 0:
        raise ValueError("workers must be positive")
    if config.toc is not None:
        if config.toc.page_offset is not None or config.toc.body_start_page is not None:
            compute_page_offset(
                page_offset=config.toc.page_offset,
                body_start_page=config.toc.body_start_page,
            )
        if config.toc.apply_toc is None and not config.toc.toc_pages.strip():
            raise ValueError("--toc-pages is required unless --apply-toc is provided.")

    created_temp = config.temp_dir is None
    temp_root = (
        Path(tempfile.mkdtemp(prefix="clean_scan_")) if config.temp_dir is None else config.temp_dir
    )
    seg_dir = temp_root / "segmented"
    enc_dir = temp_root / "encoded"
    seg_dir.mkdir(parents=True, exist_ok=True)
    enc_dir.mkdir(parents=True, exist_ok=True)

    prev_cv_threads = cv2.getNumThreads()
    if config.workers > 1:
        cv2.setNumThreads(1)

    try:
        metas, gpu_engine, toc_src_indices = _run_pass_one_streaming(
            config=config,
            seg_dir=seg_dir,
            restorer=restorer,
            engine=engine,
        )
        del gpu_engine
        if config.toc is not None and config.toc.apply_toc is None and config.toc.method == "vlm":
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if config.toc is not None and config.toc.apply_toc is None and config.toc.method == "vlm":
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        toc_entries: list[TocEntry] | None = None
        if config.toc is not None:
            if config.toc.apply_toc is not None:
                toc_entries = load_toc(config.toc.apply_toc)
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
                        body_start_page=config.toc.body_start_page,
                    )
                if config.toc.export_toc is not None:
                    export_toc(toc_entries, config.toc.export_toc)

        canvas = compute_canonical_canvas(metas, config)
        _run_pass_two_normalize_and_encode(
            metas=metas,
            canvas=canvas,
            enc_dir=enc_dir,
            config=config,
        )

        encoded_paths = [m.encoded_path for m in metas if m.encoded_path is not None]
        assemble_pdf(
            encoded_paths,
            config.output_pdf,
            run_ocr=config.ocr,
            toc_entries=toc_entries,
            page_offset=config.toc.page_offset if config.toc else None,
            body_start_page=config.toc.body_start_page if config.toc else None,
        )
        return metas, canvas
    finally:
        if config.workers > 1:
            cv2.setNumThreads(prev_cv_threads)
        if created_temp and not config.keep_temp:
            shutil.rmtree(temp_root, ignore_errors=True)


def _run_pass_one_streaming(
    *,
    config: PipelineConfig,
    seg_dir: Path,
    restorer: Restorer | None,
    engine: DocResEngine | None,
) -> tuple[list[PageMetadata], DocResEngine | None, list[int]]:
    """Pass 1: Bounded producer-consumer execution of Stages 1-4."""
    src_pdf = pdfium.PdfDocument(config.input_pdf)
    try:
        total_pdf_pages = len(src_pdf)
        selected_indices = parse_page_spec(config.pages, total_pdf_pages)
        toc_src_indices: list[int] = []
        if config.toc is not None and config.toc.apply_toc is None:
            toc_src_indices = parse_page_spec(config.toc.toc_pages, total_pdf_pages)
            if not set(toc_src_indices).issubset(set(selected_indices)):
                raise ValueError("--toc-pages must fall within the selected --pages range.")
    except Exception:
        src_pdf.close()
        raise

    if not selected_indices:
        src_pdf.close()
        raise ValueError("No pages selected for processing.")

    needs_engine = restorer is None or config.dewarp == "on" or config.binarize == "docres"
    active_engine = engine
    if active_engine is None and needs_engine:
        active_engine = DocResEngine(device=config.device)

    active_restorer: Restorer
    if restorer is not None:
        active_restorer = restorer
    else:
        assert active_engine is not None
        active_restorer = DocResRestorer(active_engine)

    # Bounded queue keeps at most ~4 pages in flight in RAM.
    queue_cap = max(2, min(4, config.workers))
    gpu_queue: queue.Queue[_GpuJob | None] = queue.Queue(maxsize=queue_cap)
    errors: list[BaseException] = []
    error_lock = threading.Lock()
    metas_by_index: dict[int, PageMetadata] = {}
    metas_lock = threading.Lock()
    post_futures: list[Future[None]] = []

    def _record_error(exc: BaseException) -> None:
        with error_lock:
            errors.append(exc)

    def _has_error() -> bool:
        with error_lock:
            return len(errors) > 0

    post_pool = ThreadPoolExecutor(max_workers=config.workers, thread_name_prefix="post-cpu")
    prep_pool = ThreadPoolExecutor(max_workers=config.workers, thread_name_prefix="prep-cpu")
    post_sem = threading.Semaphore(max(2, config.workers))
    progress = tqdm(
        total=len(selected_indices),
        desc="Stage 1-4 (ingest/restore/segment)",
        unit="src-page",
    )

    def _finish_page(
        meta: PageMetadata, img_bgr: np.ndarray, pre_binarized: np.ndarray | None
    ) -> None:
        try:
            if pre_binarized is not None:
                seg_img = pre_binarized
                is_binary = True
            else:
                seg_img, is_binary = segment_and_binarize(
                    img_bgr,
                    meta,
                    config.binarize,
                    dpi=config.dpi,
                    docres_binarize_fn=(
                        active_engine.binarize if active_engine is not None else None
                    ),
                )
            meta.is_binary = is_binary
            meta.height_px, meta.width_px = seg_img.shape[:2]
            meta.content_bbox = measure_content_bbox(seg_img, already_despeckled=is_binary)
            seg_path = seg_dir / f"page_{meta.page_index:05d}.png"
            cv2.imwrite(str(seg_path), seg_img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            meta.segmented_path = seg_path
            with metas_lock:
                metas_by_index[meta.page_index] = meta
        except BaseException as exc:
            _record_error(exc)
        finally:
            post_sem.release()

    def _submit_post(
        meta: PageMetadata, img_bgr: np.ndarray, pre_binarized: np.ndarray | None
    ) -> None:
        # Prune completed futures periodically so long runs don't retain Future objects.
        still_pending: list[Future[None]] = []
        for f in post_futures:
            if f.done():
                f.result()
            else:
                still_pending.append(f)
        post_futures[:] = still_pending

        post_sem.acquire()
        try:
            fut = post_pool.submit(_finish_page, meta, img_bgr, pre_binarized)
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
                        meta.content_bbox = (0, 0, 0, 0)
                        meta.segmented_path = None
                        del img
                        with metas_lock:
                            metas_by_index[meta.page_index] = meta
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

                    pre_bin: np.ndarray | None = None
                    if config.binarize == "docres" and meta.page_type != "plate":
                        if active_engine is None:
                            raise RuntimeError("DocResEngine required for binarize='docres'")
                        from clean_scan.stages.segment import despeckle_binary

                        raw_bin = active_engine.binarize(restored)
                        max_dust = max(2, int((config.dpi / 300.0) ** 2 * 3))
                        pre_bin = despeckle_binary(raw_bin, max_dust_area=max_dust)

                    _submit_post(meta, restored, pre_bin)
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
            skew_angle=angle,
        )
        return _GpuJob(meta=meta, img_bgr=deskewed)

    try:
        logical_idx = 0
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

        for src_idx in selected_indices:
            if _has_error():
                break
            raw_bgr = rasterize_pdf_page(
                src_pdf,
                src_idx,
                config.dpi,
                split_spreads=config.split_spreads,
            )
            halves = split_spread(raw_bgr) if config.split_spreads else [("full", raw_bgr)]
            for side, half_img in halves:
                pending_prep.append(
                    prep_pool.submit(_prep_logical_page, logical_idx, src_idx, side, half_img)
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
        # Send sentinel so GPU consumer finishes cleanly even on error.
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

    ordered_metas = [metas_by_index[idx] for idx in sorted(metas_by_index)]
    return ordered_metas, active_engine, toc_src_indices


def _run_pass_two_normalize_and_encode(
    *,
    metas: list[PageMetadata],
    canvas: CanonicalCanvas,
    enc_dir: Path,
    config: PipelineConfig,
) -> None:
    """Pass 2: Place every page onto canonical canvas and encode stream to disk."""

    def _process_one(meta: PageMetadata) -> None:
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
        encode_page(normalized, meta, enc_dir, config.dpi)

    with (
        ThreadPoolExecutor(max_workers=config.workers, thread_name_prefix="norm-enc") as pool,
        tqdm(total=len(metas), desc="Stage 5-6 (normalize/encode)", unit="page") as bar,
    ):
        futures = [pool.submit(_process_one, meta) for meta in metas]
        for fut in futures:
            fut.result()
            bar.update(1)
