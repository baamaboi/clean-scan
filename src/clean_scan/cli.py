"""Click CLI entrypoint for hybrid scanned-book restoration and ToC bookmarking."""

from __future__ import annotations

import shlex
import signal
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from types import FrameType
from typing import cast

import click

from clean_scan.models import (
    BinarizeMode,
    DeblurMode,
    DewarpMode,
    PipelineConfig,
    TextEnhanceMode,
)
from clean_scan.pipeline import run_pipeline
from clean_scan.state import PipelinePausedError
from clean_scan.toc.inject import clear_bookmarks, index_pdf
from clean_scan.toc.models import TocConfig, TocMethod


def _add_toc_options[F: Callable[..., object]](func: F) -> F:
    """Attach shared Table of Contents options to a Click command."""
    decorators = [
        click.option(
            "--toc-pages",
            default=None,
            help="1-based Table of Contents page numbers/ranges (e.g. '5-8').",
        ),
        click.option(
            "--toc-method",
            type=click.Choice(["vlm", "ocr"], case_sensitive=False),
            default="vlm",
            show_default=True,
            help="ToC extraction backend.",
        ),
        click.option(
            "--body-start",
            default=None,
            type=click.IntRange(min=1),
            help="1-based input-PDF page where printed page 1 begins (sets offset = P - 1).",
        ),
        click.option(
            "--page-offset",
            default=None,
            type=int,
            help=(
                "Integer offset added to printed page numbers, counted in output-PDF pages "
                "(pdf_page = printed_page + N)."
            ),
        ),
        click.option(
            "--export-toc",
            default=None,
            type=click.Path(dir_okay=False, path_type=Path),
            help="Write extracted ToC entries to an editable JSON or text file.",
        ),
        click.option(
            "--apply-toc",
            default=None,
            type=click.Path(exists=True, dir_okay=False, readable=True, path_type=Path),
            help="Skip extraction and inject bookmarks from an edited ToC file.",
        ),
        click.option(
            "--vlm-url",
            default=None,
            help="OpenAI-compatible vision API base URL (default: http://localhost:11434/v1).",
        ),
        click.option(
            "--vlm-model",
            default=None,
            help="Vision model name for ToC extraction (default: qwen3-vl:4b).",
        ),
        click.option(
            "--vlm-api-key",
            default=None,
            help="API key for cloud OpenAI-compatible vision endpoints.",
        ),
        click.option(
            "--vlm-max-context",
            default=4096,
            show_default=True,
            envvar="CLEAN_SCAN_VLM_MAX_CONTEXT",
            type=click.IntRange(min=512),
            help="Max context window tokens for VLM chunking.",
        ),
    ]
    for dec in reversed(decorators):
        func = dec(func)
    return func


class _DefaultCleanGroup(click.Group):
    """Click group that defaults to ``clean`` when invoked with a PDF path/options."""

    def resolve_command(
        self,
        ctx: click.Context,
        args: list[str],
    ) -> tuple[str | None, click.Command | None, list[str]]:
        if args and args[0] in self.commands:
            return super().resolve_command(ctx, args)
        if args and args[0] not in ("-h", "--help"):
            return "clean", self.commands["clean"], args
        return super().resolve_command(ctx, args)


def _build_toc_config(
    *,
    toc_pages: str | None,
    toc_method: str,
    body_start: int | None,
    page_offset: int | None,
    export_toc: Path | None,
    apply_toc: Path | None,
    vlm_url: str | None,
    vlm_model: str | None,
    vlm_api_key: str | None,
    vlm_max_context: int,
    require_source: bool,
) -> TocConfig | None:
    has_any = any(
        val is not None
        for val in (
            toc_pages,
            body_start,
            page_offset,
            export_toc,
            apply_toc,
            vlm_url,
            vlm_model,
            vlm_api_key,
        )
    )
    if not has_any and not require_source:
        return None

    if toc_pages is None and apply_toc is None:
        raise click.BadParameter(
            "Provide --toc-pages or --apply-toc when using ToC options.",
            param_hint="'--toc-pages'",
        )

    if page_offset is not None and body_start is not None:
        raise click.BadParameter(
            "Specify either --page-offset or --body-start, not both.",
            param_hint="'--page-offset'",
        )

    return TocConfig(
        toc_pages=toc_pages or "",
        method=cast(TocMethod, toc_method.lower()),
        page_offset=page_offset,
        body_start_page=body_start,
        vlm_url=vlm_url,
        vlm_model=vlm_model,
        vlm_api_key=vlm_api_key,
        vlm_max_context=vlm_max_context,
        export_toc=export_toc,
        apply_toc=apply_toc,
    )


@click.group(
    cls=_DefaultCleanGroup,
    invoke_without_command=True,
    context_settings={"help_option_names": ["-h", "--help"]},
)
@click.pass_context
def main(ctx: click.Context) -> None:
    """Restore scanned book PDFs and inject Table of Contents bookmarks.

    Defaults to cleaning when passed an INPUT_PDF directly (`clean-scan book.pdf`).
    Use `clean-scan index book.pdf --toc-pages ...` for standalone bookmarking.
    """
    if ctx.invoked_subcommand is None:
        click.echo(ctx.get_help())


@main.command("clean", context_settings={"help_option_names": ["-h", "--help"]})
@click.argument(
    "input_pdf",
    type=click.Path(exists=True, dir_okay=False, readable=True, path_type=Path),
)
@click.argument(
    "output_pdf",
    required=False,
    type=click.Path(dir_okay=False, path_type=Path),
)
@click.option(
    "-p",
    "--pages",
    default=None,
    help="1-based page numbers or ranges to process (e.g. '1-3,5'). Processes all pages if omitted.",
)
@click.option(
    "--dpi",
    default=300,
    show_default=True,
    type=click.IntRange(min=72),
    help="Rasterization and output DPI.",
)
@click.option(
    "--split-spreads",
    is_flag=True,
    default=False,
    help="Automatically split two-page landscape spreads along the spine gutter.",
)
@click.option(
    "--dewarp",
    type=click.Choice(["auto", "on", "off"], case_sensitive=False),
    default="auto",
    show_default=True,
    help="DocRes geometric dewarping mode.",
)
@click.option(
    "--deblur",
    type=click.Choice(["auto", "on", "off"], case_sensitive=False),
    default="auto",
    show_default=True,
    help="Conditional DocRes Sobel-guided deblurring on blurry ink regions.",
)
@click.option(
    "--text-enhance",
    type=click.Choice(["off", "supersample", "neural", "auto"], case_sensitive=False),
    default="supersample",
    show_default=True,
    help="Text sharpness enhancement strategy.",
)
@click.option(
    "--sr-model",
    default=None,
    envvar="CLEAN_SCAN_SR_MODEL",
    type=click.Path(exists=True, dir_okay=False, readable=True, path_type=Path),
    help="Optional spandrel super-resolution model (.pth/.safetensors) for text enhancement.",
)
@click.option(
    "--figure-sr-model",
    default=None,
    type=click.Path(exists=True, dir_okay=False, readable=True, path_type=Path),
    help="Optional spandrel super-resolution model for figures on mixed/plate pages.",
)
@click.option(
    "--tile-size",
    default=512,
    show_default=True,
    type=click.IntRange(min=64),
    help="Tile size in pixels for local high-frequency DocRes restoration.",
)
@click.option(
    "--tile-overlap",
    default=64,
    show_default=True,
    type=click.IntRange(min=0),
    help="Overlap in pixels between adjacent restoration tiles.",
)
@click.option(
    "--binarize",
    type=click.Choice(["sauvola", "docres", "mixed", "off"], case_sensitive=False),
    default="mixed",
    show_default=True,
    help="Binarization strategy for text vs mixed/illustration pages.",
)
@click.option(
    "--margins",
    default=0.5,
    show_default=True,
    type=click.FloatRange(min=0.0),
    help="Top, bottom, and outer page margins in inches.",
)
@click.option(
    "--gutter-margin",
    default=None,
    type=click.FloatRange(min=0.0),
    help="Inner gutter margin in inches (alternating odd/even). Defaults to --margins.",
)
@click.option(
    "--device",
    type=click.Choice(["auto", "cuda", "mps", "cpu"], case_sensitive=False),
    default="auto",
    show_default=True,
    help="Compute device for neural inference (auto: CUDA, else CPU; mps: Apple GPU, opt-in).",
)
@click.option(
    "--workers",
    default=4,
    show_default=True,
    type=click.IntRange(min=1),
    help="Number of CPU worker threads for ingestion, segmentation, and encoding.",
)
@click.option(
    "--ocr",
    is_flag=True,
    default=False,
    help="Run ocrmypdf (--optimize 3) for JBIG2 + searchable OCR if available on PATH.",
)
@click.option(
    "--keep-temp",
    is_flag=True,
    default=False,
    help="Preserve intermediate stage artifacts in the work directory.",
)
@click.option(
    "--resume",
    is_flag=True,
    default=False,
    help="Resume an interrupted run from state.jsonl inside the work directory.",
)
@click.option(
    "--work-dir",
    default=None,
    type=click.Path(file_okay=False, path_type=Path),
    help="Work directory for state.jsonl and intermediate artifacts.",
)
@click.option(
    "--force-restart",
    is_flag=True,
    default=False,
    help="Discard saved progress in the work directory and restart from page 1.",
)
@_add_toc_options
def clean_cmd(
    input_pdf: Path,
    output_pdf: Path | None,
    pages: str | None,
    dpi: int,
    split_spreads: bool,
    dewarp: str,
    deblur: str,
    text_enhance: str,
    sr_model: Path | None,
    figure_sr_model: Path | None,
    tile_size: int,
    tile_overlap: int,
    binarize: str,
    margins: float,
    gutter_margin: float | None,
    device: str,
    workers: int,
    ocr: bool,
    keep_temp: bool,
    resume: bool,
    work_dir: Path | None,
    force_restart: bool,
    toc_pages: str | None,
    toc_method: str,
    body_start: int | None,
    page_offset: int | None,
    export_toc: Path | None,
    apply_toc: Path | None,
    vlm_url: str | None,
    vlm_model: str | None,
    vlm_api_key: str | None,
    vlm_max_context: int,
) -> None:
    """Restore a scanned book PDF with a hybrid deterministic + DocRes pipeline."""
    if tile_overlap >= tile_size:
        raise click.BadParameter(
            f"--tile-overlap ({tile_overlap}) must be less than --tile-size ({tile_size}).",
            param_hint="'--tile-overlap'",
        )

    text_enhance_mode = cast(TextEnhanceMode, text_enhance.lower())
    if text_enhance_mode == "neural" and sr_model is None:
        raise click.BadParameter(
            "Specify --sr-model (or CLEAN_SCAN_SR_MODEL) when using --text-enhance neural.",
            param_hint="'--sr-model'",
        )

    toc_cfg = _build_toc_config(
        toc_pages=toc_pages,
        toc_method=toc_method,
        body_start=body_start,
        page_offset=page_offset,
        export_toc=export_toc,
        apply_toc=apply_toc,
        vlm_url=vlm_url,
        vlm_model=vlm_model,
        vlm_api_key=vlm_api_key,
        vlm_max_context=vlm_max_context,
        require_source=False,
    )

    target = output_pdf or input_pdf.with_name(f"{input_pdf.stem}_cleaned.pdf")
    config = PipelineConfig(
        input_pdf=input_pdf,
        output_pdf=target,
        pages=pages,
        dpi=dpi,
        split_spreads=split_spreads,
        dewarp=cast(DewarpMode, dewarp.lower()),
        deblur=cast(DeblurMode, deblur.lower()),
        text_enhance=text_enhance_mode,
        sr_model=sr_model,
        figure_sr_model=figure_sr_model,
        tile_size=tile_size,
        tile_overlap=tile_overlap,
        binarize=cast(BinarizeMode, binarize.lower()),
        margins=margins,
        gutter_margin=gutter_margin,
        device=device.lower(),
        workers=workers,
        ocr=ocr,
        keep_temp=keep_temp,
        work_dir=work_dir,
        resume=resume,
        force_restart=force_restart,
        toc=toc_cfg,
    )

    cancel_event = threading.Event()
    install_sig = threading.current_thread() is threading.main_thread()
    prev_sigint = signal.getsignal(signal.SIGINT) if install_sig else None

    def _handle_sigint(signum: int, frame: FrameType | None) -> None:
        del signum, frame
        if not cancel_event.is_set():
            cancel_event.set()
            click.echo(
                "\nPausing after in-flight pages finish... (press Ctrl+C again to force quit)",
                err=True,
            )
            return
        if prev_sigint is not None:
            signal.signal(signal.SIGINT, prev_sigint)
        raise KeyboardInterrupt

    if install_sig:
        signal.signal(signal.SIGINT, _handle_sigint)

    try:
        metas, canvas = run_pipeline(config, cancel_event=cancel_event)
    except PipelinePausedError as paused:
        # Repeat the user's own flags: resume refuses a run whose settings changed.
        args = [a for a in sys.argv[1:] if a not in ("--force-restart", "--resume")]
        if vlm_api_key:  # keep the secret out of terminal logs
            args = [a.replace(vlm_api_key, "<api-key>") for a in args]
        resume_cmd = shlex.join(["clean-scan", *args, "--resume"])
        click.echo(
            f"\nPaused cleanly at {paused.completed}/{paused.total} "
            f"(work dir: {paused.work_dir}). Resume with:\n  {resume_cmd}",
            err=True,
        )
        raise SystemExit(130) from None
    except ValueError as exc:
        raise click.BadParameter(str(exc)) from exc
    finally:
        if install_sig and prev_sigint is not None:
            signal.signal(signal.SIGINT, prev_sigint)

    text_count = sum(1 for m in metas if m.encoded_format == "tiff_g4")
    jpeg_count = len(metas) - text_count
    click.echo(
        f"Restored {len(metas)} page(s) ({text_count} CCITT-G4, {jpeg_count} JPEG, "
        f"canvas {canvas.canvas_width}x{canvas.canvas_height}px @ {dpi} DPI) -> {target}"
    )


@main.command("index", context_settings={"help_option_names": ["-h", "--help"]})
@click.argument(
    "input_pdf",
    type=click.Path(exists=True, dir_okay=False, readable=True, path_type=Path),
)
@click.argument(
    "output_pdf",
    required=False,
    type=click.Path(dir_okay=False, path_type=Path),
)
@click.option(
    "--dpi",
    default=200,
    show_default=True,
    type=click.IntRange(min=72),
    help="Rasterization DPI when extracting ToC from scanned images.",
)
@click.option(
    "--clear-toc",
    is_flag=True,
    default=False,
    help="Remove existing PDF bookmarks only and save to OUTPUT_PDF (default: <stem>_notoc.pdf).",
)
@_add_toc_options
def index_cmd(
    input_pdf: Path,
    output_pdf: Path | None,
    toc_pages: str | None,
    toc_method: str,
    body_start: int | None,
    page_offset: int | None,
    export_toc: Path | None,
    apply_toc: Path | None,
    dpi: int,
    clear_toc: bool,
    vlm_url: str | None,
    vlm_model: str | None,
    vlm_api_key: str | None,
    vlm_max_context: int,
) -> None:
    """Extract and losslessly inject PDF bookmarks into an existing PDF."""
    if clear_toc:
        if any(val is not None for val in (toc_pages, apply_toc, export_toc)):
            raise click.BadParameter(
                "--clear-toc cannot be combined with --toc-pages, --apply-toc, or --export-toc.",
                param_hint="'--clear-toc'",
            )
        target = output_pdf or input_pdf.with_name(f"{input_pdf.stem}_notoc.pdf")
        try:
            clear_bookmarks(input_pdf, target)
        except ValueError as exc:
            raise click.BadParameter(str(exc)) from exc
        click.echo(f"Cleared ToC bookmarks -> {target}")
        return

    toc_cfg = _build_toc_config(
        toc_pages=toc_pages,
        toc_method=toc_method,
        body_start=body_start,
        page_offset=page_offset,
        export_toc=export_toc,
        apply_toc=apply_toc,
        vlm_url=vlm_url,
        vlm_model=vlm_model,
        vlm_api_key=vlm_api_key,
        vlm_max_context=vlm_max_context,
        require_source=True,
    )
    assert toc_cfg is not None

    try:
        entries = index_pdf(input_pdf, output_pdf, toc_cfg, dpi=dpi)
    except ValueError as exc:
        raise click.BadParameter(str(exc)) from exc

    if export_toc is not None and output_pdf is None and apply_toc is None:
        click.echo(f"Exported {len(entries)} ToC entry(s) -> {export_toc}")
    else:
        target = output_pdf or input_pdf.with_name(f"{input_pdf.stem}_indexed.pdf")
        click.echo(f"Injected {len(entries)} ToC bookmark(s) -> {target}")


if __name__ == "__main__":
    main()
