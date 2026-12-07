"""Crash-safe JSONL run state persistence and pluggable StateStore interfaces."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol, cast

from clean_scan.models import EncodedFormat, PageMetadata, PageSide, PageType, PipelineConfig
from clean_scan.stages.normalize import CanonicalCanvas
from clean_scan.toc.models import TocConfig, TocEntry

_EDGE_HASH_BYTES = 64 * 1024


@dataclass(slots=True)
class ProgressEvent:
    """Structured progress update emitted by ``run_pipeline`` for CLI or web consumers."""

    phase: str
    completed: int
    total: int
    message: str = ""
    source_page_index: int | None = None
    page_index: int | None = None


class PipelinePausedError(Exception):
    """Raised when ``run_pipeline`` pauses gracefully via ``cancel_event``."""

    def __init__(
        self,
        completed: int,
        total: int,
        work_dir: Path | None = None,
        *,
        input_pdf: Path | None = None,
        output_pdf: Path | None = None,
    ) -> None:
        self.completed = completed
        self.total = total
        self.work_dir = work_dir
        self.input_pdf = input_pdf
        self.output_pdf = output_pdf
        super().__init__(f"Pipeline paused cleanly at {completed}/{total} completed items.")


@dataclass(slots=True)
class RunState:
    """In-memory state reconstructed by replaying a ``StateStore`` log."""

    header: dict[str, Any] | None = None
    pass1_by_source: dict[int, list[PageMetadata]] = field(default_factory=dict)
    pass2_completed: dict[int, tuple[Path, EncodedFormat]] = field(default_factory=dict)
    canvas: CanonicalCanvas | None = None
    completed_phases: set[str] = field(default_factory=set)
    phase_data: dict[str, dict[str, Any]] = field(default_factory=dict)


class StateStore(Protocol):
    """Pluggable state backend for CLI JSONL files or external DB-backed schedulers."""

    def load_header(self) -> dict[str, Any] | None:
        """Return the stored run header, or None if no run has been recorded."""
        ...

    def write_header(self, header: dict[str, Any]) -> None:
        """Persist the run header at the start of a fresh run."""
        ...

    def record_pass1_source_page(self, source_page_index: int, metas: list[PageMetadata]) -> None:
        """Commit all Pass 1 logical pages generated from ``source_page_index``."""
        ...

    def record_pass2_page(self, page_index: int, encoded_path: Path, encoded_format: str) -> None:
        """Commit one Pass 2 normalized & encoded page."""
        ...

    def record_phase(self, phase: str, data: dict[str, Any] | None = None) -> None:
        """Commit a named pipeline phase milestone with optional metadata."""
        ...

    def load_state(self) -> RunState:
        """Replay stored records into a coherent ``RunState``."""
        ...


def compute_pdf_fingerprint(pdf_path: Path) -> dict[str, Any]:
    """Compute a fast fingerprint (size, mtime_ns, SHA-256 of first + last 64 KiB)."""
    if not pdf_path.is_file():
        raise ValueError(f"Input PDF does not exist: {pdf_path}")

    st = pdf_path.stat()
    size = st.st_size
    hasher = hashlib.sha256()
    with pdf_path.open("rb") as f:
        head = f.read(_EDGE_HASH_BYTES)
        hasher.update(head)
        if size > _EDGE_HASH_BYTES:
            f.seek(max(0, size - _EDGE_HASH_BYTES))
            hasher.update(f.read(_EDGE_HASH_BYTES))
        else:
            hasher.update(head)

    return {
        "size": size,
        "mtime_ns": st.st_mtime_ns,
        "edge_sha256": hasher.hexdigest(),
    }


def _serialize_toc_config(toc: TocConfig | None) -> dict[str, Any] | None:
    if toc is None:
        return None
    raw: dict[str, Any] = asdict(toc)
    # Exclude runtime credentials from persisted state headers.
    raw.pop("vlm_api_key", None)
    for key in ("export_toc", "apply_toc"):
        if isinstance(raw.get(key), Path):
            raw[key] = str(raw[key])
    return raw


def build_run_header(config: PipelineConfig) -> dict[str, Any]:
    """Build a canonical run header separating Pass 1 and Pass 2 configuration."""
    return {
        "version": 1,
        "input_pdf": str(config.input_pdf.resolve()),
        "input_fingerprint": compute_pdf_fingerprint(config.input_pdf),
        "pass1": {
            "pages": config.pages,
            "dpi": config.dpi,
            "split_spreads": config.split_spreads,
            "dewarp": config.dewarp,
            "deblur": config.deblur,
            "text_enhance": config.text_enhance,
            "sr_model": str(config.sr_model.resolve()) if config.sr_model is not None else None,
            "figure_sr_model": (
                str(config.figure_sr_model.resolve())
                if config.figure_sr_model is not None
                else None
            ),
            "tile_size": config.tile_size,
            "tile_overlap": config.tile_overlap,
            "binarize": config.binarize,
        },
        "pass2": {
            "margins": float(config.margins),
            "gutter_margin": float(config.effective_gutter_margin),
            "ocr": config.ocr,
            "toc": _serialize_toc_config(config.toc),
        },
    }


def validate_resume_header(saved: dict[str, Any], current: dict[str, Any]) -> bool:
    """Validate resume compatibility and return True if only Pass 2 config changed."""
    if saved.get("input_fingerprint") != current.get("input_fingerprint"):
        raise ValueError(
            "Input PDF changed since the previous run (size, mtime, or content mismatch). "
            "Pass --force-restart to restart from scratch."
        )

    saved_p1 = saved.get("pass1", {})
    cur_p1 = current.get("pass1", {})
    changed_p1 = [
        key for key in sorted(set(saved_p1) | set(cur_p1)) if saved_p1.get(key) != cur_p1.get(key)
    ]
    if changed_p1:
        raise ValueError(
            f"Pass 1 settings changed ({', '.join(changed_p1)}); cannot resume without --force-restart."
        )

    return saved.get("pass2") != current.get("pass2")


def _encode_rel_path(path: Path | None, base_dir: Path) -> str | None:
    if path is None:
        return None
    try:
        rel = path.resolve().relative_to(base_dir.resolve())
        return rel.as_posix()
    except ValueError:
        return str(path)


def _decode_rel_path(raw: str | None, base_dir: Path) -> Path | None:
    if raw is None:
        return None
    p = Path(raw)
    return p if p.is_absolute() else (base_dir / p)


def serialize_page_metadata(meta: PageMetadata, base_dir: Path) -> dict[str, Any]:
    """Serialize ``PageMetadata`` to JSON with paths relative to ``base_dir``."""
    return {
        "page_index": meta.page_index,
        "source_page_index": meta.source_page_index,
        "side": meta.side,
        "page_type": meta.page_type,
        "segmented_path": _encode_rel_path(meta.segmented_path, base_dir),
        "encoded_path": _encode_rel_path(meta.encoded_path, base_dir),
        "encoded_format": meta.encoded_format,
        "is_binary": meta.is_binary,
        "width_px": meta.width_px,
        "height_px": meta.height_px,
        "effective_dpi": meta.effective_dpi,
        "content_bbox": list(meta.content_bbox),
        "skew_angle": meta.skew_angle,
        "dewarped": meta.dewarped,
        "deblurred": meta.deblurred,
    }


def deserialize_page_metadata(data: dict[str, Any], base_dir: Path) -> PageMetadata:
    """Reconstruct ``PageMetadata`` from serialized dictionary."""
    bbox_raw = data.get("content_bbox", [0, 0, 0, 0])
    bbox = (int(bbox_raw[0]), int(bbox_raw[1]), int(bbox_raw[2]), int(bbox_raw[3]))
    return PageMetadata(
        page_index=int(data["page_index"]),
        source_page_index=int(data["source_page_index"]),
        side=cast(PageSide, data.get("side", "full")),
        page_type=cast(PageType, data.get("page_type", "text")),
        segmented_path=_decode_rel_path(data.get("segmented_path"), base_dir),
        encoded_path=_decode_rel_path(data.get("encoded_path"), base_dir),
        encoded_format=cast(EncodedFormat, data.get("encoded_format", "jpeg")),
        is_binary=bool(data.get("is_binary", False)),
        width_px=int(data.get("width_px", 0)),
        height_px=int(data.get("height_px", 0)),
        effective_dpi=int(data.get("effective_dpi", 0)),
        content_bbox=bbox,
        skew_angle=float(data.get("skew_angle", 0.0)),
        dewarped=bool(data.get("dewarped", False)),
        deblurred=bool(data.get("deblurred", False)),
    )


def serialize_toc_entries(entries: list[TocEntry]) -> list[dict[str, Any]]:
    """Convert ToC entries into plain JSON-compatible dictionaries."""
    return [asdict(e) for e in entries]


def deserialize_toc_entries(raw: list[dict[str, Any]]) -> list[TocEntry]:
    """Reconstruct ``TocEntry`` objects from JSON dictionaries."""
    return [
        TocEntry(
            title=str(item["title"]),
            printed_page=item.get("printed_page"),
            pdf_page=item.get("pdf_page"),
            level=int(item.get("level", 1)),
        )
        for item in raw
    ]


def verify_run_state_artifacts(state: RunState) -> None:
    """Invalidate any recorded Pass 1 / Pass 2 / assembly items missing on disk."""
    for src_idx, metas in list(state.pass1_by_source.items()):
        missing = any(
            m.page_type != "blank" and (m.segmented_path is None or not m.segmented_path.is_file())
            for m in metas
        )
        if missing:
            del state.pass1_by_source[src_idx]
            state.completed_phases.discard("pass1")
            state.completed_phases.discard("pass2")
            state.completed_phases.discard("assembled")

    for page_idx, (enc_path, _fmt) in list(state.pass2_completed.items()):
        if not enc_path.is_file():
            del state.pass2_completed[page_idx]
            state.completed_phases.discard("pass2")
            state.completed_phases.discard("assembled")

    if "assembled" in state.completed_phases:
        raw_path_str = state.phase_data.get("assembled", {}).get("raw_pdf_path")
        if not raw_path_str or not Path(raw_path_str).is_file():
            state.completed_phases.discard("assembled")


class JsonlStateStore:
    """Crash-safe, thread-safe single-JSONL-file ``StateStore`` implementation."""

    def __init__(self, path: Path, work_dir: Path | None = None) -> None:
        self.path = path
        self.work_dir = work_dir or path.parent
        self._lock = threading.Lock()

    def _append_record(self, payload: dict[str, Any]) -> None:
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line)
                f.flush()
                os.fsync(f.fileno())

    def write_header(self, header: dict[str, Any]) -> None:
        """Start or reset ``state.jsonl`` cleanly with a new run header."""
        line = json.dumps({"type": "header", "data": header}, ensure_ascii=False) + "\n"
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.path.with_name(f".{self.path.name}.tmp")
            with tmp_path.open("w", encoding="utf-8") as f:
                f.write(line)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, self.path)

    def load_header(self) -> dict[str, Any] | None:
        """Return stored header from ``state.jsonl`` or None if absent/empty."""
        state = self.load_state()
        return state.header

    def record_pass1_source_page(self, source_page_index: int, metas: list[PageMetadata]) -> None:
        """Append completed Pass 1 metadata records for one source page."""
        self._append_record(
            {
                "type": "pass1_source",
                "source_page_index": source_page_index,
                "metas": [serialize_page_metadata(m, self.work_dir) for m in metas],
            }
        )

    def record_pass2_page(self, page_index: int, encoded_path: Path, encoded_format: str) -> None:
        """Append one completed Pass 2 encoded page record."""
        self._append_record(
            {
                "type": "pass2_page",
                "page_index": page_index,
                "encoded_path": _encode_rel_path(encoded_path, self.work_dir),
                "encoded_format": encoded_format,
            }
        )

    def record_phase(self, phase: str, data: dict[str, Any] | None = None) -> None:
        """Append a phase completion marker with optional JSON metadata."""
        encoded_data: dict[str, Any] | None = None
        if data is not None:
            encoded_data = dict(data)
            if "raw_pdf_path" in encoded_data and isinstance(encoded_data["raw_pdf_path"], Path):
                encoded_data["raw_pdf_path"] = _encode_rel_path(
                    encoded_data["raw_pdf_path"], self.work_dir
                )
        self._append_record({"type": "phase", "phase": phase, "data": encoded_data})

    def load_state(self) -> RunState:
        """Replay ``state.jsonl`` safely, ignoring only a truncated trailing line."""
        state = RunState()
        if not self.path.is_file():
            return state

        with self._lock:
            raw_text = self.path.read_text(encoding="utf-8", errors="replace")

        lines = [ln for ln in raw_text.splitlines() if ln.strip()]
        total_lines = len(lines)
        for idx, line in enumerate(lines):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                if idx == total_lines - 1:
                    warnings.warn(
                        f"Ignoring truncated trailing line in {self.path}: {exc}",
                        UserWarning,
                        stacklevel=2,
                    )
                    break
                raise ValueError(f"Corrupt record at line {idx + 1} in {self.path}: {exc}") from exc

            rec_type = rec.get("type")
            if rec_type == "header":
                state.header = rec.get("data")
            elif rec_type == "pass1_source":
                src_idx = int(rec["source_page_index"])
                metas = [deserialize_page_metadata(m, self.work_dir) for m in rec.get("metas", [])]
                state.pass1_by_source[src_idx] = metas
            elif rec_type == "pass2_page":
                page_idx = int(rec["page_index"])
                enc_path = _decode_rel_path(rec.get("encoded_path"), self.work_dir)
                if enc_path is not None:
                    enc_fmt = cast(EncodedFormat, rec.get("encoded_format", "jpeg"))
                    state.pass2_completed[page_idx] = (enc_path, enc_fmt)
            elif rec_type == "phase":
                phase = str(rec["phase"])
                pdata = rec.get("data") or {}
                if phase == "pass2_invalidated":
                    state.pass2_completed.clear()
                    state.canvas = None
                    state.completed_phases.discard("pass2")
                    state.completed_phases.discard("assembled")
                    state.phase_data.pop("pass2", None)
                    state.phase_data.pop("assembled", None)
                    if pdata.get("clear_toc", True):
                        state.completed_phases.discard("toc")
                        state.phase_data.pop("toc", None)
                    continue
                if "raw_pdf_path" in pdata and isinstance(pdata["raw_pdf_path"], str):
                    resolved_raw = _decode_rel_path(pdata["raw_pdf_path"], self.work_dir)
                    if resolved_raw is not None:
                        pdata = {**pdata, "raw_pdf_path": str(resolved_raw)}
                if "canvas" in pdata and isinstance(pdata["canvas"], dict):
                    cd = pdata["canvas"]
                    state.canvas = CanonicalCanvas(
                        content_width=int(cd["content_width"]),
                        content_height=int(cd["content_height"]),
                        canvas_width=int(cd["canvas_width"]),
                        canvas_height=int(cd["canvas_height"]),
                        margin_px=int(cd["margin_px"]),
                        gutter_px=int(cd["gutter_px"]),
                        base_dpi=int(cd.get("base_dpi", 0)),
                    )
                if phase == "pass1" and isinstance(pdata.get("metas"), list):
                    rebuilt: dict[int, list[PageMetadata]] = {}
                    for m_dict in pdata["metas"]:
                        meta_obj = deserialize_page_metadata(m_dict, self.work_dir)
                        rebuilt.setdefault(meta_obj.source_page_index, []).append(meta_obj)
                    state.pass1_by_source = rebuilt
                state.completed_phases.add(phase)
                state.phase_data[phase] = pdata

        return state
