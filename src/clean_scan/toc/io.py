"""Approach C: Editable intermediate ToC file serialization (JSON & indented text)."""

from __future__ import annotations

import json
from pathlib import Path

from clean_scan.toc.models import TocEntry
from clean_scan.toc.validate import coerce_printed_page, validate_toc_entries


def export_toc(entries: list[TocEntry], path: Path) -> None:
    """Write ToC entries to ``path`` as pretty JSON (`.json`) or indented `Title | Page` text."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".json":
        payload = [
            {
                "title": entry.title,
                "printed_page": entry.printed_page,
                "pdf_page": entry.pdf_page,
                "level": entry.level,
            }
            for entry in entries
        ]
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return

    lines: list[str] = []
    for entry in entries:
        indent = "  " * max(0, entry.level - 1)
        page_str = "" if entry.printed_page is None else str(entry.printed_page)
        if entry.pdf_page is not None and entry.printed_page is None:
            page_str = f"@{entry.pdf_page}"
        lines.append(f"{indent}{entry.title} | {page_str}".rstrip())
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def load_toc(path: Path) -> list[TocEntry]:
    """Load ToC entries from a JSON or indented `Title | Page` text file."""
    if not path.is_file():
        raise ValueError(f"ToC file does not exist: {path}")

    raw_text = path.read_text(encoding="utf-8")
    stripped = raw_text.lstrip()
    if not stripped:
        return []

    if path.suffix.lower() == ".json" or stripped.startswith("["):
        return _load_json_toc(raw_text, path)
    return _load_text_toc(raw_text)


def _load_json_toc(raw_text: str, path: Path) -> list[TocEntry]:
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in ToC file {path}: {exc}") from exc

    if not isinstance(data, list):
        raise ValueError(f"Expected JSON array in ToC file {path}.")

    entries: list[TocEntry] = []
    for idx, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"Entry {idx} in {path} must be a JSON object.")
        title = str(item.get("title", "")).strip()
        if not title:
            raise ValueError(f"Entry {idx} in {path} is missing a non-empty 'title'.")
        raw_level = item.get("level", 1)
        level = int(raw_level) if isinstance(raw_level, (int, float)) else 1
        entries.append(
            TocEntry(
                title=title,
                printed_page=coerce_printed_page(item.get("printed_page")),
                pdf_page=coerce_printed_page(item.get("pdf_page")),
                level=level,
            )
        )
    return validate_toc_entries(entries)


def _load_text_toc(raw_text: str) -> list[TocEntry]:
    entries: list[TocEntry] = []
    for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        expanded = raw_line.replace("\t", "  ")
        leading_spaces = len(expanded) - len(expanded.lstrip(" "))
        level = 1 + (leading_spaces // 2)
        body = expanded.strip()
        if "|" not in body:
            raise ValueError(
                f"Invalid ToC text line {line_no}: expected 'Title | Page', got {raw_line!r}"
            )
        title_part, page_part = body.rsplit("|", 1)
        title = title_part.strip()
        if not title:
            raise ValueError(f"Missing title on ToC line {line_no}.")
        page_tok = page_part.strip()
        printed_page: int | None = None
        pdf_page: int | None = None
        if page_tok.startswith("@"):
            pdf_page = coerce_printed_page(page_tok[1:])
            if pdf_page is None:
                raise ValueError(f"Invalid PDF page target {page_tok!r} on line {line_no}.")
        elif page_tok:
            printed_page = coerce_printed_page(page_tok)
            if printed_page is None:
                raise ValueError(f"Invalid printed page number {page_tok!r} on line {line_no}.")

        entries.append(
            TocEntry(
                title=title,
                printed_page=printed_page,
                pdf_page=pdf_page,
                level=level,
            )
        )
    return validate_toc_entries(entries)
