"""Page range parsing utilities (1-based user input -> 0-based page indices)."""

from __future__ import annotations


def parse_page_spec(spec: str | None, total_pages: int) -> list[int]:
    """Parse a 1-based page specification like '1-3,5,7-' into sorted 0-based indices.

    If ``spec`` is None, returns all pages ``[0, ..., total_pages - 1]``.
    """
    if total_pages < 0:
        raise ValueError("total_pages must be non-negative")
    if spec is None:
        return list(range(total_pages))

    stripped = spec.strip()
    if not stripped:
        raise ValueError("Page specification cannot be empty.")
    if total_pages == 0:
        raise ValueError("PDF has no pages.")

    selected: set[int] = set()
    for raw_part in stripped.split(","):
        part = raw_part.strip()
        if not part:
            raise ValueError(f"Invalid empty entry in page specification: {spec!r}")

        if "-" in part:
            bounds = part.split("-")
            if len(bounds) != 2:
                raise ValueError(f"Invalid page range: {part!r}")
            start_str, end_str = bounds[0].strip(), bounds[1].strip()
            if not start_str and not end_str:
                raise ValueError(f"Invalid page range: {part!r}")
            start = _parse_page_number(start_str, total_pages) if start_str else 1
            end = _parse_page_number(end_str, total_pages) if end_str else total_pages
            if start > end:
                raise ValueError(f"Page range start exceeds end: {part!r}")
            selected.update(range(start - 1, end))
        else:
            page_num = _parse_page_number(part, total_pages)
            selected.add(page_num - 1)

    return sorted(selected)


def _parse_page_number(token: str, total_pages: int) -> int:
    try:
        num = int(token)
    except ValueError as exc:
        raise ValueError(f"Invalid page number: {token!r}") from exc
    if num < 1 or num > total_pages:
        raise ValueError(f"Page {num} is out of bounds for PDF with {total_pages} page(s).")
    return num
