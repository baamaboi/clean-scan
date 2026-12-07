"""Tests for page range parsing."""

import pytest

from clean_scan.pages import parse_page_spec


def test_none_returns_all_pages() -> None:
    assert parse_page_spec(None, 5) == [0, 1, 2, 3, 4]
    assert parse_page_spec(None, 0) == []


def test_single_pages_and_ranges() -> None:
    assert parse_page_spec("1", 5) == [0]
    assert parse_page_spec("2-4", 5) == [1, 2, 3]
    assert parse_page_spec("5, 1-2, 2", 5) == [0, 1, 4]


def test_open_ended_ranges() -> None:
    assert parse_page_spec("-3", 5) == [0, 1, 2]
    assert parse_page_spec("4-", 5) == [3, 4]


@pytest.mark.parametrize(
    ("spec", "total"),
    [
        ("", 5),
        ("   ", 5),
        ("0", 5),
        ("6", 5),
        ("4-2", 5),
        ("-", 5),
        ("1-2-3", 5),
        ("abc", 5),
        ("1,", 5),
        ("1", 0),
    ],
)
def test_invalid_page_specs(spec: str, total: int) -> None:
    with pytest.raises(ValueError, match=r".+"):
        parse_page_spec(spec, total)
