"""Shared validation and hierarchy normalization for extracted ToC entries."""

from __future__ import annotations

import re
import warnings

from clean_scan.toc.models import TocEntry

_SUPERSCRIPT_MAP: dict[str, str] = {
    "0": "⁰",
    "1": "¹",
    "2": "²",
    "3": "³",
    "4": "⁴",
    "5": "⁵",
    "6": "⁶",
    "7": "⁷",
    "8": "⁸",
    "9": "⁹",
    "+": "⁺",
    "-": "⁻",
    "=": "⁼",
    "(": "⁽",
    ")": "⁾",
    "a": "ᵃ",
    "b": "ᵇ",
    "c": "ᶜ",
    "d": "ᵈ",
    "e": "ᵉ",
    "f": "ᶠ",
    "g": "ᵍ",
    "h": "ʰ",
    "i": "ⁱ",
    "j": "ʲ",
    "k": "ᵏ",
    "l": "ˡ",
    "m": "ᵐ",
    "n": "ⁿ",
    "o": "ᵒ",
    "p": "ᵖ",
    "r": "ʳ",
    "s": "ˢ",
    "t": "ᵗ",
    "u": "ᵘ",
    "v": "ᵛ",
    "w": "ʷ",
    "x": "ˣ",
    "y": "ʸ",
    "z": "ᶻ",
}

_SUBSCRIPT_MAP: dict[str, str] = {
    "0": "₀",
    "1": "₁",
    "2": "₂",
    "3": "₃",
    "4": "₄",
    "5": "₅",
    "6": "₆",
    "7": "₇",
    "8": "₈",
    "9": "₉",
    "+": "₊",
    "-": "₋",
    "=": "₌",
    "(": "₍",
    ")": "₎",
    "a": "ₐ",
    "e": "ₑ",
    "h": "ₕ",
    "i": "ᵢ",
    "j": "ⱼ",
    "k": "ₖ",
    "l": "ₗ",
    "m": "ₘ",
    "n": "ₙ",
    "o": "ₒ",
    "p": "ₚ",
    "r": "ᵣ",
    "s": "ₛ",
    "t": "ₜ",
    "u": "ᵤ",
    "v": "ᵥ",
    "x": "ₓ",
}

_VULGAR_FRACTIONS: dict[tuple[str, str], str] = {
    ("1", "2"): "½",
    ("1", "3"): "⅓",
    ("2", "3"): "⅔",
    ("1", "4"): "¼",
    ("3", "4"): "¾",
}

_LATEX_SYMBOLS: dict[str, str] = {
    # Operators and relations
    "times": "\u00d7",
    "div": "÷",
    "pm": "±",
    "mp": "∓",
    "cdot": "·",
    "ast": "*",
    "star": "★",
    "le": "≤",
    "leq": "≤",
    "ge": "≥",
    "geq": "≥",
    "ne": "≠",
    "neq": "≠",
    "approx": "≈",
    "equiv": "≡",
    "sim": "~",
    "simeq": "≃",
    "cong": "≅",
    "propto": "∝",
    "nless": "≮",
    "ngtr": "≯",
    "to": "→",
    "rightarrow": "→",
    "leftarrow": "←",
    "leftrightarrow": "↔",
    "Rightarrow": "⇒",
    "Leftarrow": "⇐",
    "Leftrightarrow": "⇔",
    "infty": "∞",
    "partial": "∂",
    "nabla": "∇",
    "forall": "∀",
    "exists": "∃",
    "in": "∈",
    "notin": "∉",
    "subset": "⊂",
    "subseteq": "⊆",
    "supset": "⊃",
    "supseteq": "⊇",
    "cup": "\u222a",
    "cap": "∩",
    "emptyset": "∅",
    "dots": "…",
    "ldots": "…",
    "cdots": "…",
    "ddots": "…",
    "degree": "°",
    "angle": "∠",
    "perp": "⊥",
    "parallel": "∥",
    "therefore": "∴",
    "because": "∵",
    "prime": "\u2032",
    # Big operators and standard functions
    "sum": "Σ",
    "prod": "Π",
    "int": "∫",
    "oint": "∮",
    "log": "log",
    "ln": "ln",
    "lg": "lg",
    "lim": "lim",
    "exp": "exp",
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "cot": "cot",
    "sec": "sec",
    "csc": "csc",
    "arcsin": "arcsin",
    "arccos": "arccos",
    "arctan": "arctan",
    "sinh": "sinh",
    "cosh": "cosh",
    "tanh": "tanh",
    "max": "max",
    "min": "min",
    "sup": "sup",
    "inf": "inf",
    "det": "det",
    "gcd": "gcd",
    "lcm": "lcm",
    "mod": "mod",
    "bmod": "mod",
    "pmod": "mod",
    "deg": "deg",
    "dim": "dim",
    "ker": "ker",
    # Greek letters
    "alpha": "\u03b1",
    "beta": "β",
    "gamma": "\u03b3",
    "delta": "δ",
    "epsilon": "ε",
    "varepsilon": "ε",
    "zeta": "ζ",
    "eta": "η",
    "theta": "θ",
    "vartheta": "ϑ",
    "iota": "\u03b9",
    "kappa": "κ",
    "lambda": "λ",
    "mu": "μ",
    "nu": "\u03bd",
    "xi": "ξ",
    "pi": "π",
    "varpi": "ϖ",
    "rho": "\u03c1",
    "sigma": "\u03c3",
    "tau": "τ",
    "upsilon": "\u03c5",
    "phi": "φ",
    "varphi": "φ",
    "chi": "χ",
    "psi": "ψ",
    "omega": "ω",
    "Gamma": "Γ",
    "Delta": "Δ",
    "Theta": "Θ",
    "Lambda": "Λ",
    "Xi": "Ξ",
    "Pi": "Π",
    "Sigma": "Σ",
    "Phi": "Φ",
    "Psi": "Ψ",
    "Omega": "Ω",
}

_SIZING_CMDS = {"left", "right", "big", "Big", "bigg", "Bigg", "bigl", "bigr", "Bigl", "Bigr"}
_WRAPPER_CMDS = {"text", "textrm", "textit", "textbf", "mathrm", "mathbf", "mathit", "operatorname"}
_SPACE_ESCAPES = {",", ";", ":", " "}
_SILENT_ESCAPES = {"!"}
_MATRIX_ENV_RE = re.compile(
    r"\\begin\{(?:[pbvBV]?matrix|smallmatrix|array)\}.*?\\end\{(?:[pbvBV]?matrix|smallmatrix|array)\}",
    re.DOTALL,
)
_CASES_ENV_RE = re.compile(r"\\begin\{cases\}.*?\\end\{cases\}", re.DOTALL)
_ALIGN_ENV_RE = re.compile(r"\\(?:begin|end)\{[^}]+\}")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:?!])")


_SUBSCRIPT_CHARS = frozenset(_SUBSCRIPT_MAP.values())
_SUPERSCRIPT_CHARS = frozenset(_SUPERSCRIPT_MAP.values())
_SPACE_AFTER_OPEN_PAREN_RE = re.compile(r"\(\s+")
_SPACE_BEFORE_CLOSE_PAREN_RE = re.compile(r"\s+\)")


def _to_mapped_script(text: str, mapping: dict[str, str]) -> str | None:
    compact = text.replace(" ", "")
    if not compact:
        return None
    out: list[str] = []
    for ch in compact:
        mapped = mapping.get(ch)
        if mapped is None:
            return None
        out.append(mapped)
    return "".join(out)


def _read_delimited(s: str, idx: int, open_ch: str, close_ch: str) -> tuple[str, int] | None:
    """Read a balanced delimited group starting at or after whitespace from ``idx``."""
    n = len(s)
    pos = idx
    while pos < n and s[pos].isspace():
        pos += 1
    if pos >= n or s[pos] != open_ch:
        return None

    depth = 0
    pos += 1
    start = pos
    while pos < n:
        ch = s[pos]
        if ch == "\\" and pos + 1 < n:
            pos += 2
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            if depth == 0:
                return s[start:pos], pos + 1
            depth -= 1
        pos += 1
    return s[start:], n


def _has_outer_parens(s: str) -> bool:
    if len(s) < 2 or s[0] != "(" or s[-1] != ")":
        return False
    depth = 0
    for i, ch in enumerate(s):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0 and i < len(s) - 1:
                return False
    return depth == 0


def _needs_parens_in_fraction(expr: str, *, is_denom: bool) -> bool:
    if not expr or _has_outer_parens(expr):
        return False
    body = expr[1:] if (not is_denom and expr.startswith("-")) else expr
    if any(ch in body for ch in ("+", "-", "=", " ", "…", ",", "/")):
        return True
    return is_denom and (expr.startswith("-") or ")(" in expr)


def _format_fraction(num: str, den: str, *, allow_vulgar: bool = True) -> str:
    if allow_vulgar:
        vulgar = _VULGAR_FRACTIONS.get((num, den))
        if vulgar is not None:
            return vulgar
    num_spaced = _needs_parens_in_fraction(num, is_denom=False)
    den_spaced = _needs_parens_in_fraction(den, is_denom=True)
    num_str = f"({num})" if num_spaced else num
    den_str = f"({den})" if den_spaced else den
    sep = " / " if (" " in num or " " in den) else "/"
    return f"{num_str}{sep}{den_str}"


def _format_sqrt(arg: str, deg: str | None) -> str:
    prefix = "√"
    if deg:
        sup = _to_mapped_script(deg, _SUPERSCRIPT_MAP)
        prefix = f"{sup}√" if sup is not None else f"({deg})√"
    is_single_with_script = (
        len(arg) == 2
        and (arg[1] in _SUBSCRIPT_CHARS or arg[1] in _SUPERSCRIPT_CHARS)
        and arg[0].isalnum()
    )
    is_simple = len(arg) == 1 or is_single_with_script
    if is_simple or _has_outer_parens(arg):
        return f"{prefix}{arg}"
    return f"{prefix}({arg})"


def _read_script_operand(s: str, idx: int) -> tuple[str, int]:
    """Read a superscript/subscript operand: ``{...}``, ``(...)``, or single token."""
    braced = _read_delimited(s, idx, "{", "}")
    if braced is not None:
        return braced
    paren = _read_delimited(s, idx, "(", ")")
    if paren is not None:
        inner, end_idx = paren
        return f"({inner})", end_idx
    pos = idx
    while pos < len(s) and s[pos].isspace():
        pos += 1
    if pos >= len(s):
        return "", pos
    if s[pos] == "\\" and pos + 1 < len(s):
        end = pos + 2
        while end < len(s) and s[end].isalpha():
            end += 1
        return s[pos:end], end
    return s[pos], pos + 1


def _has_short_math_prefix(out: list[str]) -> bool:
    """Return True if accumulated output ends with a short math token (not snake_case prose)."""
    tail = "".join(out)[-12:]
    m = re.search(r"([A-Za-z0-9)\]}'\u03b1-\u03c9\u0391-\u03a9₀-₉ₐ-ₓ]+)$", tail)
    if not m:
        return False
    token = m.group(1)
    # Single/short math symbols (e.g. a, u, Q, log, sin, cos, lim) vs multi-word snake_case.
    return len(token) <= 3


def _convert_latex_expr(expr: str, *, allow_vulgar_frac: bool = True) -> str:
    """Recursively convert LaTeX math commands in ``expr`` to Unicode text."""
    out: list[str] = []
    i = 0
    n = len(expr)

    while i < n:
        ch = expr[i]

        if ch == "\\":
            if i + 1 >= n:
                i += 1
                continue
            nxt = expr[i + 1]
            if nxt == "\\":
                out.append(" ")
                i += 2
                continue
            if not nxt.isalpha():
                if nxt in _SPACE_ESCAPES:
                    out.append(" ")
                elif nxt in _SILENT_ESCAPES:
                    pass
                elif nxt in {"(", ")", "[", "]"}:
                    # Inline/display math delimiters \( \) \[ \] are stripped.
                    pass
                else:
                    out.append(nxt)
                i += 2
                continue

            j = i + 1
            while j < n and expr[j].isalpha():
                j += 1
            cmd = expr[i + 1 : j]
            i = j

            if cmd in {"frac", "dfrac", "tfrac"}:
                first = _read_delimited(expr, i, "{", "}")
                if first is not None:
                    second = _read_delimited(expr, first[1], "{", "}")
                    if second is not None:
                        num = _convert_latex_expr(first[0]).strip()
                        den = _convert_latex_expr(second[0]).strip()
                        out.append(_format_fraction(num, den, allow_vulgar=allow_vulgar_frac))
                        i = second[1]
                        continue
            elif cmd == "sqrt":
                deg_text: str | None = None
                deg_pair = _read_delimited(expr, i, "[", "]")
                scan_idx = i
                if deg_pair is not None:
                    deg_text = _convert_latex_expr(deg_pair[0]).strip()
                    scan_idx = deg_pair[1]
                arg_pair = _read_delimited(expr, scan_idx, "{", "}")
                if arg_pair is not None:
                    arg_text = _convert_latex_expr(arg_pair[0]).strip()
                    out.append(_format_sqrt(arg_text, deg_text))
                    i = arg_pair[1]
                    continue
                if scan_idx < n and not expr[scan_idx].isspace():
                    out.append(_format_sqrt(expr[scan_idx], deg_text))
                    i = scan_idx + 1
                    continue
                out.append("√")
                continue
            elif cmd in _SIZING_CMDS:
                if i < n and expr[i] == ".":
                    i += 1
                continue
            elif cmd in _WRAPPER_CMDS:
                inner_pair = _read_delimited(expr, i, "{", "}")
                if inner_pair is not None:
                    out.append(_convert_latex_expr(inner_pair[0]))
                    i = inner_pair[1]
                continue
            elif cmd in {"quad", "qquad"}:
                out.append(" ")
                continue
            elif cmd in _LATEX_SYMBOLS:
                sym = _LATEX_SYMBOLS[cmd]
                if sym.isalpha() and out and out[-1][-1:].isalnum():
                    out.append(" ")
                out.append(sym)
                if sym.isalpha() and i < n and expr[i].isalnum():
                    out.append(" ")
                continue
            else:
                out.append(cmd)
                continue

        if ch == "^":
            raw_op, next_i = _read_script_operand(expr, i + 1)
            if not raw_op:
                out.append("^")
                i += 1
                continue
            converted = _convert_latex_expr(raw_op, allow_vulgar_frac=False).strip()
            inner_unwrapped = converted[1:-1].strip() if _has_outer_parens(converted) else converted
            sup = _to_mapped_script(inner_unwrapped, _SUPERSCRIPT_MAP)
            if sup is not None:
                out.append(sup)
            elif len(inner_unwrapped) == 1:
                out.append(f"^{inner_unwrapped}")
            else:
                out.append(f"^({inner_unwrapped})")
            i = next_i
            continue

        if ch == "_":
            braced = _read_delimited(expr, i + 1, "{", "}")
            if braced is not None:
                converted = _convert_latex_expr(braced[0]).strip()
                sub = _to_mapped_script(converted, _SUBSCRIPT_MAP)
                if sub is not None:
                    out.append(sub)
                elif len(converted) <= 2 and " " not in converted:
                    out.append(f"_{converted}")
                else:
                    out.append(f"_({converted})")
                i = braced[1]
                continue
            if i + 1 < n and expr[i + 1].isalnum() and _has_short_math_prefix(out):
                sub_ch = expr[i + 1]
                mapped = _SUBSCRIPT_MAP.get(sub_ch)
                out.append(mapped if mapped is not None else f"_{sub_ch}")
                i += 2
                continue
            out.append("_")
            i += 1
            continue

        if ch == "$":
            i += 1
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def normalize_math_title(title: str) -> str:
    """Convert raw LaTeX/ASCII math in ToC titles into reader-friendly Unicode or short text."""
    collapsed = " ".join(title.split()).strip()
    if not collapsed:
        return ""
    if not any(ch in collapsed for ch in ("\\", "$", "^", "_")):
        return collapsed

    text = _MATRIX_ENV_RE.sub(" [matrix] ", collapsed)
    text = _CASES_ENV_RE.sub(" [piecewise] ", text)
    text = _ALIGN_ENV_RE.sub(" ", text)
    text = _convert_latex_expr(text)
    text = _SPACE_AFTER_OPEN_PAREN_RE.sub("(", text)
    text = _SPACE_BEFORE_CLOSE_PAREN_RE.sub(")", text)
    text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    return " ".join(text.split()).strip()


def coerce_printed_page(value: object) -> int | None:
    """Parse a printed page value into a positive integer, or return None."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, float):
        int_val = int(value)
        return int_val if int_val > 0 and float(int_val) == value else None
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit():
            num = int(stripped)
            return num if num > 0 else None
    return None


def validate_toc_entries(entries: list[TocEntry]) -> list[TocEntry]:
    """Normalize titles, validate page numbers, clamp hierarchy jumps, and warn on non-monotonicity."""
    normalized_items: list[tuple[str, int | None, int | None, int]] = []
    for raw in entries:
        title = normalize_math_title(raw.title)
        if not title:
            continue
        raw_level = raw.level if isinstance(raw.level, int) and raw.level >= 1 else 1
        normalized_items.append(
            (
                title,
                coerce_printed_page(raw.printed_page),
                coerce_printed_page(raw.pdf_page),
                raw_level,
            )
        )

    if not normalized_items:
        return []

    first_level = normalized_items[0][3]
    min_level = min(item[3] for item in normalized_items)
    # If all headings were emitted with base level > 1 (e.g., Chapters at level=2 with no Parts),
    # shift the baseline down to 1 so Chapter II..N remain siblings of Chapter I.
    level_shift = first_level - 1 if first_level > 1 and min_level == first_level else 0

    validated: list[TocEntry] = []
    prev_level = 0
    prev_printed_page: int | None = None

    for title, printed_page, pdf_page, raw_level in normalized_items:
        if printed_page is not None:
            if prev_printed_page is not None and printed_page < prev_printed_page:
                warnings.warn(
                    f"Non-monotonic ToC page number for {title!r}: "
                    f"{printed_page} follows {prev_printed_page}.",
                    UserWarning,
                    stacklevel=2,
                )
            prev_printed_page = printed_page

        shifted_level = max(1, raw_level - level_shift)
        clamped_level = min(shifted_level, prev_level + 1) if prev_level > 0 else 1
        prev_level = clamped_level

        validated.append(
            TocEntry(
                title=title,
                printed_page=printed_page,
                pdf_page=pdf_page,
                level=clamped_level,
            )
        )

    return validated
