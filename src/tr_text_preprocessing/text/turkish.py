"""Turkish-specific casing helpers and resources.

Python's ``str.lower()`` maps ``I`` -> ``i`` and ``İ`` -> ``i̇`` (i + combining dot),
which is wrong for Turkish. Always use :func:`tr_lower` / :func:`tr_upper`.
"""

from __future__ import annotations

from functools import lru_cache
from importlib import resources

_LOWER_MAP = str.maketrans({"I": "ı", "İ": "i"})
_UPPER_MAP = str.maketrans({"i": "İ", "ı": "I"})


def tr_lower(text: str) -> str:
    """Turkish-aware lowercase (I -> ı, İ -> i)."""
    return text.translate(_LOWER_MAP).lower()


def tr_upper(text: str) -> str:
    """Turkish-aware uppercase (i -> İ, ı -> I)."""
    return text.translate(_UPPER_MAP).upper()


def _read_resource(name: str) -> list[str]:
    res = resources.files("tr_text_preprocessing.resources").joinpath(name)
    raw = res.read_text(encoding="utf-8")
    return [ln.strip() for ln in raw.splitlines() if ln.strip() and not ln.startswith("#")]


@lru_cache(maxsize=1)
def stopwords() -> frozenset[str]:
    """Built-in Turkish stopword list (lowercase)."""
    return frozenset(tr_lower(w) for w in _read_resource("stopwords_tr.txt"))


@lru_cache(maxsize=4)
def slang_map(path: str | None = None) -> dict[str, str]:
    """Slang/abbreviation -> canonical form. Format per line: ``variant<TAB or =>canonical``.

    ``path=None`` loads the built-in map; otherwise a user file.
    """
    if path is None:
        lines = _read_resource("slang_tr.txt")
    else:
        with open(path, encoding="utf-8") as fh:
            lines = [ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")]
    out: dict[str, str] = {}
    for ln in lines:
        sep = "\t" if "\t" in ln else "="
        if sep not in ln:
            continue
        k, v = ln.split(sep, 1)
        out[tr_lower(k.strip())] = tr_lower(v.strip())
    return out
