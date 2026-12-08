"""Writers for processed frames."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

FORMATS = ("csv", "parquet", "jsonl")


def _iso_datetimes(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].map(lambda v: v.isoformat() if pd.notna(v) else "")
    return out


def write_frame(df: pd.DataFrame, path_stem: str | Path, fmt: str = "csv") -> Path:
    """Write ``df`` to ``<path_stem>.<fmt>`` and return the written path."""
    stem = Path(path_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "parquet":
        out = stem.with_suffix(".parquet")
        df.to_parquet(out, index=False)
    elif fmt == "csv":
        out = stem.with_suffix(".csv")
        # utf-8-sig: Excel shows Turkish characters correctly; multiline text stays quoted
        _iso_datetimes(df).to_csv(out, index=False, encoding="utf-8-sig")
    elif fmt == "jsonl":
        out = stem.with_suffix(".jsonl")
        df.to_json(out, orient="records", lines=True, force_ascii=False, date_format="iso")
    else:
        raise ValueError(f"unknown format {fmt!r}; choose from {FORMATS}")
    return out
