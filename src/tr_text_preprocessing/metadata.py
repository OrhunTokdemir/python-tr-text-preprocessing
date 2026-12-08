"""Metadata typing: datetimes -> UTC, counts -> nullable ints, column selection."""

from __future__ import annotations

import pandas as pd

from tr_text_preprocessing.config import MetadataConfig

_TZ_SUFFIX = r"(?:Z|[+-]\d{2}:?\d{2})$"


def parse_datetimes(s: pd.Series, naive_tz: str) -> pd.Series:
    """Parse mixed ISO timestamps. Values without an offset are localized to ``naive_tz``."""
    s = s.fillna("").astype(str).str.strip()
    has_tz = s.str.contains(_TZ_SUFFIX, regex=True)
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns, UTC]")
    if has_tz.any():
        out[has_tz] = pd.to_datetime(s[has_tz], utc=True, errors="coerce", format="mixed")
    naive = ~has_tz & (s != "")
    if naive.any():
        parsed = pd.to_datetime(s[naive], errors="coerce", format="mixed")
        out[naive] = parsed.dt.tz_localize(naive_tz, ambiguous="NaT",
                                           nonexistent="NaT").dt.tz_convert("UTC")
    return out


def apply_metadata(df: pd.DataFrame, cfg: MetadataConfig) -> pd.DataFrame:
    df = df.copy()
    for col in cfg.datetime_columns:
        if col in df.columns:
            df[col] = parse_datetimes(df[col], cfg.naive_timezone)
    for col in cfg.numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col].replace("", pd.NA), errors="coerce").astype("Int64")
    if cfg.keep_columns is not None:
        df = df[[c for c in cfg.keep_columns if c in df.columns]]
    if cfg.drop_columns:
        df = df.drop(columns=[c for c in cfg.drop_columns if c in df.columns])
    return df
