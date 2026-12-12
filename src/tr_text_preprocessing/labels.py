"""Weak label derivation from scraper metadata."""

from __future__ import annotations

import re

import pandas as pd

from tr_text_preprocessing.config import LabelConfig
from tr_text_preprocessing.text.turkish import tr_lower


def _slug(name: str) -> str:
    """Column-safe category name; Turkish-aware so ``İftira`` -> ``iftira``, not ``i_ftira``."""
    return re.sub(r"\W+", "_", tr_lower(name.strip())).strip("_")


def add_labels(df: pd.DataFrame, cfg: LabelConfig) -> tuple[pd.DataFrame, dict]:
    """Add binary ``label`` and multi-hot ``cat_*`` columns. Missing source columns are skipped."""
    df = df.copy()
    info: dict = {}
    n = len(df)
    empty = pd.Series("", index=df.index)
    tck = (df[cfg.tck_column] if cfg.tck_column in df.columns else empty
           ).fillna("").astype(str).str.strip()
    has_tck = tck != ""
    has_src = cfg.source_column in df.columns

    if has_tck.any() or has_src:
        label = pd.Series(pd.NA, index=df.index, dtype="Int8")
        source = pd.Series("", index=df.index, dtype=object)
        if has_src:
            src = df[cfg.source_column].fillna("").astype(str).str.strip()
            label[:] = src.isin(cfg.positive_values).astype("int8")
            source[:] = cfg.label_source
        if has_tck.any():
            negative = tck.isin(cfg.tck_negative_values)
            untargeted = tck.isin(cfg.tck_untargeted_values)
            positive = ~negative & (cfg.untargeted_is_offensive | ~untargeted)
            label[has_tck] = positive[has_tck].astype("int8")
            source[has_tck] = cfg.tck_label_source
            df[cfg.tck_label_column] = tck
            targeted = pd.Series(pd.NA, index=df.index, dtype="Int8")
            targeted[has_tck & ~negative] = (~untargeted[has_tck & ~negative]).astype("int8")
            df[cfg.targeted_column] = targeted
            info["tck_counts"] = {str(k): int(v) for k, v in tck[has_tck].value_counts().items()}
            if has_src:
                src_pos = df[cfg.source_column].astype(str).str.strip().isin(cfg.positive_values)
                info["tck_overrides_sample_group"] = int(
                    (has_tck & (src_pos.astype("int8") != label.fillna(0))).sum())
        if label.isna().any():  # no usable source for some rows
            label = label.fillna(0)
        df[cfg.label_column] = label.astype("int8")
        df["label_source"] = source
        info["binary_from"] = {cfg.tck_label_source: int(has_tck.sum()),
                               cfg.label_source: int(n - has_tck.sum()) if has_src else 0}
    elif cfg.label_column in df.columns:
        info["binary_from"] = f"existing column {cfg.label_column!r}"
    else:
        info["binary_from"] = None

    if cfg.categories_column in df.columns:
        lists = (df[cfg.categories_column].fillna("").astype(str)
                 .map(lambda s: [c.strip() for c in s.split(cfg.categories_sep) if c.strip()]))
        cats = cfg.categories or sorted({c for row in lists for c in row})
        for cat in cats:
            df[f"{cfg.category_prefix}{_slug(cat)}"] = lists.map(lambda r, c=cat: c in r
                                                                 ).astype("int8")
        info["categories"] = cats
    return df, info
