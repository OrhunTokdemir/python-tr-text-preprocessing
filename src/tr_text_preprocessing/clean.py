"""Row-level filters. Each returns (kept_df, dropped_df_with_reason)."""

from __future__ import annotations

import pandas as pd

from tr_text_preprocessing.config import FilterConfig
from tr_text_preprocessing.text.normalize import SPECIAL_TOKENS, is_only_tokens, tokenize


def count_words(text: str) -> int:
    return sum(1 for t in tokenize(text) if t not in SPECIAL_TOKENS and any(c.isalpha() for c in t))


def truncate_words(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    space = cut.rfind(" ")
    return cut[:space] if space > max_chars * 0.8 else cut


def apply_filters(df: pd.DataFrame, cfg: FilterConfig, text_col: str = "text_clean"
                  ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Apply filters in order; return kept rows, dropped rows (+ ``drop_reason``), counts."""
    reasons = pd.Series("", index=df.index, dtype=object)
    text = df[text_col].fillna("")

    def mark(mask: pd.Series, reason: str) -> None:
        reasons[mask & (reasons == "")] = reason

    mark(text.str.strip() == "", "empty")
    if cfg.drop_only_tokens:
        mark(text.map(is_only_tokens), "only_special_tokens")
    if cfg.min_words > 0:
        mark(text.map(count_words) < cfg.min_words, f"fewer_than_{cfg.min_words}_words")
    if cfg.max_chars and cfg.too_long == "drop":
        mark(text.str.len() > cfg.max_chars, f"longer_than_{cfg.max_chars}_chars")
    if cfg.keep_langs and cfg.lang_column in df.columns:
        lang = df[cfg.lang_column].fillna("").astype(str).str.strip().str.lower()
        bad = ~lang.isin([x.lower() for x in cfg.keep_langs])
        if cfg.keep_missing_lang:
            bad &= lang != ""
        mark(bad, "lang_not_allowed")

    dropped = df.loc[reasons != ""].assign(drop_reason=reasons[reasons != ""])
    kept = df.loc[reasons == ""].copy()
    if cfg.max_chars and cfg.too_long == "truncate":
        long_mask = kept[text_col].str.len() > cfg.max_chars
        kept["truncated"] = long_mask
        kept.loc[long_mask, text_col] = kept.loc[long_mask, text_col].map(
            lambda t: truncate_words(t, cfg.max_chars))
    counts = dropped["drop_reason"].value_counts().to_dict()
    return kept, dropped, {str(k): int(v) for k, v in counts.items()}
