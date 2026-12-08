"""Stratified, group-aware train/val/test split."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tr_text_preprocessing.config import SplitConfig


def split_frame(df: pd.DataFrame, cfg: SplitConfig, group_col: str | None = "dup_cluster_id"
                ) -> dict[str, pd.DataFrame]:
    """Split so each stratum keeps its proportions and no group spans two splits."""
    total = cfg.train + cfg.val + cfg.test
    if not np.isclose(total, 1.0):
        raise ValueError(f"split ratios must sum to 1 (got {total})")
    df = df.reset_index(drop=True)
    rng = np.random.default_rng(cfg.seed)

    groups = df[group_col] if group_col and group_col in df.columns else pd.Series(df.index)
    strat_cols = [c for c in cfg.stratify if c in df.columns]
    strata = (df[strat_cols].astype(str).agg("|".join, axis=1) if strat_cols
              else pd.Series("all", index=df.index))

    # one stratum per group (its first row's stratum)
    g = pd.DataFrame({"group": groups, "stratum": strata, "size": 1})
    g = g.groupby("group", sort=False).agg(stratum=("stratum", "first"), size=("size", "sum"))

    assign: dict = {}
    for _, sub in g.groupby("stratum", sort=True):
        ids = sub.index.to_numpy()
        ids = ids[rng.permutation(len(ids))]
        sizes = sub.loc[ids, "size"].to_numpy()
        # midpoint of each group's cumulative share -> tiny strata land in train, not test
        cum = (np.cumsum(sizes) - sizes / 2) / sizes.sum()
        for gid, c in zip(ids, cum, strict=True):
            assign[gid] = ("train" if c <= cfg.train + 1e-9
                           else "val" if c <= cfg.train + cfg.val + 1e-9 else "test")
    split = groups.map(assign)
    return {name: df.loc[split == name].reset_index(drop=True) for name in ("train", "val", "test")}
