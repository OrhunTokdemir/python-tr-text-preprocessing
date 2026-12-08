"""Exact + near-duplicate detection (MinHash LSH over character n-grams).

Duplicates are grouped into clusters with union-find; one representative per cluster
is kept. Clusters whose members carry different labels are "conflicts" and are handled
by ``conflict_policy``.
"""

from __future__ import annotations

import hashlib
from collections import Counter

import numpy as np
import pandas as pd
from datasketch import MinHash, MinHashLSH
from tqdm.auto import tqdm

from tr_text_preprocessing.config import DedupConfig


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def shingles(text: str, k: int) -> set[bytes]:
    text = " ".join(text.split())
    if len(text) <= k:
        return {text.encode("utf-8")}
    return {text[i : i + k].encode("utf-8") for i in range(len(text) - k + 1)}


def minhash(text: str, k: int, num_perm: int, seed: int = 1) -> MinHash:
    m = MinHash(num_perm=num_perm, seed=seed)
    m.update_batch(list(shingles(text, k)))
    return m


def find_clusters(texts: list[str], cfg: DedupConfig, show_progress: bool = True
                  ) -> np.ndarray:
    """Return a cluster id per text (id = smallest member position)."""
    n = len(texts)
    uf = UnionFind(n)

    if cfg.exact:
        first: dict[str, int] = {}
        for i, t in enumerate(texts):
            h = hashlib.blake2b(t.encode("utf-8"), digest_size=16).hexdigest()
            if h in first:
                uf.union(first[h], i)
            else:
                first[h] = i

    if cfg.near and n > 1:
        lsh = MinHashLSH(threshold=cfg.threshold, num_perm=cfg.num_perm)
        sigs: list[MinHash] = []
        it = tqdm(texts, desc="minhash", disable=not show_progress, leave=False)
        for i, t in enumerate(it):
            m = minhash(t, cfg.shingle_size, cfg.num_perm)
            sigs.append(m)
            for j in lsh.query(m):
                # LSH returns candidates; verify with the estimated Jaccard
                if m.jaccard(sigs[j]) >= cfg.threshold:
                    uf.union(i, j)
            lsh.insert(i, m)

    return np.array([uf.find(i) for i in range(n)], dtype=np.int64)


def deduplicate(df: pd.DataFrame, cfg: DedupConfig, text_col: str = "text_clean",
                label_col: str | None = "label", show_progress: bool = True
                ) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (kept, dropped, stats). Adds ``dup_cluster_id`` / ``dup_cluster_size``."""
    df = df.reset_index(drop=True)
    if df.empty or not (cfg.exact or cfg.near):
        return df, df.iloc[0:0], {"clusters_with_duplicates": 0}

    clusters = find_clusters(df[text_col].fillna("").tolist(), cfg, show_progress)
    df = df.assign(dup_cluster_id=clusters)
    df["dup_cluster_size"] = df.groupby("dup_cluster_id")["dup_cluster_id"].transform("size")

    has_label = label_col is not None and label_col in df.columns
    # representative priority: positive label (if policy says so) > longer text > earlier row
    order = pd.DataFrame({
        "pos": df[label_col].fillna(0).astype(int) if has_label else 0,
        "len": df[text_col].str.len(),
        "pos_idx": -np.arange(len(df)),
    })
    if cfg.conflict_policy != "keep_positive":
        order["pos"] = 0
    ranked = order.sort_values(["pos", "len", "pos_idx"], ascending=False).index
    rep_idx = df.loc[ranked].drop_duplicates("dup_cluster_id").index

    conflict_ids: set[int] = set()
    if has_label:
        nunique = df.groupby("dup_cluster_id")[label_col].nunique()
        conflict_ids = set(nunique[nunique > 1].index)
    df["dup_label_conflict"] = df["dup_cluster_id"].isin(conflict_ids)

    keep = pd.Series(False, index=df.index)
    keep[rep_idx] = True
    reason = pd.Series("duplicate", index=df.index, dtype=object)
    if cfg.conflict_policy == "drop" and conflict_ids:
        conflict_mask = df["dup_label_conflict"]
        keep &= ~conflict_mask
        reason[conflict_mask] = "label_conflict"
    elif cfg.conflict_policy not in ("keep_positive", "drop"):
        raise ValueError(f"unknown conflict_policy {cfg.conflict_policy!r}")

    kept = df.loc[keep].copy()
    dropped = df.loc[~keep].assign(drop_reason=reason[~keep])
    sizes = df.drop_duplicates("dup_cluster_id")["dup_cluster_size"]
    stats = {
        "clusters_with_duplicates": int((sizes > 1).sum()),
        "rows_in_duplicate_clusters": int(sizes[sizes > 1].sum()),
        "largest_cluster": int(sizes.max()),
        "cluster_size_histogram": {str(k): int(v) for k, v in
                                   sorted(Counter(sizes[sizes > 1].tolist()).items())},
        "label_conflict_clusters": len(conflict_ids),
        "dropped": {str(k): int(v) for k, v in dropped["drop_reason"].value_counts().items()},
    }
    return kept, dropped, stats
