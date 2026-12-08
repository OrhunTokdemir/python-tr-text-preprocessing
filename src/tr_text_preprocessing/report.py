"""Run report: JSON-serializable statistics + short console summary."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def describe_frame(df: pd.DataFrame, text_col: str = "text_clean",
                   label_col: str = "label") -> dict[str, Any]:
    info: dict[str, Any] = {"rows": int(len(df))}
    if df.empty:
        return info
    if text_col in df.columns:
        lens = df[text_col].str.len()
        info["text_chars"] = {k: round(float(v), 1) for k, v in
                              lens.describe(percentiles=[0.5, 0.95]).items() if k != "count"}
    if label_col in df.columns:
        info["label_counts"] = {str(k): int(v) for k, v in
                                df[label_col].value_counts().sort_index().items()}
    for col in ("source", "post_type"):
        if col in df.columns:
            info[f"{col}_counts"] = {str(k): int(v) for k, v in df[col].value_counts().items()}
    cats = [c for c in df.columns if c.startswith("cat_")]
    if cats:
        info["category_counts"] = {c: int(df[c].sum()) for c in cats}
    return info


def write_report(report: dict[str, Any], path: Path) -> None:
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str),
                    encoding="utf-8")


def summary_lines(report: dict[str, Any]) -> list[str]:
    steps = report.get("steps", [])
    lines = ["step                      rows_in  rows_out  dropped"]
    for s in steps:
        lines.append(f"{s['step']:<24}{s['rows_in']:>9}{s['rows_out']:>10}"
                     f"{s['rows_in'] - s['rows_out']:>9}")
    for name, info in report.get("splits", {}).items():
        lines.append(f"split {name:<6} rows={info['rows']:>7}  labels={info.get('label_counts')}")
    return lines
