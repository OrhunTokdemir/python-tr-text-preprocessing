"""End-to-end pipeline:

read -> normalize -> filter -> labels -> dedup -> metadata -> split -> write + report
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from tr_text_preprocessing.clean import apply_filters
from tr_text_preprocessing.config import Config, dump_config
from tr_text_preprocessing.dedup import deduplicate
from tr_text_preprocessing.io.readers import list_inputs, read_path
from tr_text_preprocessing.io.writers import write_frame
from tr_text_preprocessing.labels import add_labels
from tr_text_preprocessing.metadata import apply_metadata
from tr_text_preprocessing.report import describe_frame, write_report
from tr_text_preprocessing.split import split_frame
from tr_text_preprocessing.text.normalize import normalize_text

log = logging.getLogger(__name__)

StepCallback = Callable[[str, dict], None]


@dataclass
class PipelineResult:
    data: pd.DataFrame
    splits: dict[str, pd.DataFrame]
    dropped: pd.DataFrame
    report: dict[str, Any] = field(default_factory=dict)
    out_dir: Path | None = None


def _step(report: dict, name: str, before: int, after: int, **extra: Any) -> None:
    report["steps"].append({"step": name, "rows_in": before, "rows_out": after, **extra})
    log.info("%-12s %7d -> %7d", name, before, after)


def process_frame(df: pd.DataFrame, cfg: Config, show_progress: bool = True,
                  on_step: StepCallback | None = None) -> PipelineResult:
    """Run every in-memory step on an already loaded frame.

    ``on_step(name, info)`` is called after each step (e.g. for UI progress).
    """
    report: dict[str, Any] = {"steps": []}

    def step(name: str, before: int, after: int, **extra: Any) -> None:
        _step(report, name, before, after, **extra)
        if on_step is not None:
            on_step(name, report["steps"][-1])

    text_col = cfg.input.text_column
    if text_col not in df.columns:
        raise KeyError(f"text column {text_col!r} not found; columns: {list(df.columns)}")
    dropped_parts: list[pd.DataFrame] = []

    # normalize
    df = df.rename(columns={text_col: "text_raw"}) if text_col != "text_raw" else df.copy()
    df["text_clean"] = df["text_raw"].map(lambda t: normalize_text(t, cfg.normalize))
    step("normalize", len(df), len(df))

    # filter
    if cfg.filter.enabled:
        n = len(df)
        df, dropped, counts = apply_filters(df, cfg.filter)
        dropped_parts.append(dropped.assign(drop_stage="filter"))
        step("filter", n, len(df), reasons=counts)

    # labels (before dedup so conflicts can be resolved)
    if cfg.labels.enabled:
        df, info = add_labels(df, cfg.labels)
        report["labels"] = info
        step("labels", len(df), len(df))
    label_col = cfg.labels.label_column if cfg.labels.label_column in df.columns else None

    # dedup
    if cfg.dedup.exact or cfg.dedup.near:
        n = len(df)
        df, dropped, stats = deduplicate(df, cfg.dedup, label_col=label_col,
                                         show_progress=show_progress)
        dropped_parts.append(dropped.assign(drop_stage="dedup"))
        step("dedup", n, len(df), **stats)

    # metadata
    df = apply_metadata(df, cfg.metadata)
    step("metadata", len(df), len(df))
    df = df.reset_index(drop=True)

    splits: dict[str, pd.DataFrame] = {}
    if cfg.split.enabled and len(df):
        splits = split_frame(df, cfg.split)
        report["splits"] = {k: describe_frame(v, label_col=label_col or "label")
                            for k, v in splits.items()}
    report["final"] = describe_frame(df, label_col=label_col or "label")

    dropped_all = (pd.concat(dropped_parts, ignore_index=True) if dropped_parts
                   else pd.DataFrame())
    return PipelineResult(df, splits, dropped_all, report)


def _stringify_objects(df: pd.DataFrame) -> pd.DataFrame:
    """Parquet needs one type per column: fix object columns with mixed values/NaN."""
    df = df.copy()
    for c in df.columns:
        if df[c].dtype != object:
            continue
        kind = pd.api.types.infer_dtype(df[c], skipna=True)
        if kind == "boolean":
            df[c] = df[c].astype("boolean")
        elif kind == "integer":
            df[c] = df[c].astype("Int64")
        else:
            df[c] = df[c].map(lambda v: "" if v is None or (isinstance(v, float) and v != v)
                              else str(v))
    return df


def run(input_path: str | Path, out_root: str | Path, cfg: Config,
        name: str | None = None, show_progress: bool = True,
        on_step: StepCallback | None = None) -> PipelineResult:
    """Read input (file or folder), process, write results under ``out_root/<name>/``."""
    t0 = time.perf_counter()
    input_path = Path(input_path)
    files = list_inputs(input_path)
    raw = read_path(input_path, text_column=cfg.input.text_column, encoding=cfg.input.encoding,
                    delimiter=cfg.input.delimiter, sheet=cfg.input.sheet,
                    records_key=cfg.input.records_key)
    if on_step is not None:
        on_step("read", {"step": "read", "rows_in": len(raw), "rows_out": len(raw),
                         "files": [str(f) for f in files]})
    result = process_frame(raw, cfg, show_progress=show_progress, on_step=on_step)
    result.report = {
        "input": str(input_path),
        "input_files": [str(f) for f in files],
        "rows_read": int(len(raw)),
        **result.report,
    }

    out_dir = Path(out_root) / (name or input_path.stem.replace(" ", "_"))
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for fmt in cfg.output.formats:
        if cfg.output.write_full:
            written.append(str(write_frame(_stringify_objects(result.data),
                                           out_dir / "full_clean", fmt)))
        for split_name, part in result.splits.items():
            written.append(str(write_frame(_stringify_objects(part), out_dir / split_name, fmt)))
        if cfg.dedup.save_dropped and not result.dropped.empty:
            written.append(str(write_frame(_stringify_objects(result.dropped),
                                           out_dir / "dropped", fmt)))
    dump_config(cfg, out_dir / "config_used.yaml")
    result.report["outputs"] = written
    result.report["seconds"] = round(time.perf_counter() - t0, 2)
    write_report(result.report, out_dir / "report.json")
    if on_step is not None:
        on_step("write", {"step": "write", "outputs": written, "out_dir": str(out_dir)})
    result.out_dir = out_dir
    return result
