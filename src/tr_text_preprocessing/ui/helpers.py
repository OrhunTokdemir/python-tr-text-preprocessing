"""Pure helpers for the Streamlit app (no Streamlit import, unit tested)."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from tr_text_preprocessing.io.readers import SUPPORTED_EXTENSIONS, read_any
from tr_text_preprocessing.text.normalize import SPECIAL_TOKENS

OUTPUT_PARTS = ("full_clean", "train", "val", "test", "dropped")
_OUTPUT_EXT_ORDER = (".csv", ".parquet", ".jsonl")

TOKEN_COLORS = {
    "<user>": "#2563eb",
    "<mask>": "#6b7280",
    "<url>": "#059669",
    "<hashtag>": "#7c3aed",
    "<entry>": "#d97706",
    "<email>": "#db2777",
    "<phone>": "#dc2626",
    "<num>": "#0891b2",
}


def _supported(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS and not p.name.startswith(".")


def list_sources(data_root: str | Path) -> list[tuple[str, Path]]:
    """Folders (holding supported files) and files under ``data_root`` as (label, path)."""
    root = Path(data_root)
    if not root.is_dir():
        return []
    out: list[tuple[str, Path]] = []
    folders = [root, *sorted(d for d in root.rglob("*") if d.is_dir())]
    for d in folders:
        n = sum(1 for f in d.rglob("*") if _supported(f))
        if n:
            rel = d.relative_to(root.parent) if d != root else Path(root.name)
            out.append((f"📁 {rel}/  ({n} file{'s' if n != 1 else ''})", d))
    for f in sorted(f for f in root.rglob("*") if _supported(f)):
        size_kb = f.stat().st_size / 1024
        size = f"{size_kb / 1024:.1f} MB" if size_kb > 1024 else f"{size_kb:.0f} KB"
        out.append((f"📄 {f.relative_to(root.parent)}  ({size})", f))
    return out


def list_runs(out_root: str | Path) -> list[Path]:
    """Output folders containing a report.json, newest first."""
    root = Path(out_root)
    if not root.is_dir():
        return []
    runs = [p.parent for p in root.glob("*/report.json")]
    return sorted(runs, key=lambda p: (p / "report.json").stat().st_mtime, reverse=True)


def output_files(out_dir: str | Path) -> dict[str, Path]:
    """Map output part (train, val, …) to its file, preferring csv > parquet > jsonl."""
    d = Path(out_dir)
    found: dict[str, Path] = {}
    for part in OUTPUT_PARTS:
        for ext in _OUTPUT_EXT_ORDER:
            f = d / f"{part}{ext}"
            if f.exists():
                found[part] = f
                break
    return found


def load_run(out_dir: str | Path) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    """Read report.json and every available output part of a run folder."""
    d = Path(out_dir)
    report = json.loads((d / "report.json").read_text(encoding="utf-8"))
    frames = {part: read_any(f) for part, f in output_files(d).items()}
    return report, frames


def steps_frame(report: dict[str, Any]) -> pd.DataFrame:
    rows = [{"step": s["step"], "rows_in": s["rows_in"], "rows_out": s["rows_out"],
             "dropped": s["rows_in"] - s["rows_out"]} for s in report.get("steps", [])]
    return pd.DataFrame(rows, columns=["step", "rows_in", "rows_out", "dropped"])


def counts_frame(frames: dict[str, pd.DataFrame], column: str,
                 parts: tuple[str, ...] = ("train", "val", "test")) -> pd.DataFrame:
    """Value counts of ``column`` per split (rows = values, columns = splits)."""
    data = {p: frames[p][column].astype(str).replace("", "∅").value_counts()
            for p in parts if p in frames and column in frames[p].columns}
    if not data:
        return pd.DataFrame()
    return pd.DataFrame(data).fillna(0).astype(int).sort_index()


def category_frame(frames: dict[str, pd.DataFrame], prefix: str = "cat_",
                   parts: tuple[str, ...] = ("train", "val", "test")) -> pd.DataFrame:
    data = {}
    for p in parts:
        if p not in frames:
            continue
        cols = [c for c in frames[p].columns if c.startswith(prefix)]
        data[p] = {c.removeprefix(prefix): pd.to_numeric(frames[p][c], errors="coerce").sum()
                   for c in cols}
    return pd.DataFrame(data).fillna(0).astype(int) if data else pd.DataFrame()


_TOKEN_SPLIT = re.compile("(" + "|".join(map(re.escape, sorted(SPECIAL_TOKENS))) + ")")


def highlight_tokens(text: str) -> str:
    """HTML-escape ``text`` and render special tokens as colored chips."""
    parts = _TOKEN_SPLIT.split(text or "")
    out = []
    for p in parts:
        if p in SPECIAL_TOKENS:
            color = TOKEN_COLORS.get(p, "#374151")
            out.append(f'<span style="background:{color};color:white;border-radius:4px;'
                       f'padding:0 4px;font-family:monospace;font-size:0.85em">'
                       f"{html.escape(p)}</span>")
        else:
            out.append(html.escape(p).replace("\n", "<br>"))
    return "".join(out)


_SAFE_NAME = re.compile(r"[^\w.\- ]+", re.UNICODE)


def safe_filename(name: str) -> str:
    base = Path(name.replace("\\", "/")).name
    base = _SAFE_NAME.sub("_", base).strip(" .") or "upload"
    return base


def save_upload(name: str, data: bytes, dest_dir: str | Path) -> Path:
    """Write uploaded bytes to ``dest_dir/<safe name>`` (never outside dest_dir)."""
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / safe_filename(name)
    if target.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"unsupported file type: {target.suffix!r}")
    target.write_bytes(data)
    return target


def default_run_name(path: str | Path) -> str:
    p = Path(path)
    return re.sub(r"\s+", "_", p.stem if p.is_file() else p.name) or "run"
