"""Format-agnostic readers. Every reader returns a ``pandas.DataFrame`` of strings.

Supported: .csv .tsv .txt .json .jsonl/.ndjson .parquet .xlsx/.xls
To add a format, write ``_read_<ext>(path, **opts)`` and register it in ``_READERS``.
"""

from __future__ import annotations

import codecs
import csv
import json
import logging
import sys
from collections.abc import Callable
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

_ENCODINGS = ("utf-8-sig", "utf-8", "cp1254", "iso-8859-9", "latin-1")  # cp1254 = Turkish Windows


def _detect_encoding(path: Path, candidates: tuple[str, ...] = _ENCODINGS) -> str:
    with path.open("rb") as fh:
        sample = fh.read(1 << 20)
        truncated = bool(fh.read(1))
    for enc in candidates:
        try:
            # Incremental decode with final=False: the 1 MiB cut may split a multibyte
            # UTF-8 char (ç, ş, ğ, ı ...); that trailing fragment must not count as an error,
            # otherwise a valid UTF-8 file falls through to iso-8859-9 and becomes mojibake.
            codecs.getincrementaldecoder(enc)().decode(sample, final=not truncated)
        except UnicodeDecodeError:
            continue
        if enc not in ("utf-8-sig", "utf-8"):
            log.warning("%s: not valid UTF-8, reading as %s", path.name, enc)
        return enc
    return "latin-1"


def _sniff_delimiter(path: Path, encoding: str, default: str = ",") -> str:
    with path.open(encoding=encoding, newline="") as fh:
        sample = fh.read(64 * 1024)
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        return default


def _clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [str(c).replace("﻿", "").strip() for c in df.columns]
    df = df.loc[:, [c for c in df.columns if c and not c.startswith("Unnamed:")]]
    # drop rows that are completely empty (e.g. CSV with blank lines between records)
    as_str = df.astype("string").fillna("")
    mask = as_str.apply(lambda s: s.str.strip() != "").any(axis=1)
    return df.loc[mask].reset_index(drop=True)


def _read_csv(path: Path, encoding: str | None = None, delimiter: str | None = None,
              **_: object) -> pd.DataFrame:
    enc = encoding or _detect_encoding(path)
    sep = delimiter or ("\t" if path.suffix.lower() == ".tsv" else _sniff_delimiter(path, enc))
    df = pd.read_csv(
        path, encoding=enc, sep=sep, dtype=str, keep_default_na=False,
        skip_blank_lines=True, engine="python" if len(sep) > 1 else "c",
        on_bad_lines="warn",
    )
    return _clean_frame(df)


def _read_txt(path: Path, encoding: str | None = None, text_column: str = "text",
              **_: object) -> pd.DataFrame:
    enc = encoding or _detect_encoding(path)
    lines = [ln.rstrip("\r\n") for ln in path.read_text(encoding=enc).splitlines()]
    return _clean_frame(pd.DataFrame({text_column: [ln for ln in lines if ln.strip()]}))


def _read_jsonl(path: Path, encoding: str | None = None, **_: object) -> pd.DataFrame:
    enc = encoding or _detect_encoding(path)
    records = []
    with path.open(encoding=enc) as fh:
        for ln in fh:
            ln = ln.strip()
            if ln:
                records.append(json.loads(ln))
    return _clean_frame(pd.json_normalize(records).astype(str).replace({"nan": "", "None": ""}))


def _read_json(path: Path, encoding: str | None = None, records_key: str | None = None,
               **_: object) -> pd.DataFrame:
    enc = encoding or _detect_encoding(path)
    text = path.read_text(encoding=enc).strip()
    if not text.startswith(("[", "{")):
        return _read_jsonl(path, encoding=enc)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return _read_jsonl(path, encoding=enc)
    if isinstance(data, dict):
        if records_key:
            data = data[records_key]
        else:  # first list-valued key, else single record
            lists = [v for v in data.values() if isinstance(v, list)]
            data = lists[0] if lists else [data]
    return _clean_frame(pd.json_normalize(data).astype(str).replace({"nan": "", "None": ""}))


def _read_parquet(path: Path, **_: object) -> pd.DataFrame:
    df = pd.read_parquet(path)
    return _clean_frame(df.astype("string").fillna("").astype(str))


def _read_excel(path: Path, sheet: str | int | None = 0, **_: object) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=sheet, dtype=str, keep_default_na=False)
    if isinstance(df, dict):  # sheet=None -> all sheets
        df = pd.concat([d.assign(sheet=name) for name, d in df.items()], ignore_index=True)
    return _clean_frame(df)


_READERS: dict[str, Callable[..., pd.DataFrame]] = {
    ".csv": _read_csv,
    ".tsv": _read_csv,
    ".txt": _read_txt,
    ".json": _read_json,
    ".jsonl": _read_jsonl,
    ".ndjson": _read_jsonl,
    ".parquet": _read_parquet,
    ".xlsx": _read_excel,
    ".xls": _read_excel,
}
SUPPORTED_EXTENSIONS = frozenset(_READERS)


def read_any(path: str | Path, **opts: object) -> pd.DataFrame:
    """Read a single file, dispatching on extension."""
    p = Path(path)
    reader = _READERS.get(p.suffix.lower())
    if reader is None:
        raise ValueError(f"unsupported file type {p.suffix!r} ({p}); "
                         f"supported: {sorted(SUPPORTED_EXTENSIONS)}")
    return reader(p, **opts)


def list_inputs(path: str | Path) -> list[Path]:
    p = Path(path)
    if p.is_file():
        return [p]
    if p.is_dir():
        return sorted(f for f in p.rglob("*")
                      if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
                      and not f.name.startswith("."))
    raise FileNotFoundError(p)


def read_path(path: str | Path, **opts: object) -> pd.DataFrame:
    """Read a file or every supported file in a directory (recursively) into one frame.

    Adds a ``source_file`` column with the originating file name.
    """
    files = list_inputs(path)
    if not files:
        raise FileNotFoundError(f"no supported files under {path}")
    frames = [read_any(f, **opts).assign(source_file=f.name) for f in files]
    return pd.concat(frames, ignore_index=True).fillna("")
