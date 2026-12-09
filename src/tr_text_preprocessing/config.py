"""Pipeline configuration: YAML file -> nested dataclasses (missing keys use defaults)."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from tr_text_preprocessing.text.normalize import NormalizeConfig


@dataclass
class InputConfig:
    text_column: str = "text"
    encoding: str | None = None        # None = auto-detect
    delimiter: str | None = None       # None = sniff
    sheet: str | int | None = 0        # excel sheet (None = all sheets)
    records_key: str | None = None     # json: key holding the record list


@dataclass
class FilterConfig:
    enabled: bool = True
    drop_only_tokens: bool = True      # e.g. "<user> <url> 😂"
    min_words: int = 1                 # real words, special tokens excluded
    max_chars: int = 2000
    too_long: str = "truncate"         # truncate | drop
    lang_column: str = "lang"
    keep_langs: list[str] = field(default_factory=lambda: ["tr"])
    keep_missing_lang: bool = True     # rows with empty lang (e.g. eksisozluk) are kept


@dataclass
class DedupConfig:
    exact: bool = True
    near: bool = True
    threshold: float = 0.85            # estimated Jaccard similarity
    num_perm: int = 128
    shingle_size: int = 5              # character n-grams
    conflict_policy: str = "keep_positive"  # keep_positive | drop
    save_dropped: bool = True


@dataclass
class LabelConfig:
    enabled: bool = True
    # 1) preferred: weak TCK label (revised scraper). Rows where it is empty fall back to 2).
    tck_column: str = "weak_tck_label"
    tck_negative_values: list[str] = field(default_factory=lambda: ["yok"])
    tck_untargeted_values: list[str] = field(default_factory=lambda: ["hedefsiz_kufur"])
    untargeted_is_offensive: bool = True   # hedefsiz_kufur -> label 1 (targeted=0)
    tck_label_column: str = "label_tck"    # multiclass copy of tck_column
    targeted_column: str = "targeted"      # 1 = TCK offence, 0 = untargeted, <NA> = not offensive
    # 2) fallback: sample_group (older scraper versions)
    source_column: str = "sample_group"
    positive_values: list[str] = field(default_factory=lambda: ["offensive_candidate"])
    label_column: str = "label"
    categories_column: str = "matched_categories"
    categories_sep: str = "|"
    categories: list[str] | None = None  # None = auto-detect from data
    category_prefix: str = "cat_"
    label_source: str = "weak_lexicon"     # for rows labeled from source_column
    tck_label_source: str = "weak_tck"     # for rows labeled from tck_column


@dataclass
class MetadataConfig:
    datetime_columns: list[str] = field(default_factory=lambda: ["created_at"])
    naive_timezone: str = "Europe/Istanbul"   # tz for timestamps without offset
    numeric_columns: list[str] = field(default_factory=lambda: [
        "like_count", "repost_count", "reply_count", "quote_count",
        "view_count", "favorite_count",
    ])
    keep_columns: list[str] | None = None     # None = keep all
    drop_columns: list[str] = field(default_factory=list)


@dataclass
class SplitConfig:
    enabled: bool = True
    train: float = 0.8
    val: float = 0.1
    test: float = 0.1
    stratify: list[str] = field(default_factory=lambda: ["label", "source"])
    seed: int = 42


@dataclass
class OutputConfig:
    formats: list[str] = field(default_factory=lambda: ["csv"])  # csv | parquet | jsonl
    write_full: bool = True


@dataclass
class Config:
    input: InputConfig = field(default_factory=InputConfig)
    normalize: NormalizeConfig = field(default_factory=NormalizeConfig)
    filter: FilterConfig = field(default_factory=FilterConfig)
    dedup: DedupConfig = field(default_factory=DedupConfig)
    labels: LabelConfig = field(default_factory=LabelConfig)
    metadata: MetadataConfig = field(default_factory=MetadataConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _build(cls: type, data: dict[str, Any] | None):
    data = data or {}
    known = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise ValueError(f"unknown config keys for {cls.__name__}: {sorted(unknown)}")
    kwargs = {}
    for name, value in data.items():
        default = getattr(cls(), name)
        kwargs[name] = _build(type(default), value) if dataclasses.is_dataclass(default) else value
    return cls(**kwargs)


def load_config(path: str | Path | None = None) -> Config:
    if path is None:
        return Config()
    with open(path, encoding="utf-8") as fh:
        return _build(Config, yaml.safe_load(fh) or {})


def config_to_yaml(cfg: Config) -> str:
    return yaml.safe_dump(cfg.to_dict(), allow_unicode=True, sort_keys=False)


def config_from_yaml(text: str) -> Config:
    return _build(Config, yaml.safe_load(text) or {})


def dump_config(cfg: Config, path: str | Path) -> None:
    Path(path).write_text(config_to_yaml(cfg), encoding="utf-8")
