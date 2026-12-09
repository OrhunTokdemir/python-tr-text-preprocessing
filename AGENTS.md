# AGENTS.md

Guidance for AI coding agents (Claude Code, Codex, Cursor, …) working in this repository.

## Project
`python-tr-text-preprocessing` (pip package `tr-text-preprocessing`, import name
`tr_text_preprocessing`, CLI `tr-text-preprocess`) is a Python preprocessing pipeline that
turns scraped Turkish social-media text (Twitter/X, Ekşi Sözlük) into clean, deduplicated, weakly labeled train/val/test sets for
NLP/ML (offensive-language detection).

Pipeline order (`src/tr_text_preprocessing/pipeline.py`):
`read -> normalize -> filter -> labels -> dedup -> metadata -> split -> write + report`

## Hard rules (non-negotiable)
1. **Secrets:** never open, read, print, grep, `source`, copy or summarize `.env`, `.env.*`,
   `*.env` or any secrets/credential/key file without asking the user first.
   `.env.example` is the only exception. If you see a key/token/password anywhere, warn the
   user and never repeat or store it.
2. **Git:** never commit, push or tag without the user's explicit permission, every time.
   Never add `Co-Authored-By` lines, "Generated with …" footers or any AI attribution to
   commits, PRs or tags.
3. **Data:** never commit anything inside `data/` or `out/` (only `.gitkeep` files are
   tracked). Never modify raw files in `data/` in place; all output goes to `out/`.
4. Don't add network calls or upload data to external services.
5. **UI:** the Streamlit app must bind to `127.0.0.1` only and keep telemetry off
   (`.streamlit/config.toml` + flags in `cli._cmd_ui`). Never publish or share its data.
   Keep pipeline logic out of `ui/app.py`; put testable logic in `ui/helpers.py` or the core.

## Layout
```
config/default.yaml        all pipeline options, documented
src/tr_text_preprocessing/
  cli.py                   `tr-text-preprocess run` / `tr-text-preprocess inspect`
  config.py                YAML -> dataclasses (unknown keys raise)
  pipeline.py              orchestration, report, writing
  io/readers.py            csv/tsv/txt/json/jsonl/parquet/xlsx readers (all return str columns)
  io/writers.py            parquet/csv/jsonl
  text/normalize.py        pure normalization functions + NormalizeConfig
  text/turkish.py          tr_lower/tr_upper, stopwords, slang map loader
  resources/               stopwords_tr.txt, slang_tr.txt
  clean.py                 row filters (empty, only tokens, min words, length, lang)
  labels.py                weak labels: label (0/1) + cat_* multi-hot
  dedup.py                 exact + MinHash LSH near-dup, union-find clusters
  metadata.py              datetime -> UTC, counts -> Int64, column selection
  split.py                 stratified, group-aware split
  report.py                report.json content + console summary
  ui/app.py                Streamlit UI (presentation only), launched by `tr-text-preprocess ui`
  ui/helpers.py            pure UI helpers (no streamlit import), unit tested
tests/                     pytest suite
data/                      raw inputs (git-ignored)
out/                       outputs (git-ignored)
```

## Setup & commands
```bash
python -m venv .venv
.venv/bin/pip install -e '.[dev]'         # dev includes streamlit for UI tests
.venv/bin/pytest -q                       # tests (UI tests use streamlit AppTest)
.venv/bin/ruff check src tests            # lint
.venv/bin/tr-text-preprocess inspect "data/nlp-weak labeled/tr_offensive_raw.csv"
.venv/bin/tr-text-preprocess run -i "data/nlp-weak labeled/tr_offensive_raw.csv" -c config/default.yaml
.venv/bin/tr-text-preprocess ui           # local web UI on 127.0.0.1:8501
```

## Data notes
- `data/nlp-weak labeled/tr_offensive_raw.csv`: UTF-8 with BOM, blank lines between records,
  ~40.8k rows, Turkish (older scraper version).
- Placeholders: revised scraper uses `[USER]`, `[URL]`, `[HASHTAG]`; older versions use
  `@username` and `#username`. Both formats must keep working.
  - Real usernames (`[USER]`, `@username`) map to `<user>`, never `<mask>`: for
    offensive-language training the model needs to see that a person is targeted.
  - `#username` is **not** a user: an old scraper bug replaced ordinary words (e.g. `naber`)
    with it. It maps to `<mask>` (a lost word) so it adds no fake target signal.
- Revised scraper files (e.g. `20261209-..._tr-tck.csv`) add `row_key`, `weak_tck_label`
  and `redaction_version`. Label priority per row: `weak_tck_label` (`yok` -> 0, anything
  else -> 1; `hedefsiz_kufur` -> 1 with `targeted=0`, configurable via
  `labels.untargeted_is_offensive`), else `sample_group`. Old and new files may be mixed in
  one input folder.
- Ekşi entry references `#<digits>` map to `<entry>`, not `<hashtag>`.
- Default output format is CSV (UTF-8 BOM); parquet/jsonl are selectable.
- Older weak labels: `sample_group` (`offensive_candidate` -> 1, `control` -> 0) and
  `matched_categories` (`|`-separated: profanity, insult, threat, curse, identity-based).
  They come from a lexicon search and are noisy.
- Ekşi Sözlük rows have empty `lang` and engagement columns and naive timestamps
  (treated as Europe/Istanbul).
- `data/ai-labeled/` is reserved for model-labeled data; the label step keeps an existing
  `label` column if `sample_group` is missing.

## Coding conventions
- Python ≥ 3.10, type hints, `from __future__ import annotations`, ruff (line length 100).
- Text functions in `text/normalize.py` are pure `str -> str`; add a test for each new one.
- **Never use `str.lower()`/`str.upper()` on Turkish text**: use `tr_lower` / `tr_upper`.
- New option -> add a field to the right dataclass in `config.py` (or `NormalizeConfig`) and
  document it in `config/default.yaml`.
- New input format -> add `_read_<fmt>` in `io/readers.py`, register in `_READERS`, return
  all-string columns via `_clean_frame`, add a test in `tests/test_readers.py`.
- Every step that drops rows must record counts/reasons in the report and keep the dropped
  rows (with `drop_reason`) so they can be inspected.
- Keep runs deterministic (seeded split, stable ordering).
