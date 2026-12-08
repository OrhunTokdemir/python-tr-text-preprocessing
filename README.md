# python-tr-text-preprocessing

Preprocessing pipeline for scraped Turkish text: Unicode fixing, Turkish-aware normalization,
filtering, exact and near-duplicate removal (MinHash LSH), weak labels, stratified
train/val/test split and a JSON report.

## Install
```bash
python -m venv .venv
.venv/bin/pip install -e '.[dev]'
```

## Usage
```bash
# look at an input
tr-text-preprocess inspect "data/nlp-weak labeled/tr_offensive_raw.csv"

# full pipeline (file or folder; csv, tsv, txt, json, jsonl, parquet, xlsx)
tr-text-preprocess run -i "data/nlp-weak labeled/tr_offensive_raw.csv" -c config/default.yaml
tr-text-preprocess run -i data/ -o out -n all_sources -f csv parquet   # several formats
```

Outputs in `out/<name>/`: `train|val|test.csv`, `full_clean.csv`, `dropped.csv`
(every removed row with `drop_reason`), `report.json`, `config_used.yaml`.
Default format is **CSV** (UTF-8 with BOM, Excel friendly); choose others with `-f parquet`,
`-f jsonl` or `output.formats` in the config.

### Labels
| Column | Meaning |
|---|---|
| `label` | binary 0/1. From `weak_tck_label` when present (`yok` → 0, else 1), otherwise from `sample_group` (`offensive_candidate` → 1) |
| `label_tck` | multiclass: `yok`, `hedefsiz_kufur`, `tck125_sovme`, `tck125_isnat`, `tck216_asagilama` |
| `targeted` | 1 = TCK offence (targeted), 0 = untargeted profanity, empty = not offensive |
| `cat_*` | multi-hot from `matched_categories` |
| `label_source` | `weak_tck` or `weak_lexicon` |

### Normalization (default)
| Step | Example |
|---|---|
| Unicode fix (ftfy, NFC, invisible chars) | `a​b` → `ab` |
| HTML unescape | `&amp;gt;` → `>` |
| Placeholders (new + old scraper) | `[USER]`, `@username` → `<user>`; `[URL]` → `<url>`; `[HASHTAG]` → `<hashtag>`; `#username` (old scraper bug, a lost word) → `<mask>` |
| E-mail / URL / phone / mention / hashtag | `<email>`, `<url>`, `<phone>`, `<user>`, `<hashtag>` |
| Turkish lowercase | `İSTANBUL ISPARTA` → `istanbul ısparta` |
| Elongation | `çoooook` → `çook` |
| Repeated punctuation | `!!!!!` → `!!` |
| Slang / abbreviations | `slm knk aq` → `selam kanka amk` |
| Ekşi entry refs | `(bkz: #187537743)` → `(bkz: <entry> )` |
| Optional | punctuation removal, `<num>`, stopword removal, emoji demojize/remove |

All options are documented in [`config/default.yaml`](config/default.yaml).

## Tests
```bash
.venv/bin/pytest -q
```
