"""Command line interface: ``tr-text-preprocess run`` / ``tr-text-preprocess inspect``."""

from __future__ import annotations

import argparse
import logging
import sys

from tr_text_preprocessing import __version__
from tr_text_preprocessing.config import load_config
from tr_text_preprocessing.io.readers import read_path
from tr_text_preprocessing.report import summary_lines


def _cmd_run(args: argparse.Namespace) -> int:
    from tr_text_preprocessing.pipeline import run

    cfg = load_config(args.config)
    if args.format:
        cfg.output.formats = args.format
    if args.text_column:
        cfg.input.text_column = args.text_column
    if args.no_split:
        cfg.split.enabled = False
    if args.no_near_dedup:
        cfg.dedup.near = False
    result = run(args.input, args.output, cfg, name=args.name, show_progress=not args.quiet)
    print(f"rows read: {result.report['rows_read']}")
    print("\n".join(summary_lines(result.report)))
    print(f"\noutputs -> {result.out_dir}")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    df = read_path(args.input)
    print(f"rows: {len(df)}  columns: {len(df.columns)}")
    for c in df.columns:
        s = df[c].astype(str)
        empty = int((s.str.strip() == "").sum())
        print(f"  {c:<22} empty={empty:<7} unique={s.nunique():<7} e.g. {s.iloc[0][:60]!r}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tr-text-preprocess",
                                description="Turkish text (NLP) preprocessing pipeline")
    p.add_argument("--version", action="version", version=f"tr-text-preprocess {__version__}")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="run the full pipeline")
    r.add_argument("-i", "--input", required=True, help="input file or folder")
    r.add_argument("-o", "--output", default="out", help="output root folder (default: out)")
    r.add_argument("-c", "--config", default=None, help="YAML config (default: built-in)")
    r.add_argument("-n", "--name", default=None, help="output subfolder name")
    r.add_argument("-f", "--format", nargs="+", choices=["csv", "parquet", "jsonl"],
                   help="output format(s): csv (default), parquet, jsonl; overrides config")
    r.add_argument("--text-column", default=None)
    r.add_argument("--no-split", action="store_true")
    r.add_argument("--no-near-dedup", action="store_true")
    r.add_argument("-q", "--quiet", action="store_true", help="hide progress bars")
    r.set_defaults(func=_cmd_run)

    i = sub.add_parser("inspect", help="show columns / emptiness of an input")
    i.add_argument("input")
    i.set_defaults(func=_cmd_inspect)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(message)s")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
