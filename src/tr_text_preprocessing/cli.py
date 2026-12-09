"""Command line interface: ``tr-text-preprocess run`` / ``tr-text-preprocess inspect``."""

from __future__ import annotations

import argparse
import importlib.util
import logging
import os
import subprocess
import sys
from pathlib import Path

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


def _open_browser_when_ready(url: str, timeout: float = 30.0) -> None:
    """Poll Streamlit's health endpoint, then open the UI in the default browser."""
    import time
    import urllib.request
    import webbrowser

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/_stcore/health", timeout=1) as resp:
                if resp.status == 200:
                    webbrowser.open(url)
                    return
        except OSError:
            time.sleep(0.3)


def _cmd_ui(args: argparse.Namespace) -> int:
    if importlib.util.find_spec("streamlit") is None:
        print("streamlit is not installed. Install the UI extra:\n"
              "  .venv/bin/pip install -e '.[ui]'", file=sys.stderr)
        return 1
    app = Path(__file__).parent / "ui" / "app.py"
    url = f"http://127.0.0.1:{args.port}"
    env = {**os.environ, "TR_TEXT_PREPROCESSING_ROOT": str(Path(args.root).resolve())}
    cmd = [sys.executable, "-m", "streamlit", "run", str(app),
           "--server.address", "127.0.0.1",          # local only: data stays on this machine
           "--server.port", str(args.port),
           "--browser.gatherUsageStats", "false",    # no telemetry
           # headless: skips Streamlit's first-run interactive e-mail prompt (it would block
           # startup); we open the browser ourselves below.
           "--server.headless", "true"]
    print(f"UI on {url}  (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        import threading
        threading.Thread(target=_open_browser_when_ready, args=(url,), daemon=True).start()
    try:
        return subprocess.call(cmd, env=env, stdin=subprocess.DEVNULL)
    except KeyboardInterrupt:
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

    u = sub.add_parser("ui", help="open the local web UI (Streamlit, 127.0.0.1 only)")
    u.add_argument("--port", type=int, default=8501)
    u.add_argument("--root", default=".", help="project root holding data/ out/ config/")
    u.add_argument("--no-browser", action="store_true", help="don't open a browser tab")
    u.set_defaults(func=_cmd_ui)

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
