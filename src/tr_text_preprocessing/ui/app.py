"""Streamlit UI for tr-text-preprocessing.

Launch: ``tr-text-preprocess ui`` (binds to 127.0.0.1, telemetry off).
Project root (holding data/, out/, config/) = $TR_TEXT_PREPROCESSING_ROOT or the current dir.
All pipeline logic lives in the package; this file is only presentation.
"""

from __future__ import annotations

import copy
import os
import random
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

from tr_text_preprocessing import __version__
from tr_text_preprocessing.config import Config, config_to_yaml, load_config
from tr_text_preprocessing.io.readers import SUPPORTED_EXTENSIONS, read_path
from tr_text_preprocessing.pipeline import run
from tr_text_preprocessing.text.normalize import SPECIAL_TOKENS, normalize_text, tokenize
from tr_text_preprocessing.ui.helpers import (
    category_frame,
    counts_frame,
    default_run_name,
    highlight_tokens,
    list_runs,
    list_sources,
    load_run,
    output_files,
    save_upload,
    steps_frame,
)

ROOT = Path(os.environ.get("TR_TEXT_PREPROCESSING_ROOT", os.getcwd())).resolve()
DATA_DIR, OUT_DIR, CONFIG_DIR = ROOT / "data", ROOT / "out", ROOT / "config"
UPLOAD_DIR = DATA_DIR / "uploads"
EXAMPLE = ("@username SEN ÇOOOOK SALAKSIN!!!! slm knk aq [USER] #username bak [URL] "
           "(bkz: #187537743)")

st.set_page_config(page_title="TR text preprocessing", page_icon="🧹", layout="wide")


# ------------------------------------------------------------------ cached loaders
@st.cache_data(show_spinner="Reading input…", max_entries=4)
def _read_input(path: str, mtime: float, text_column: str) -> pd.DataFrame:
    return read_path(path, text_column=text_column)


@st.cache_data(show_spinner="Loading run…", max_entries=4)
def _load_run(path: str, mtime: float):
    return load_run(path)


def _mtime(p: Path) -> float:
    if p.is_file():
        return p.stat().st_mtime
    return max((f.stat().st_mtime for f in p.rglob("*") if f.is_file()), default=0.0)


# ------------------------------------------------------------------ sidebar: config
def sidebar_config() -> Config:
    st.sidebar.title("🧹 TR text preprocessing")
    st.sidebar.caption(f"v{__version__} · root: `{ROOT}`")

    configs = sorted(CONFIG_DIR.glob("*.yaml")) if CONFIG_DIR.is_dir() else []
    names = ["(built-in defaults)"] + [c.name for c in configs]
    default_idx = names.index("default.yaml") if "default.yaml" in names else 0
    chosen = st.sidebar.selectbox("Base config", names, index=default_idx)
    base = Config() if chosen == names[0] else load_config(CONFIG_DIR / chosen)
    cfg = copy.deepcopy(base)
    k = f"{chosen}:"  # widget keys depend on base config so switching resets them

    sb = st.sidebar
    with sb.expander("Normalization", expanded=True):
        n = cfg.normalize
        n.lowercase = st.toggle("Turkish lowercase (I→ı, İ→i)", n.lowercase, key=k + "lc")
        n.slang = st.toggle("Slang map (slm→selam, aq→amk)", n.slang, key=k + "slang")
        n.elongation_max = 2 if st.toggle("Shorten elongations (çoooook→çook)",
                                          bool(n.elongation_max), key=k + "elong") else 0
        n.punct_repeat_max = 2 if st.toggle("Squeeze punctuation (!!!!→!!)",
                                            bool(n.punct_repeat_max), key=k + "punct") else 0
        n.emoji = st.selectbox("Emoji", ["keep", "demojize", "remove"],
                               ["keep", "demojize", "remove"].index(n.emoji), key=k + "emoji")
        n.hashtags = st.selectbox("Hashtags", ["token", "strip", "keep"],
                                  ["token", "strip", "keep"].index(n.hashtags), key=k + "hash")
        c1, c2 = st.columns(2)
        n.urls = c1.checkbox("URL → <url>", n.urls, key=k + "url")
        n.mentions = c2.checkbox("@x → <user>", n.mentions, key=k + "ment")
        n.emails = c1.checkbox("e-mail", n.emails, key=k + "mail")
        n.phones = c2.checkbox("phone", n.phones, key=k + "phone")
        n.entry_refs = c1.checkbox("#123 → <entry>", n.entry_refs, key=k + "entry")
        n.fix_unicode = c2.checkbox("fix unicode", n.fix_unicode, key=k + "uni")
        st.caption("Classic-model options")
        n.remove_punctuation = c1.checkbox("drop punct.", n.remove_punctuation, key=k + "rp")
        n.numbers = c2.checkbox("123 → <num>", n.numbers, key=k + "num")
        n.stopwords = st.checkbox("remove stopwords", n.stopwords, key=k + "sw")
        ph = st.text_area("Placeholders (YAML)", yaml.safe_dump(n.placeholders, allow_unicode=True),
                          key=k + "ph", height=140,
                          help="Anonymizer placeholders → tokens. [USER]/@username → <user>, "
                               "#username (old scraper bug) → <mask>.")
        try:
            parsed = yaml.safe_load(ph) or {}
            if not isinstance(parsed, dict):
                raise ValueError("must be a mapping")
            n.placeholders = {str(a): str(b) for a, b in parsed.items()}
        except Exception as exc:  # noqa: BLE001 - show any YAML problem to the user
            st.error(f"Placeholders YAML invalid, using base config: {exc}")

    with sb.expander("Filters"):
        f = cfg.filter
        f.enabled = st.toggle("Enable filters", f.enabled, key=k + "fen")
        f.min_words = st.number_input("Min words", 0, 50, f.min_words, key=k + "minw")
        f.max_chars = st.number_input("Max chars", 0, 100_000, f.max_chars, step=100,
                                      key=k + "maxc")
        f.too_long = st.radio("Too long", ["truncate", "drop"],
                              ["truncate", "drop"].index(f.too_long), horizontal=True,
                              key=k + "long")
        f.drop_only_tokens = st.checkbox("Drop rows with only tokens", f.drop_only_tokens,
                                         key=k + "onlytok")
        langs = st.text_input("Keep languages (comma)", ",".join(f.keep_langs), key=k + "langs")
        f.keep_langs = [x.strip() for x in langs.split(",") if x.strip()]

    with sb.expander("Deduplication"):
        d = cfg.dedup
        c1, c2 = st.columns(2)
        d.exact = c1.toggle("Exact", d.exact, key=k + "dex")
        d.near = c2.toggle("Near (MinHash)", d.near, key=k + "dnear")
        d.threshold = st.slider("Similarity threshold", 0.5, 1.0, float(d.threshold), 0.01,
                                key=k + "thr", disabled=not d.near)
        d.conflict_policy = st.radio("Label conflicts", ["keep_positive", "drop"],
                                     ["keep_positive", "drop"].index(d.conflict_policy),
                                     horizontal=True, key=k + "conf")
        d.shingle_size = st.number_input("Shingle size (chars)", 2, 12, d.shingle_size,
                                         key=k + "sh")
        d.num_perm = st.select_slider("num_perm", [64, 128, 256], d.num_perm, key=k + "perm")

    with sb.expander("Labels"):
        lb = cfg.labels
        lb.untargeted_is_offensive = st.toggle(
            "hedefsiz_kufur counts as offensive (label=1)", lb.untargeted_is_offensive,
            key=k + "untg", help="Either way the `targeted` column keeps 1/0 for TCK/untargeted.")
        lb.enabled = st.checkbox("Derive labels", lb.enabled, key=k + "len")

    with sb.expander("Split & output"):
        s = cfg.split
        s.enabled = st.toggle("Train/val/test split", s.enabled, key=k + "sen")
        c1, c2 = st.columns(2)
        s.train = c1.number_input("train", 0.0, 1.0, float(s.train), 0.05, key=k + "tr")
        s.val = c2.number_input("val", 0.0, 1.0, float(s.val), 0.05, key=k + "va")
        s.test = round(1.0 - s.train - s.val, 4)
        st.caption(f"test = {s.test:.2f}")
        if s.enabled and s.test < 0:
            st.error("train + val must be ≤ 1")
        s.seed = st.number_input("seed", 0, 2**31 - 1, s.seed, key=k + "seed")
        cfg.output.formats = st.multiselect("Output formats", ["csv", "parquet", "jsonl"],
                                            cfg.output.formats or ["csv"], key=k + "fmt") or ["csv"]

    with sb.expander("Input"):
        cfg.input.text_column = st.text_input("Text column", cfg.input.text_column,
                                              key=k + "tcol")
    return cfg


# ------------------------------------------------------------------ input picker (shared)
def pick_input() -> Path | None:
    sources = list_sources(DATA_DIR)
    with st.expander("Upload files (saved to data/uploads/, git-ignored)"):
        ups = st.file_uploader("Files", type=[e.lstrip(".") for e in sorted(SUPPORTED_EXTENSIONS)],
                               accept_multiple_files=True, label_visibility="collapsed")
        if ups and st.button("Save uploads"):
            for up in ups:
                save_upload(up.name, up.getvalue(), UPLOAD_DIR)
            st.success(f"Saved {len(ups)} file(s) to {UPLOAD_DIR.relative_to(ROOT)}/")
            st.rerun()
    if not sources:
        st.info(f"No supported files under `{DATA_DIR}`. Upload one above.")
        return None
    labels = [lbl for lbl, _ in sources]
    choice = st.selectbox("Input (file or folder)", labels, key="input_choice",
                          index=min(len(labels) - 1, 1) if len(labels) > 1 else 0)
    return dict(sources)[choice]


# ------------------------------------------------------------------ tabs
def tab_run(cfg: Config) -> None:
    src = pick_input()
    if src is None:
        return
    try:
        df = _read_input(str(src), _mtime(src), cfg.input.text_column)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not read input: {exc}")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Columns", len(df.columns))
    c3.metric("Files", df["source_file"].nunique() if "source_file" in df else 1)
    if cfg.input.text_column not in df.columns:
        st.error(f"Text column `{cfg.input.text_column}` not found. Set it in sidebar → Input.")
    with st.expander("Preview (first 50 rows)"):
        st.dataframe(df.head(50), width="stretch")

    name = st.text_input("Output folder name (under out/)", default_run_name(src))
    target = OUT_DIR / name
    if target.exists():
        st.caption(f"⚠️ `out/{name}/` exists. Files with the same name are overwritten.")
    if cfg.split.enabled and cfg.split.test < 0:
        st.error("Fix the split ratios in the sidebar (train + val must be ≤ 1).")
        return
    if st.button("▶ Run pipeline", type="primary", disabled=not name.strip()):
        with st.status("Running pipeline…", expanded=True) as status:
            def on_step(step: str, info: dict) -> None:
                if step == "write":
                    st.write(f"💾 wrote {len(info['outputs'])} file(s)")
                else:
                    st.write(f"✅ **{step}**: {info['rows_in']:,} → {info['rows_out']:,}")
            try:
                result = run(src, OUT_DIR, cfg, name=name.strip(), show_progress=False,
                             on_step=on_step)
            except Exception as exc:  # noqa: BLE001
                status.update(label="Failed", state="error")
                st.exception(exc)
                return
            status.update(label=f"Done in {result.report['seconds']} s", state="complete")
        st.session_state["last_run"] = str(result.out_dir)
        st.success(f"Outputs in `{result.out_dir.relative_to(ROOT)}/`. See the **Results** tab.")


def tab_playground(cfg: Config) -> None:
    text = st.text_area("Text", EXAMPLE, height=110, key="pg_text")
    clean = normalize_text(text, cfg.normalize)
    st.markdown("**Normalized**")
    st.markdown(f'<div style="padding:.6em;border:1px solid #ddd;border-radius:6px;'
                f'line-height:1.9">{highlight_tokens(clean) or "&nbsp;"}</div>',
                unsafe_allow_html=True)
    st.code(clean or " ", language=None)
    toks = tokenize(clean)
    st.caption(f"{len(toks)} tokens · {sum(t in SPECIAL_TOKENS for t in toks)} special")

    st.divider()
    st.markdown("**Random samples from the input**")
    sources = list_sources(DATA_DIR)
    if not sources:
        return
    c1, c2, c3 = st.columns([4, 1, 1])
    labels = [lbl for lbl, _ in sources]
    choice = c1.selectbox("Input", labels, key="pg_src",
                          index=min(len(labels) - 1, 1) if len(labels) > 1 else 0)
    n = c2.number_input("N", 1, 100, 10, key="pg_n")
    c3.write("")
    if c3.button("🎲 Sample", key="pg_go"):
        st.session_state["pg_seed"] = random.randrange(1 << 30)
    src = dict(sources)[choice]
    df = _read_input(str(src), _mtime(src), cfg.input.text_column)
    col = cfg.input.text_column
    if col not in df.columns:
        st.error(f"Text column `{col}` not found.")
        return
    sample = df.sample(min(int(n), len(df)), random_state=st.session_state.get("pg_seed", 0))
    show = pd.DataFrame({"raw": sample[col].values,
                         "clean": [normalize_text(t, cfg.normalize) for t in sample[col]]})
    for extra in ("source", "weak_tck_label", "sample_group"):
        if extra in sample:
            show[extra] = sample[extra].values
    st.dataframe(show, width="stretch", hide_index=True)


def tab_results() -> None:
    runs = list_runs(OUT_DIR)
    if not runs:
        st.info("No runs yet. Run the pipeline first.")
        return
    labels = [str(r.relative_to(ROOT)) for r in runs]
    last = st.session_state.get("last_run")
    idx = labels.index(str(Path(last).relative_to(ROOT))) if last and Path(last) in runs else 0
    choice = st.selectbox("Run", labels, index=idx)
    out_dir = ROOT / choice
    report, frames = _load_run(str(out_dir), _mtime(out_dir / "report.json"))

    steps = steps_frame(report)
    by_stage = {s["step"]: s for s in report.get("steps", [])}
    c = st.columns(5)
    c[0].metric("Rows read", f"{report.get('rows_read', 0):,}")
    c[1].metric("Final rows", f"{report.get('final', {}).get('rows', 0):,}")
    for i, stage in enumerate(("filter", "dedup"), start=2):
        s = by_stage.get(stage)
        c[i].metric(f"Dropped by {stage}", f"{s['rows_in'] - s['rows_out']:,}" if s else "-")
    c[4].metric("Seconds", report.get("seconds", "-"))

    t_over, t_data, t_drop, t_dup, t_files = st.tabs(
        ["📊 Overview", "🔍 Before / after", "🗑️ Dropped", "👯 Duplicates", "⬇️ Files"])

    with t_over:
        left, right = st.columns(2)
        left.markdown("**Rows per step**")
        left.dataframe(steps, hide_index=True, width="stretch")
        right.markdown("**Dropped per step**")
        right.bar_chart(steps.set_index("step")["dropped"])
        reasons = by_stage.get("filter", {}).get("reasons")
        if reasons:
            left.markdown("**Filter reasons**")
            left.bar_chart(pd.Series(reasons, name="rows"))
        for col, title in (("label", "Binary label"), ("label_tck", "TCK label"),
                           ("targeted", "Targeted"), ("source", "Source"),
                           ("label_source", "Label source")):
            cf = counts_frame(frames, col)
            if not cf.empty:
                st.markdown(f"**{title} per split**")
                a, b = st.columns([2, 1])
                a.bar_chart(cf, stack=False)
                b.dataframe(cf, width="stretch")
        cats = category_frame(frames)
        if not cats.empty:
            st.markdown("**Categories per split**")
            st.bar_chart(cats, stack=False)
        with st.expander("report.json"):
            st.json(report, expanded=False)

    base = frames.get("full_clean")
    if base is None:
        base = pd.concat([frames[p] for p in ("train", "val", "test") if p in frames],
                         ignore_index=True) if any(p in frames for p in ("train", "val", "test")) \
            else pd.DataFrame()

    with t_data:
        if base.empty:
            st.info("No full_clean / split files in this run.")
        else:
            f1, f2, f3, f4 = st.columns(4)
            view = base
            for col, box in (("label", f1), ("source", f2), ("label_source", f3)):
                if col in view:
                    opts = sorted(view[col].astype(str).unique())
                    sel = box.multiselect(col, opts, key=f"flt_{col}")
                    if sel:
                        view = view[view[col].astype(str).isin(sel)]
            q = f4.text_input("Search (raw or clean)", key="flt_q")
            if q:
                m = view["text_clean"].str.contains(q, case=False, regex=False)
                if "text_raw" in view:
                    m |= view["text_raw"].str.contains(q, case=False, regex=False)
                view = view[m]
            st.caption(f"{len(view):,} rows")
            cols = [c for c in ("text_raw", "text_clean", "label", "label_tck", "targeted",
                                "source", "label_source") if c in view]
            st.dataframe(view[cols].head(2000), width="stretch", hide_index=True)

    dropped = frames.get("dropped", pd.DataFrame())
    with t_drop:
        if dropped.empty:
            st.info("No dropped rows (or save_dropped is off).")
        else:
            reasons_all = sorted(dropped["drop_reason"].unique())
            sel = st.multiselect("Reason", reasons_all, default=reasons_all)
            view = dropped[dropped["drop_reason"].isin(sel)]
            st.caption(f"{len(view):,} rows")
            cols = [c for c in ("drop_reason", "drop_stage", "text_raw", "text_clean", "label",
                                "dup_cluster_id") if c in view]
            st.dataframe(view[cols].head(2000), width="stretch", hide_index=True)

    with t_dup:
        if base.empty or "dup_cluster_size" not in base:
            st.info("No dedup information in this run.")
        else:
            sizes = pd.to_numeric(base["dup_cluster_size"], errors="coerce")
            clusters = base[sizes > 1].assign(_size=sizes[sizes > 1]).sort_values(
                "_size", ascending=False)
            st.caption(f"{len(clusters):,} kept rows had duplicates")
            if not clusters.empty:
                opts = clusters["dup_cluster_id"].astype(str).tolist()
                fmt = dict(zip(opts, (f"#{cid} · {int(s)} rows · {t[:70]}" for cid, s, t in zip(
                    opts, clusters["_size"], clusters["text_clean"], strict=True)), strict=True))
                cid = st.selectbox("Cluster", opts, format_func=fmt.get)
                kept = base[base["dup_cluster_id"].astype(str) == cid]
                st.markdown("**Kept**")
                st.dataframe(kept[["text_clean", "label"] if "label" in kept else ["text_clean"]],
                             hide_index=True, width="stretch")
                if not dropped.empty and "dup_cluster_id" in dropped:
                    members = dropped[dropped["dup_cluster_id"].astype(str) == cid]
                    st.markdown(f"**Dropped members ({len(members)})**")
                    cols = [c for c in ("text_clean", "label", "drop_reason") if c in members]
                    st.dataframe(members[cols], hide_index=True, width="stretch")

    with t_files:
        for part, f in output_files(out_dir).items():
            st.download_button(f"⬇️ {f.name}  ({f.stat().st_size / 1024:,.0f} KB)",
                               f.read_bytes(), file_name=f.name, key=f"dl_{part}")
        for extra in ("report.json", "config_used.yaml"):
            f = out_dir / extra
            if f.exists():
                st.download_button(f"⬇️ {extra}", f.read_bytes(), file_name=extra,
                                   key=f"dl_{extra}")


def tab_config(cfg: Config) -> None:
    text = config_to_yaml(cfg)
    st.code(text, language="yaml")
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Download YAML", text, file_name="config.yaml", mime="text/yaml")
    with c2:
        name = st.text_input("Save as config/<name>.yaml", "my_config")
        target = CONFIG_DIR / f"{Path(name).stem}.yaml"
        overwrite = st.checkbox("Overwrite if exists", key="cfg_over")
        if st.button("💾 Save", disabled=not name.strip()):
            if target.exists() and not overwrite:
                st.error(f"`config/{target.name}` exists. Tick overwrite to replace it.")
            else:
                CONFIG_DIR.mkdir(parents=True, exist_ok=True)
                target.write_text(text, encoding="utf-8")
                st.success(f"Saved. CLI: `tr-text-preprocess run -i <input> "
                           f"-c config/{target.name}`")


# ------------------------------------------------------------------ main
cfg = sidebar_config()
t_run, t_pg, t_res, t_cfg = st.tabs(["▶ Run", "🧪 Playground", "📊 Results", "⚙️ Config"])
with t_run:
    tab_run(cfg)
with t_pg:
    tab_playground(cfg)
with t_res:
    tab_results()
with t_cfg:
    tab_config(cfg)
