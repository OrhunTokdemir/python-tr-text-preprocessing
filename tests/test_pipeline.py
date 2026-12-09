import json

from tr_text_preprocessing.config import Config
from tr_text_preprocessing.io.readers import read_any
from tr_text_preprocessing.pipeline import run

CSV = (
    "﻿row,source,text,created_at,lang,like_count,sample_group,matched_categories\r\n"
    '1,twitter,"@username Beni sevme yen gebersin",2026-11-16T21:32:26+00:00,tr,1,'
    "offensive_candidate,curse\r\n\r\n"
    '2,twitter,"@username Beni sevme yen gebersin!!!",2026-11-16T21:32:27+00:00,tr,0,'
    "offensive_candidate,curse\r\n\r\n"
    '3,twitter,"@username @username",2026-11-16T21:32:28+00:00,tr,0,control,\r\n\r\n'
    '4,twitter,"Hello world this is english",2026-11-16T21:32:29+00:00,en,0,control,\r\n\r\n'
    '5,eksisozluk,"kendisi çocukluk arkadaşımdır https://t.co/x",2018-11-05T14:42:46.257,,,'
    "control,\r\n\r\n"
)


def test_end_to_end(tmp_path):
    src = tmp_path / "raw.csv"
    src.write_text(CSV, encoding="utf-8")
    cfg = Config()
    cfg.split.enabled = False
    res = run(src, tmp_path / "out", cfg, show_progress=False)
    assert res.report["rows_read"] == 5
    assert len(res.data) == 2  # 1 near-dup, 1 only-token, 1 non-tr dropped
    assert set(res.data["label"]) == {0, 1}
    eksi = res.data[res.data["source"] == "eksisozluk"].iloc[0]
    assert eksi["text_clean"] == "kendisi çocukluk arkadaşımdır <url>"
    assert str(eksi["created_at"]) == "2018-11-05 11:42:46.257000+00:00"  # Istanbul -> UTC
    report = json.loads((res.out_dir / "report.json").read_text(encoding="utf-8"))
    assert report["steps"][1]["reasons"] == {"only_special_tokens": 1, "lang_not_allowed": 1}
    # default output format is CSV and it round-trips through our reader
    assert not list(res.out_dir.glob("*.parquet"))
    back = read_any(res.out_dir / "full_clean.csv")
    assert len(back) == len(res.data)
    assert back["text_clean"].tolist() == res.data["text_clean"].tolist()
    assert (res.out_dir / "dropped.csv").exists()


def test_csv_multiline_roundtrip_and_parquet_option(tmp_path):
    src = tmp_path / "raw.csv"
    src.write_text('text,weak_tck_label\n"satır bir\nsatır iki uzun metin",yok\n'
                   '"[USER] sen salaksın",tck125_sovme\n', encoding="utf-8")
    cfg = Config()
    cfg.split.enabled = False
    cfg.output.formats = ["csv", "parquet"]
    res = run(src, tmp_path / "out", cfg, show_progress=False)
    back = read_any(res.out_dir / "full_clean.csv")
    assert "satır bir\nsatır iki" in back.loc[0, "text_raw"]
    assert back["label"].tolist() == ["0", "1"]
    assert (res.out_dir / "full_clean.parquet").exists()


def test_on_step_callback(tmp_path):
    src = tmp_path / "raw.csv"
    src.write_text(CSV, encoding="utf-8")
    seen = []
    cfg = Config()
    cfg.split.enabled = False
    run(src, tmp_path / "out", cfg, show_progress=False,
        on_step=lambda name, info: seen.append(name))
    assert seen == ["read", "normalize", "filter", "labels", "dedup", "metadata", "write"]
