import json

import pandas as pd
import pytest

from tr_text_preprocessing.io.readers import read_any, read_path


def test_csv_bom_and_blank_lines(tmp_path):
    p = tmp_path / "x.csv"
    p.write_bytes('﻿id,text\r\n1,"çok\nsatırlı"\r\n\r\n2,ikinci\r\n\r\n'.encode())
    df = read_any(p)
    assert list(df.columns) == ["id", "text"]
    assert len(df) == 2
    assert df.loc[0, "text"] == "çok\nsatırlı"


def test_semicolon_cp1254(tmp_path):
    p = tmp_path / "x.csv"
    p.write_bytes("id;text\n1;ığüşöç\n".encode("cp1254"))
    df = read_any(p)
    assert df.loc[0, "text"] == "ığüşöç"


def test_tsv_txt_json_jsonl(tmp_path):
    (tmp_path / "a.tsv").write_text("text\tx\nmerhaba\t1\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("bir\n\niki\n", encoding="utf-8")
    (tmp_path / "c.jsonl").write_text('{"text": "a"}\n{"text": "b"}\n', encoding="utf-8")
    (tmp_path / "d.json").write_text(json.dumps({"data": [{"text": "x", "m": {"k": 1}}]}),
                                     encoding="utf-8")
    assert read_any(tmp_path / "a.tsv")["text"].tolist() == ["merhaba"]
    assert read_any(tmp_path / "b.txt")["text"].tolist() == ["bir", "iki"]
    assert read_any(tmp_path / "c.jsonl")["text"].tolist() == ["a", "b"]
    d = read_any(tmp_path / "d.json")
    assert d["text"].tolist() == ["x"] and "m.k" in d.columns
    both = read_path(tmp_path)
    assert set(both["source_file"]) == {"a.tsv", "b.txt", "c.jsonl", "d.json"}


def test_parquet_xlsx(tmp_path):
    df = pd.DataFrame({"text": ["a", "b"], "n": [1, 2]})
    df.to_parquet(tmp_path / "x.parquet")
    df.to_excel(tmp_path / "x.xlsx", index=False)
    assert read_any(tmp_path / "x.parquet")["text"].tolist() == ["a", "b"]
    assert read_any(tmp_path / "x.xlsx")["n"].tolist() == ["1", "2"]


def test_unsupported(tmp_path):
    p = tmp_path / "x.pdf"
    p.write_text("x")
    with pytest.raises(ValueError):
        read_any(p)


def test_utf8_multibyte_char_split_at_sample_boundary(tmp_path):
    from tr_text_preprocessing.io.readers import _detect_encoding

    head = "text\n"
    pad = "a" * ((1 << 20) - 1 - len(head))  # 'ş' starts at byte (1<<20)-1 -> split by sample cut
    p = tmp_path / "big.csv"
    p.write_bytes(f"{head}{pad}ş\nçok güzel ığüşöç\n".encode())
    assert _detect_encoding(p) in ("utf-8-sig", "utf-8")
    df = read_any(p)
    assert df["text"].iloc[-1] == "çok güzel ığüşöç"
    assert df["text"].iloc[0].endswith("ş")


def test_cp1254_still_detected(tmp_path):
    from tr_text_preprocessing.io.readers import _detect_encoding

    p = tmp_path / "x.csv"
    p.write_bytes("text\nığüşöç İstanbul\n".encode("cp1254"))
    assert _detect_encoding(p) == "cp1254"
