import pytest

from tr_text_preprocessing.config import Config, config_from_yaml, config_to_yaml
from tr_text_preprocessing.pipeline import run
from tr_text_preprocessing.ui.helpers import (
    category_frame,
    counts_frame,
    default_run_name,
    highlight_tokens,
    list_runs,
    list_sources,
    load_run,
    safe_filename,
    save_upload,
    steps_frame,
)

CSV = ("text,weak_tck_label,source,matched_categories\n"
       + "".join(f'"[USER] örnek metin numara {i} burada",{"yok" if i % 2 else "tck125_sovme"},'
                 f'twitter,{"" if i % 2 else "sovme_isim"}\n' for i in range(30)))


@pytest.fixture
def project(tmp_path):
    d = tmp_path / "data" / "sub"
    d.mkdir(parents=True)
    (d / "a.csv").write_text(CSV, encoding="utf-8")
    (d / "notes.md").write_text("ignored")
    (tmp_path / "data" / ".gitkeep").write_text("")
    return tmp_path


def test_list_sources(project):
    src = list_sources(project / "data")
    paths = [p for _, p in src]
    assert project / "data" in paths and project / "data" / "sub" in paths
    assert project / "data" / "sub" / "a.csv" in paths
    assert all(p.suffix != ".md" and p.name != ".gitkeep" for p in paths)
    assert list_sources(project / "missing") == []


def test_runs_roundtrip(project):
    cfg = Config()
    res = run(project / "data" / "sub" / "a.csv", project / "out", cfg, show_progress=False)
    assert list_runs(project / "out") == [res.out_dir]
    report, frames = load_run(res.out_dir)
    assert {"full_clean", "train", "val", "test"} <= set(frames)
    steps = steps_frame(report)
    assert list(steps["step"])[:2] == ["normalize", "filter"]
    assert (steps["rows_in"] >= steps["rows_out"]).all()
    labels = counts_frame(frames, "label")
    assert labels.values.sum() == len(frames["full_clean"])
    cats = category_frame(frames)
    assert "sovme_isim" in cats.index


def test_highlight_escapes_html():
    out = highlight_tokens("<user> <b>kalın</b> <url>")
    assert "<b>" not in out and "&lt;b&gt;" in out
    assert out.count("<span") == 2


def test_safe_upload(tmp_path):
    assert safe_filename("../../etc/passwd.csv") == "passwd.csv"
    assert safe_filename("..\\x\\y.csv") == "y.csv"
    p = save_upload("../evil name?.csv", b"text\nselam\n", tmp_path / "up")
    assert p.parent == tmp_path / "up" and p.read_bytes() == b"text\nselam\n"
    with pytest.raises(ValueError):
        save_upload("x.exe", b"", tmp_path / "up")


def test_default_run_name(tmp_path):
    f = tmp_path / "my file.csv"
    f.write_text("x")
    assert default_run_name(f) == "my_file"


def test_config_yaml_roundtrip():
    cfg = Config()
    cfg.dedup.threshold = 0.9
    cfg.output.formats = ["parquet"]
    back = config_from_yaml(config_to_yaml(cfg))
    assert back == cfg
