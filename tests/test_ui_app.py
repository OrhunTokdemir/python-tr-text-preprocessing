from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).parents[1] / "src" / "tr_text_preprocessing" / "ui" / "app.py"
CSV = ("text,weak_tck_label,source\n"
       + "".join(f'"[USER] örnek cümle numara {i} burada",{"yok" if i % 3 else "hedefsiz_kufur"},'
                 f"twitter\n" for i in range(40)))


@pytest.fixture
def app(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "tiny.csv").write_text(CSV, encoding="utf-8")
    monkeypatch.setenv("TR_TEXT_PREPROCESSING_ROOT", str(tmp_path))
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at, tmp_path


def test_renders(app):
    at, _ = app
    assert len(at.tabs) >= 4
    assert any("Run pipeline" in b.label for b in at.button)


def test_playground_normalizes(app):
    at, _ = app
    at.text_area(key="pg_text").set_value("[USER] ÇOOOOK SALAK #username").run()
    assert not at.exception
    assert any(c.value == "<user> çook salak <mask>" for c in at.code)


def test_run_pipeline_from_ui(app):
    at, root = app
    run_btn = next(b for b in at.button if "Run pipeline" in b.label)
    run_btn.click().run()
    assert not at.exception, at.exception
    out = root / "out"
    runs = list(out.glob("*/report.json"))
    assert len(runs) == 1
    assert (runs[0].parent / "train.csv").exists()
    # results tab now lists the run and renders without errors
    assert any("Rows read" in m.label for m in at.metric)
