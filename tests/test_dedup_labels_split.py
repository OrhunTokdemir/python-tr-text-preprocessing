import pandas as pd

from tr_text_preprocessing.config import DedupConfig, LabelConfig, SplitConfig
from tr_text_preprocessing.dedup import deduplicate
from tr_text_preprocessing.labels import add_labels
from tr_text_preprocessing.split import split_frame

BASE = "bugün hava çok güzel dışarı çıkıp yürüyüş yapmak lazım bence herkes çıksın"


def _frame():
    return pd.DataFrame({
        "text_clean": [BASE, BASE + "!", BASE, "bambaşka bir cümle burada duruyor", "x y z"],
        "label": [0, 1, 0, 0, 1],
    })


def test_exact_and_near_cluster():
    kept, dropped, stats = deduplicate(_frame(), DedupConfig(), show_progress=False)
    assert len(kept) == 3
    assert stats["clusters_with_duplicates"] == 1
    assert stats["label_conflict_clusters"] == 1
    # keep_positive keeps the label-1 member of the conflicted cluster
    assert kept.loc[kept["dup_cluster_size"] == 3, "label"].item() == 1


def test_conflict_drop_policy():
    kept, dropped, _ = deduplicate(_frame(), DedupConfig(conflict_policy="drop"),
                                   show_progress=False)
    assert len(kept) == 2
    assert (dropped["drop_reason"] == "label_conflict").sum() == 3


def test_near_disabled():
    kept, _, _ = deduplicate(_frame(), DedupConfig(near=False), show_progress=False)
    assert len(kept) == 4  # only the exact duplicate removed


def test_labels():
    df = pd.DataFrame({"sample_group": ["offensive_candidate", "control"],
                       "matched_categories": ["profanity|identity-based", ""]})
    out, info = add_labels(df, LabelConfig())
    assert out["label"].tolist() == [1, 0]
    assert out["cat_identity_based"].tolist() == [1, 0]
    assert out["cat_profanity"].tolist() == [1, 0]
    assert info["categories"] == ["identity-based", "profanity"]


TCK = ["yok", "hedefsiz_kufur", "tck125_sovme", "tck125_isnat", "tck216_asagilama"]


def test_tck_labels_override_sample_group():
    df = pd.DataFrame({"sample_group": ["offensive_candidate"] * 5, "weak_tck_label": TCK})
    out, info = add_labels(df, LabelConfig())
    assert out["label"].tolist() == [0, 1, 1, 1, 1]
    assert out["targeted"].tolist() == [pd.NA, 0, 1, 1, 1]
    assert out["label_tck"].tolist() == TCK
    assert set(out["label_source"]) == {"weak_tck"}
    assert info["tck_overrides_sample_group"] == 1


def test_tck_untargeted_not_offensive():
    df = pd.DataFrame({"weak_tck_label": TCK})
    out, _ = add_labels(df, LabelConfig(untargeted_is_offensive=False))
    assert out["label"].tolist() == [0, 0, 1, 1, 1]
    assert out["targeted"].tolist() == [pd.NA, 0, 1, 1, 1]


def test_mixed_old_and_new_rows():
    df = pd.DataFrame({"sample_group": ["offensive_candidate", "control", "offensive_candidate"],
                       "weak_tck_label": ["", "", "yok"]})
    out, info = add_labels(df, LabelConfig())
    assert out["label"].tolist() == [1, 0, 0]
    assert out["label_source"].tolist() == ["weak_lexicon", "weak_lexicon", "weak_tck"]
    assert info["binary_from"] == {"weak_tck": 1, "weak_lexicon": 2}


def test_old_format_unchanged():
    df = pd.DataFrame({"sample_group": ["offensive_candidate", "control"]})
    out, _ = add_labels(df, LabelConfig())
    assert out["label"].tolist() == [1, 0]
    assert "targeted" not in out.columns and "label_tck" not in out.columns


def test_split_ratios_stratified_and_groups():
    n = 1000
    df = pd.DataFrame({"label": [i % 2 for i in range(n)], "source": "tw",
                       "dup_cluster_id": [i // 2 * 2 if i < 20 else i for i in range(n)]})
    parts = split_frame(df, SplitConfig())
    sizes = {k: len(v) for k, v in parts.items()}
    assert sum(sizes.values()) == n
    assert abs(sizes["train"] - 800) <= 10 and abs(sizes["val"] - 100) <= 10
    for v in parts.values():
        assert abs(v["label"].mean() - 0.5) < 0.05
    seen = [set(v["dup_cluster_id"]) for v in parts.values()]
    assert not (seen[0] & seen[1] or seen[0] & seen[2] or seen[1] & seen[2])
    again = split_frame(df, SplitConfig())
    assert again["test"].equals(parts["test"])  # deterministic with seed


def test_category_slug_is_turkish_aware():
    from tr_text_preprocessing.labels import _slug

    assert _slug("İftira") == "iftira"
    assert _slug("IRKÇILIK") == "ırkçılık"
    assert _slug(" Nefret Söylemi ") == "nefret_söylemi"
