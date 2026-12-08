import pytest

from tr_text_preprocessing.text.normalize import (
    NormalizeConfig,
    handle_emoji,
    is_only_tokens,
    normalize_text,
    reduce_elongation,
    remove_punctuation,
    squeeze_punctuation,
)
from tr_text_preprocessing.text.turkish import tr_lower, tr_upper


@pytest.mark.parametrize("src,expected", [
    ("İSTANBUL", "istanbul"),
    ("ISPARTA", "ısparta"),
    ("IĞDIR ŞÜKRÜ ÇAĞ", "ığdır şükrü çağ"),
])
def test_tr_lower(src, expected):
    assert tr_lower(src) == expected
    assert "̇" not in tr_lower(src)  # no combining dot


def test_tr_upper():
    assert tr_upper("istanbul ısparta") == "İSTANBUL ISPARTA"


def test_elongation_and_punct():
    assert reduce_elongation("çoooook güzeeel saat") == "çook güzeel saat"
    assert squeeze_punctuation("ne!!!!! ??? ...") == "ne!! ?? .."


def test_tokens_and_placeholders():
    out = normalize_text("@username kafa #username yaptı #UzakŞehir https://t.co/x a@b.com")
    assert out == "<user> kafa <mask> yaptı <hashtag> <url> <email>"


def test_old_bug_placeholder_is_mask_not_user():
    # old scraper bug: ordinary words like "naber" became "#username"
    assert normalize_text("#username kanka") == "<mask> kanka"
    assert "<user>" not in normalize_text("selam #username")


@pytest.mark.parametrize("src", ["[USER] selam", "@[USER] selam", "[user] selam"])
def test_revised_user_placeholder(src):
    assert normalize_text(src) == "<user> selam"


@pytest.mark.parametrize("src,expected", [
    ("[URL] bak", "<url> bak"),
    ("#[HASHTAG] [hashtag] güzel", "<hashtag> <hashtag> güzel"),
    ("[USER] sen salaksın [URL] [HASHTAG]", "<user> sen salaksın <url> <hashtag>"),
])
def test_revised_url_hashtag_placeholders(src, expected):
    assert normalize_text(src) == expected


def test_old_and_new_formats_match():
    old = normalize_text("@username salak https://t.co/x #Gündem")
    new = normalize_text("[USER] salak [URL] [HASHTAG]")
    assert old == new == "<user> salak <url> <hashtag>"


def test_user_placeholder_adjacent_punct():
    assert normalize_text("[USER], [USER]: naber") == "<user> , <user> : ne haber"


def test_eksi_entry_refs():
    assert normalize_text("(bkz: #187537743) bu maç") == "(bkz: <entry> ) bu maç"
    assert normalize_text("#Gündem #187537743") == "<hashtag> <entry>"


def test_phone():
    assert "<phone>" in normalize_text("ara 0532 123 45 67")


def test_slang_whole_word_only():
    assert normalize_text("slm knk aqqq") == "selam kanka amk"
    assert normalize_text("slmlar") == "slmlar"


def test_slang_can_be_disabled():
    assert normalize_text("slm", NormalizeConfig(slang=False)) == "slm"


def test_unicode_and_html():
    assert normalize_text("a​b &amp;gt; c") == "ab > c"


def test_emoji_modes():
    assert handle_emoji("ok 😂", "remove").strip() == "ok"
    assert ":face_with_tears_of_joy:" in handle_emoji("😂", "demojize")
    assert handle_emoji("😂", "keep") == "😂"


def test_remove_punctuation_keeps_tokens():
    assert remove_punctuation("<user> selam, nasılsın?").split() == ["<user>", "selam", "nasılsın"]


def test_only_tokens():
    assert is_only_tokens("<user> <url> 😂 !!")
    assert not is_only_tokens("<user> salak")


def test_stopwords():
    cfg = NormalizeConfig(stopwords=True)
    assert normalize_text("bu çok güzel ve hoş", cfg) == "güzel hoş"


def test_non_string():
    assert normalize_text(None) == ""
