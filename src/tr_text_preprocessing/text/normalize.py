"""Pure text normalization functions for Turkish social media text.

Every function takes and returns ``str`` so they can be unit tested and composed.
:func:`normalize_text` applies them in a fixed, configurable order.
"""

from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import dataclass, field

import emoji as emoji_lib
import ftfy

from tr_text_preprocessing.text.turkish import slang_map, stopwords, tr_lower

# ---------------------------------------------------------------- tokens
URL_TOKEN = "<url>"
USER_TOKEN = "<user>"
HASHTAG_TOKEN = "<hashtag>"
EMAIL_TOKEN = "<email>"
PHONE_TOKEN = "<phone>"
NUM_TOKEN = "<num>"
MASK_TOKEN = "<mask>"  # word lost to an old scraper bug ("#username" replaced e.g. "naber")
ENTRY_TOKEN = "<entry>"  # Ekşi Sözlük entry reference, e.g. "(bkz: #187537743)"
SPECIAL_TOKENS = frozenset(
    {URL_TOKEN, USER_TOKEN, HASHTAG_TOKEN, EMAIL_TOKEN, PHONE_TOKEN, NUM_TOKEN, MASK_TOKEN,
     ENTRY_TOKEN}
)

# ---------------------------------------------------------------- regexes
_URL_RE = re.compile(
    r"(?:https?://|www\.)\S+|\b[\w-]+(?:\.(?:com|net|org|edu|gov|tr|io|ly|co|me))+\b(?:/\S*)?",
    re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_MENTION_RE = re.compile(r"(?<![\w@])@[\w.]+")
_HASHTAG_RE = re.compile(r"(?<![\w#])#(\w+)")
# Turkish phone formats: +90 5xx xxx xx xx, 05xx..., 5xx xxx xxxx
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?90[\s-]?)?0?5\d{2}[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}(?!\d)")
_NUM_RE = re.compile(r"(?<![<\w])\d+(?:[.,]\d+)*(?![\w>])")
# Invisible / format chars except ZWJ (U+200D, needed inside emoji sequences)
_INVISIBLE_RE = re.compile(r"[​‌‎‏⁠-⁤﻿­]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WS_RE = re.compile(r"\s+")
_ELONG_RE = re.compile(r"([^\W\d_])\1{2,}")  # letters only, 3+ repeats
_PUNCT_REPEAT_RE = re.compile(r"([!?.,;:\-_*~])\1{2,}")
_PUNCT_RE = re.compile(r"[^\w\s<>]")
_SPECIAL_TOKEN_SPLIT_RE = re.compile("(" + "|".join(map(re.escape, sorted(SPECIAL_TOKENS))) + ")")
_ENTRY_REF_RE = re.compile(r"(?<![\w#])#\d+\b")
_WORD_RE = re.compile(r"<\w+>|\w+|[^\w\s]", re.UNICODE)


def fix_unicode(text: str) -> str:
    """Fix mojibake, normalize to NFC, drop invisible/control chars."""
    text = ftfy.fix_text(text)
    text = unicodedata.normalize("NFC", text)
    text = _INVISIBLE_RE.sub("", text)
    return _CONTROL_RE.sub(" ", text)


def unescape_html(text: str) -> str:
    # twice: scraped text is sometimes double-escaped (&amp;gt;)
    return html.unescape(html.unescape(text))


def replace_urls(text: str, token: str = URL_TOKEN) -> str:
    return _URL_RE.sub(f" {token} ", text)


def replace_emails(text: str, token: str = EMAIL_TOKEN) -> str:
    return _EMAIL_RE.sub(f" {token} ", text)


def replace_phones(text: str, token: str = PHONE_TOKEN) -> str:
    return _PHONE_RE.sub(f" {token} ", text)


def replace_mentions(text: str, token: str = USER_TOKEN) -> str:
    return _MENTION_RE.sub(f" {token} ", text)


def replace_placeholders(text: str, mapping: dict[str, str]) -> str:
    """Replace anonymizer placeholders (e.g. ``[USER]`` -> ``<user>``) as whole tokens.

    Case-insensitive. For bracketed placeholders a leading ``@``/``#`` is absorbed
    (``@[USER]`` -> ``<user>``, ``#[HASHTAG]`` -> ``<hashtag>``).
    """
    for src, dst in mapping.items():
        prefix = "[@#]?" if src.startswith("[") else ""
        text = re.sub(rf"(?<![\w#@]){prefix}{re.escape(src)}(?!\w)", f" {dst} ", text,
                      flags=re.IGNORECASE)
    return text


def replace_entry_refs(text: str, token: str = ENTRY_TOKEN) -> str:
    """Ekşi Sözlük entry references (``#187537743``) -> ``<entry>``."""
    return _ENTRY_REF_RE.sub(f" {token} ", text)


def handle_hashtags(text: str, mode: str = "token", token: str = HASHTAG_TOKEN) -> str:
    """mode: ``token`` -> <hashtag>, ``strip`` -> keep word without '#', ``keep`` -> unchanged."""
    if mode == "keep":
        return text
    if mode == "strip":
        return _HASHTAG_RE.sub(r"\1", text)
    if mode == "token":
        return _HASHTAG_RE.sub(f" {token} ", text)
    raise ValueError(f"unknown hashtag mode: {mode!r}")


def handle_emoji(text: str, mode: str = "keep", language: str = "en") -> str:
    """mode: ``keep`` | ``demojize`` (😂 -> :face_with_tears_of_joy:) | ``remove``."""
    if mode == "keep":
        return text
    if mode == "remove":
        return emoji_lib.replace_emoji(text, replace=" ")
    if mode == "demojize":
        return emoji_lib.demojize(text, delimiters=(" :", ": "), language=language)
    raise ValueError(f"unknown emoji mode: {mode!r}")


def reduce_elongation(text: str, max_repeat: int = 2) -> str:
    """``çoooook`` -> ``çook`` (max_repeat=2). Only letters are affected."""
    return _ELONG_RE.sub(lambda m: m.group(1) * max_repeat, text)


def squeeze_punctuation(text: str, max_repeat: int = 2) -> str:
    """``!!!!!`` -> ``!!``."""
    return _PUNCT_REPEAT_RE.sub(lambda m: m.group(1) * max_repeat, text)


def remove_punctuation(text: str) -> str:
    """Remove punctuation but keep special tokens like ``<url>`` intact."""
    parts = _SPECIAL_TOKEN_SPLIT_RE.split(text)
    return "".join(p if p in SPECIAL_TOKENS else _PUNCT_RE.sub(" ", p) for p in parts)


def replace_numbers(text: str, token: str = NUM_TOKEN) -> str:
    return _NUM_RE.sub(f" {token} ", text)


def collapse_whitespace(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def tokenize(text: str) -> list[str]:
    """Simple regex tokenizer: special tokens, words, single punctuation marks."""
    return _WORD_RE.findall(text)


def apply_slang(text: str, mapping: dict[str, str]) -> str:
    """Replace whole-word slang variants (text must already be lowercase)."""
    if not mapping:
        return text
    return re.sub(r"\w+", lambda m: mapping.get(m.group(0), m.group(0)), text)


def remove_stopwords(text: str, words: frozenset[str] | None = None) -> str:
    sw = stopwords() if words is None else words
    return " ".join(t for t in text.split() if t not in sw)


def is_only_tokens(text: str) -> bool:
    """True if text has no real word content (only special tokens / punctuation / emoji)."""
    for tok in tokenize(text):
        if tok in SPECIAL_TOKENS:
            continue
        if any(ch.isalpha() for ch in tok):
            return False
    return True


# ---------------------------------------------------------------- config + driver
@dataclass
class NormalizeConfig:
    fix_unicode: bool = True
    unescape_html: bool = True
    urls: bool = True
    emails: bool = True
    phones: bool = True
    mentions: bool = True
    entry_refs: bool = True          # "#187537743" (eksi entry ref) -> <entry>
    hashtags: str = "token"          # token | strip | keep
    emoji: str = "keep"              # keep | demojize | remove
    emoji_language: str = "en"
    lowercase: bool = True           # Turkish-aware
    elongation_max: int = 2          # 0 disables
    punct_repeat_max: int = 2        # 0 disables
    slang: bool = True
    slang_path: str | None = None    # None = built-in map
    remove_punctuation: bool = False
    numbers: bool = False
    stopwords: bool = False
    # anonymizer placeholders (old + revised scraper formats); applied before url/mention steps
    # [USER]/[URL]/[HASHTAG]: revised scraper. @username/#username: older scraper versions.
    # Real usernames -> <user> (not <mask>) so the model still sees that a person is targeted.
    # "#username" was an old scraper bug that replaced ordinary words (e.g. "naber"), so it is
    # NOT a user: map it to <mask> to avoid a fake "targeted person" signal.
    placeholders: dict[str, str] = field(default_factory=lambda: {
        "[USER]": USER_TOKEN, "[URL]": URL_TOKEN, "[HASHTAG]": HASHTAG_TOKEN,
        "@username": USER_TOKEN, "#username": MASK_TOKEN})
    extra_stopwords: list[str] = field(default_factory=list)


def normalize_text(text: str, cfg: NormalizeConfig | None = None) -> str:
    """Run the full normalization chain on one string."""
    cfg = cfg or NormalizeConfig()
    if not isinstance(text, str):
        return ""
    if cfg.fix_unicode:
        text = fix_unicode(text)
    if cfg.unescape_html:
        text = unescape_html(text)
    if cfg.placeholders:
        text = replace_placeholders(text, cfg.placeholders)
    # order matters: emails before urls/mentions, urls before hashtags, phones before numbers
    if cfg.emails:
        text = replace_emails(text)
    if cfg.urls:
        text = replace_urls(text)
    if cfg.phones:
        text = replace_phones(text)
    if cfg.mentions:
        text = replace_mentions(text)
    if cfg.entry_refs:
        text = replace_entry_refs(text)
    text = handle_hashtags(text, cfg.hashtags)
    text = handle_emoji(text, cfg.emoji, cfg.emoji_language)
    if cfg.lowercase:
        text = tr_lower(text)
    if cfg.elongation_max:
        text = reduce_elongation(text, cfg.elongation_max)
    if cfg.punct_repeat_max:
        text = squeeze_punctuation(text, cfg.punct_repeat_max)
    if cfg.slang:
        text = apply_slang(text, slang_map(cfg.slang_path))
    if cfg.remove_punctuation:
        text = remove_punctuation(text)
    if cfg.numbers:
        text = replace_numbers(text)
    text = collapse_whitespace(text)
    if cfg.stopwords:
        words = stopwords() | {tr_lower(w) for w in cfg.extra_stopwords}
        text = remove_stopwords(text, words)
    return text
