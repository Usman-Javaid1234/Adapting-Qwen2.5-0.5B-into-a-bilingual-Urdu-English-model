"""
Text cleaning for the semester project (CPT corpus, SFT data, evaluation prompts).

clean_urdu(text)   = the two fixes noted in DATA_CARD.md, then Assignment 1's normalize():
                     1. decode ALL HTML entities (normalize() only handled five, so &#x5D;
                        and &#x5B; survived in the corpus)
                     2. delete leftover HTML tags (a known tag-name list, so that text such
                        as "a < b" is never touched)
                     3. normalize() from normalize.py (unchanged Assignment 1 code)
clean_english(text) = light cleaning only (FineWeb-Edu is already clean text).

Both also delete Qwen special-token strings such as "<|endoftext|>" or "<|im_start|>" that
may appear inside raw text, so that a document can never inject a control token.
"""
import html
import re
import unicodedata

from normalize import normalize

_TAG_NAMES = (
    "a|abbr|b|big|blockquote|br|center|code|div|em|font|gallery|h[1-6]|hr|i|img|li|nowiki|ol|"
    "p|pre|ref|references|s|small|span|strong|sub|sup|table|tbody|td|th|tr|tt|u|ul"
)
_TAG = re.compile(r"</?(?:" + _TAG_NAMES + r")\b[^<>]{0,300}/?>", re.IGNORECASE)
_QWEN_SPECIAL = re.compile(r"<\|[A-Za-z_]+\|>")
_H_SPACE = re.compile(r"[ \t]+")
_MANY_NL = re.compile(r"\n{3,}")


def strip_special_tokens(text):
    return _QWEN_SPECIAL.sub("", text)


def decode_entities(text):
    """html.unescape until nothing changes (handles double-encoded &amp;#x5D; too)."""
    for _ in range(3):
        new = html.unescape(text)
        if new == text:
            break
        text = new
    return text


def clean_urdu(text):
    t = strip_special_tokens(text)
    t = decode_entities(t)
    t = _TAG.sub(" ", t)
    return normalize(t)


def clean_english(text, keep_spaces=False):
    """keep_spaces=True leaves runs of spaces alone (code indentation in SFT answers)."""
    t = strip_special_tokens(text)
    t = unicodedata.normalize("NFC", t).replace("\r\n", "\n").replace("\r", "\n")
    if not keep_spaces:
        t = _H_SPACE.sub(" ", t)
    t = _MANY_NL.sub("\n\n", t)
    return t.strip()


if __name__ == "__main__":
    samples = [
        "قوسین &#x5B;1&#x5D; اور &amp;#x5D;",
        "رحمت ہر دل کے لیے ایک جیسی ہے)<p>سمندر سب کا ہے",
        "اگر a < b اور c > d ہو",
        "متن<|endoftext|>مزید<|im_start|>",
    ]
    for s in samples:
        print(repr(s), "->", repr(clean_urdu(s)))
    assert clean_urdu(clean_urdu(samples[0])) == clean_urdu(samples[0])
    print(repr(clean_english("Hello   world\r\n\r\n\r\n\r\nNext <|im_end|>para")))
