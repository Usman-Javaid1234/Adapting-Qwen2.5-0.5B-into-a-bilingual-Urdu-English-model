"""
Urdu text normalisation for the CS 417 Assignment 1 corpus.

normalize(text) is applied to the corpus BEFORE tokenizer training. The tokenizer itself
stays lossless and never calls this; normalisation is a separate, earlier step.

Order of operations (the order matters, and it makes normalize() idempotent):
  1. unify line breaks, decode the five basic HTML entities left over from scraping
  2. NFC (composes e.g. alef + madda-above into U+0622, yeh + hamza-above into U+0626)
  3. delete invisible/format characters; ZWNJ handled per ZWNJ_POLICY
  4. NFKC for characters in the Arabic Presentation Forms blocks only (isolated/initial/
     medial/final glyph codes pasted from PDFs and old fonts -> ordinary letters)
  5. one-to-one character map: Arabic yeh/alef-maksura -> Urdu yeh, Arabic kaf -> Urdu kaf,
     Arabic heh -> heh goal, Arabic-Indic and Extended Arabic-Indic digits -> DIGIT_POLICY,
     exotic spaces -> space
  6. NFC again (a mapped letter can compose with a following combining mark)
  7. whitespace: runs of spaces -> one space; any run of whitespace holding a line break
     -> one "\\n"; strip the ends

Deliberately NOT done: diacritics (zer/zabar/pesh/shadda/...) are kept, because they are
part of the text and Part C studies how the tokenizer copes with them. U+06C1 (heh goal)
and U+06BE (heh doachashmi) stay distinct, as they are different Urdu letters.
"""
import re
import unicodedata

# --- decisions (justified in the report with counts from char_stats.py) -------------
ZWNJ_POLICY = "space"    # "remove" | "space" | "keep"
# Evidence (char_stats.py, first 30,000 docs of each source): ZWNJ is rare (19 per million chars
# in Wikipedia, 28 in CC-100, <1 in Express). In CC-100 it is mostly trailing noise ("میں<ZWNJ>")
# or a stand-in for a space ("کوششوں<ZWNJ>کے"); in Wikipedia it marks Persian-style/compound
# boundaries ("می<ZWNJ>شود"). "remove" would glue words into junk strings, so we replace it
# with a space (extra spaces are collapsed later).
DIGIT_POLICY = "ascii"   # "ascii" | "urdu"  (target for ALL digit forms)

ZWNJ = "‌"

# characters deleted outright (ZWNJ is decided separately below)
_DELETE = {
    0x0640,                         # tatweel / kashida
    0x200B, 0x200D,                 # zero-width space, zero-width joiner
    0x200E, 0x200F, 0x061C,         # LRM, RLM, Arabic letter mark
    0x202A, 0x202B, 0x202C, 0x202D, 0x202E,   # bidi embeddings/overrides
    0x2066, 0x2067, 0x2068, 0x2069,           # bidi isolates
    0x2060, 0xFEFF, 0x00AD, 0x180E,           # word joiner, BOM/ZWNBSP, soft hyphen, mongolian vs
}

_SPACES = [0x00A0, 0x1680, *range(0x2000, 0x200B), 0x202F, 0x205F, 0x3000, 0x0009]

_MAP = {
    0x064A: 0x06CC,   # Arabic yeh        -> Urdu yeh
    0x0649: 0x06CC,   # alef maksura      -> Urdu yeh
    0x0643: 0x06A9,   # Arabic kaf        -> Urdu kaf
    0x0647: 0x06C1,   # Arabic heh        -> heh goal
}
for _cp in _SPACES:
    _MAP[_cp] = 0x20
_MAP[0x2028] = 0x0A
_MAP[0x2029] = 0x0A
_MAP[0x000B] = 0x0A
_MAP[0x000C] = 0x0A


def _digit_map(target_ascii):
    m = {}
    for i in range(10):
        ascii_d, arabic_indic, ext = 0x30 + i, 0x0660 + i, 0x06F0 + i
        if target_ascii:
            m[arabic_indic] = ascii_d
            m[ext] = ascii_d
        else:
            m[arabic_indic] = ext
            m[ascii_d] = ext
    return m


_MAP.update(_digit_map(DIGIT_POLICY == "ascii"))
_TRANSLATE = {k: v for k, v in _MAP.items()}
_DELETE_TABLE = {cp: None for cp in _DELETE}
if ZWNJ_POLICY == "remove":
    _DELETE_TABLE[0x200C] = None
elif ZWNJ_POLICY == "space":
    _TRANSLATE[0x200C] = 0x20

_PRESENTATION = re.compile("[ﭐ-﷿ﹰ-﻾]")
_ENTITY = re.compile(r"&(nbsp|amp|lt|gt|quot);")
_ENTITY_VAL = {"nbsp": " ", "amp": "&", "lt": "<", "gt": ">", "quot": '"'}
_CONTROL = re.compile(r"[\x00-\x08\x0e-\x1f\x7f-\x9f]")   # C0/C1 controls except \t \n \v \f \r
_H_SPACE = re.compile(r"[ ]{2,}")
_AROUND_NL = re.compile(r" ?\n[ \n]*")


def normalize(text):
    if not text:
        return ""
    t = text.replace("\r\n", "\n").replace("\r", "\n")
    t = _ENTITY.sub(lambda m: _ENTITY_VAL[m.group(1)], t)
    t = unicodedata.normalize("NFC", t)
    t = t.translate(_DELETE_TABLE)
    t = _PRESENTATION.sub(lambda m: unicodedata.normalize("NFKC", m.group()), t)
    t = t.translate(_TRANSLATE)
    t = _CONTROL.sub("", t)
    t = unicodedata.normalize("NFC", t)
    t = _H_SPACE.sub(" ", t)
    t = _AROUND_NL.sub("\n", t)
    return t.strip(" \n")


if __name__ == "__main__":
    import sys
    sys.stdout.write(normalize(sys.stdin.read()))
