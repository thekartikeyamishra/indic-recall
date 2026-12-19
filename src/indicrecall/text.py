"""Script-aware text processing for the lexical half of the search.

Two views are produced for every word:

* ``terms``    - the normalised word, plus character n-grams so that inflected forms
                 ("किसान" / "किसानों", agglutinated Tamil or Malayalam) still overlap.
* ``phonetic`` - a rough sound key shared by all Brahmi-derived scripts and Latin, so
                 that "doodh" and "दूध" meet. It is deliberately lossy; the index only
                 uses it when a query word is not found as written.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

# Indic blocks follow the same ISCII-derived layout, so (codepoint - base) identifies the
# letter regardless of script.
_BLOCKS = {
    "deva": 0x0900,
    "beng": 0x0980,
    "guru": 0x0A00,
    "gujr": 0x0A80,
    "orya": 0x0B00,
    "taml": 0x0B80,
    "telu": 0x0C00,
    "knda": 0x0C80,
    "mlym": 0x0D00,
}

_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"))
# Arabic-script letters that look identical but are encoded differently by different keyboards.
_ARABIC = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ه": "ہ", "ة": "ہ", "ـ": None})

# Malayalam chillu letters have an older spelling: consonant + virama (+ a zero-width joiner).
_CHILLU = {"ൺ": "ണ്", "ൻ": "ന്", "ർ": "ര്", "ൽ": "ല്", "ൾ": "ള്", "ൿ": "ക്"}

_IDENT = re.compile(r"[0-9A-Za-z]+(?:[/\-_.][0-9A-Za-z]+)+")
_GROUPED_NUMBER = re.compile(r"(?<![\d,])\d{1,3}(?:,\d{2,3})+(?![\d,])")


def normalize(text: str) -> str:
    """Fold differences that a reader would not consider a different word."""
    # NFD then dropping nukta makes "ज़" (1 codepoint), "ज़" (2 codepoints) and "ज" equal.
    text = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH).translate(_ARABIC)
    out = []
    for ch in unicodedata.normalize("NFD", text):
        cp = ord(ch)
        if 0x0900 <= cp < 0x0D80:
            offset = cp & 0x7F
            # Nukta is optional in practice in Hindi, but makes separate letters in Bengali and Odia.
            if offset == 0x3C and cp & ~0x7F not in (_BLOCKS["beng"], _BLOCKS["orya"]):
                continue
            if ch in _CHILLU:
                ch = _CHILLU[ch]
            if offset == 0x01 and cp < 0x0D00:  # candrabindu -> anusvara
                ch = chr(cp + 1)
        elif 0x0300 <= cp <= 0x036F or 0x064B <= cp <= 0x0652 or cp == 0x0670:
            continue  # Latin accents and optional Arabic vowel marks
        out.append(ch)
    text = unicodedata.normalize("NFC", "".join(out)).casefold()
    if not text.isascii():
        text = "".join(
            str(unicodedata.digit(c))
            if c.isdigit() and not c.isascii() and unicodedata.digit(c, None) is not None
            else c
            for c in text
        )
    return _GROUPED_NUMBER.sub(lambda m: m.group().replace(",", ""), text)


def _is_word_char(ch: str) -> bool:
    return unicodedata.category(ch)[0] in "LMN"


def words(text: str, *, normalized: bool = False) -> list[str]:
    """Split into words. Python's ``\\w`` drops Indic vowel signs, so it cannot be used here."""
    if not normalized:
        text = normalize(text)
    found: list[str] = []
    start = None
    for i, ch in enumerate(text):
        if _is_word_char(ch):
            if start is None:
                start = i
        elif start is not None:
            found.append(text[start:i])
            start = None
    if start is not None:
        found.append(text[start:])
    return found


def identifiers(text: str) -> list[str]:
    """Circular numbers, section references, versions: "SEBI/HO/2024/17" -> one exact term."""
    return [m.group() for m in _IDENT.finditer(text) if any(c.isdigit() for c in m.group())]


def references(text: str) -> list[str]:
    """Terms that name one specific thing: identifiers, and long numbers such as a PIN code."""
    return identifiers(text) + [w for w in words(text, normalized=True) if w.isdigit() and len(w) >= 5]


_NGRAM = 4


@lru_cache(maxsize=200_000)
def subwords(word: str) -> tuple[str, ...]:
    """Character n-grams, with a word-start marker. Numbers are never split."""
    if any(c.isdigit() for c in word) or len(word) < _NGRAM:
        return ()
    padded = "^" + word
    return tuple("#" + padded[i : i + _NGRAM] for i in range(len(padded) - _NGRAM + 1))


# --- phonetic key -----------------------------------------------------------------------

# offset inside an Indic block -> coarse sound. Aspiration, vowel length and the
# retroflex/dental contrast are dropped because romanised spelling does not mark them reliably.
_SOUND: dict[int, str] = {
    0x02: "n",
    **dict.fromkeys((0x15, 0x16), "k"),
    **dict.fromkeys((0x17, 0x18), "g"),
    0x19: "n",
    **dict.fromkeys((0x1A, 0x1B), "c"),
    **dict.fromkeys((0x1C, 0x1D), "j"),
    0x1E: "n",
    **dict.fromkeys((0x1F, 0x20, 0x24, 0x25), "t"),
    **dict.fromkeys((0x21, 0x22, 0x26, 0x27), "d"),
    **dict.fromkeys((0x23, 0x28, 0x29), "n"),
    **dict.fromkeys((0x2A, 0x2B), "p"),
    **dict.fromkeys((0x2C, 0x2D), "b"),
    0x2E: "m",
    0x2F: "y",
    **dict.fromkeys((0x30, 0x31), "r"),
    **dict.fromkeys((0x32, 0x33, 0x34), "l"),
    0x35: "v",
    **dict.fromkeys((0x36, 0x37, 0x38), "s"),
    0x39: "h",
    # independent vowels and vowel signs; a/aa are dropped
    **dict.fromkeys((0x07, 0x08, 0x3F, 0x40), "i"),
    **dict.fromkeys((0x0D, 0x0E, 0x0F, 0x10, 0x45, 0x46, 0x47, 0x48), "i"),
    **dict.fromkeys((0x09, 0x0A, 0x41, 0x42), "u"),
    **dict.fromkeys((0x11, 0x12, 0x13, 0x14, 0x49, 0x4A, 0x4B, 0x4C), "u"),
    **dict.fromkeys((0x0B, 0x43), "ri"),
}
# Letters that sit outside the shared layout.
_SOUND_EXTRA = {
    "ৰ": "r",
    "ৱ": "v",
    "ৎ": "t",
    "য": "j",
    "ଯ": "j",
    "ୟ": "y",
    "ੰ": "n",
    "ੱ": "",
    "ೞ": "l",
}
# Two-codepoint letters of Bengali and Odia.
_PAIRS = {"য়": "\u09df", "ড়": "\u09dc", "ঢ়": "\u09dd", "ଡ଼": "\u0b5c", "ଢ଼": "\u0b5d"}
_SOUND_EXTRA |= {"\u09df": "y", "\u09dc": "r", "\u09dd": "r", "\u0b5c": "r", "\u0b5d": "r"}

_LATIN_RULES = [
    (re.compile(p), r)
    for p, r in [
        (r"ksh|x", "ks"), (r"chh|ch", "c"), (r"c(?![h])(?=[eiy])", "s"), (r"sh", "s"),
        (r"ph|f", "p"), (r"zh", "l"), (r"z", "j"), (r"w", "v"), (r"q", "k"),
        (r"([kgjtdb])h", r"\1"), (r"ck", "k"),
        (r"ee|ea|ei|ie|ai|ay(?![aeiou])|e", "i"), (r"oo|ou|au|aw|o", "u"), (r"a", ""),
    ]
]  # fmt: skip


def script_of(word: str) -> str:
    for ch in word:
        cp = ord(ch)
        if ch.isascii() and ch.isalpha():
            return "latn"
        if 0x0900 <= cp < 0x0D80:
            return next(n for n, base in _BLOCKS.items() if base == cp & ~0x7F)
        if 0x0600 <= cp < 0x0780:
            return "arab"
        if 0x1C50 <= cp < 0x1C80:
            return "olck"
        if 0xABC0 <= cp < 0xAC00:
            return "mtei"
    return "other"


@lru_cache(maxsize=200_000)
def phonetic(word: str) -> str:
    """Sound key for a normalised word, or "" when the word is too short or not supported."""
    script = script_of(word)
    if script == "latn":
        if not word.isascii() or not word.isalpha():
            return ""
        key = word
        for pattern, repl in _LATIN_RULES:
            key = pattern.sub(repl, key)
    elif script in _BLOCKS:
        base = _BLOCKS[script]
        # j + virama + ny is written one way but said, and romanised, "gy" (ज्ञान, gyan).
        for pair, letter in _PAIRS.items():
            word = word.replace(pair, letter)
        gya = chr(base + 0x1C) + chr(base + 0x4D) + chr(base + 0x1E)
        key = "".join(
            _SOUND_EXTRA[c] if c in _SOUND_EXTRA
            else _SOUND.get(ord(c) - base, "") if base <= ord(c) < base + 0x80 else ""
            for c in word.replace(gya, chr(base + 0x17) + chr(base + 0x2F))
        )  # fmt: skip
        # In the southern scripts a final anusvara is "m" (വെള്ളം, vellam).
        if base >= 0x0B80 and ord(word[-1]) == base + 0x02:
            key = key[:-1] + "m"
    else:
        return ""
    key = re.sub(r"n(?=[pbm])", "m", key)
    key = re.sub(r"(.)\1+", r"\1", key)
    # A trailing vowel is the least reliable part of romanised spelling.
    if len(key) > 3:
        key = key.rstrip("iu")
    return key if len(key) >= 2 else ""


def phonetic_keys(word: str) -> list[str]:
    """Keys to try for a query word, best first. Covers spelling habits that vary by region."""
    keys = [phonetic(word)]
    if script_of(word) == "latn":
        keys.append(phonetic(re.sub(r"(?<=[^aeiou])o(?=[^aeiou]|$)", "a", word)))  # kotha, kore
        keys.append(phonetic(re.sub(r"y(?=[aeiou])", "j", word)))  # yodi / jodi
        keys.append(phonetic(word.replace("v", "b").replace("w", "b")))  # vidyut / bidyut
    return [k for k in dict.fromkeys(keys) if k]
