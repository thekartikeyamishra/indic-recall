import random
import unicodedata

import pytest

from indicrecall.chunk import chunk

HINDI = "किसान को आवेदन करना होगा। साथ में प्रमाण पत्र लगाएं। "


@pytest.mark.parametrize("size", [64, 200, 1800])
@pytest.mark.parametrize(
    "text",
    [HINDI * 60, "क्ष" * 2000, "word " * 2000, "x" * 9000, "🙂" * 900, "a.b\n\n" * 400,
     "ক" + "\u09be" * 900,
     "\u0915\u094d\u200d" * 500],
)  # fmt: skip
def test_bounds_and_full_coverage(text, size):
    spans = chunk(text, size)
    covered = set()
    for s in spans:
        assert 0 <= s.start < s.end <= len(text)
        assert len(text[s.start : s.end].encode()) <= size
        covered.update(range(s.start, s.end))
    assert all(text[i].isspace() for i in range(len(text)) if i not in covered)
    assert all(b.start > a.start for a, b in zip(spans, spans[1:], strict=False))


def test_never_cuts_inside_a_syllable():
    text = "क्षत्रियों" * 400
    for s in chunk(text, 200):
        assert unicodedata.category(text[s.start])[0] != "M"
        assert text[s.end - 1] != "\u094d"


def test_short_text_is_one_chunk():
    assert len(chunk(HINDI)) == 1


@pytest.mark.parametrize("text", ["", "  \n ", "\u200b\n"])
def test_blank(text):
    assert len(chunk(text)) <= 1


def test_decimals_are_not_sentence_ends():
    assert len(chunk("Rate is 3.5 percent" + " x" * 10, 64)) == 1


def test_random_text():
    rng = random.Random(1)
    alphabet = "कखािी्ं। .\n?\u200d\u200cabc தமி்🙂"
    for _ in range(300):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 600)))
        for s in chunk(text, 64):
            assert len(text[s.start : s.end].encode()) <= 64


def test_rejects_tiny_limit():
    with pytest.raises(ValueError):
        chunk("x", 10)
