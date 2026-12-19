import unicodedata

import pytest

from indicrecall.text import identifiers, normalize, phonetic, phonetic_keys, script_of, subwords, words


@pytest.mark.parametrize(
    "a,b",
    [
        ("ज़मीन", "जमीन"),  # nukta, as one or two code points, or left out
        ("\u095b\u092e\u0940\u0928", "ज\u093cमीन"),
        ("हाँ", "हां"),
        ("क्\u200dष", "क्ष"),  # joiner
        ("२०२४", "2024"),
        ("௧௨", "12"),
        ("1,00,000", "100000"),
        ("1,000,000", "1000000"),
        ("ന\u0d4d\u200d", "\u0d7b"),  # old and new Malayalam chillu
        ("كتاب", "کتاب"),  # Arabic and Urdu kaf
        ("Café", "cafe"),
        ("ＡＢＣ", "abc"),
    ],
)
def test_equivalent_spellings(a, b):
    assert normalize(a) == normalize(b)


def test_bengali_nukta_is_a_real_distinction():
    assert normalize("বড়") != normalize("বড")


def test_number_lists_are_not_joined():
    assert words("sections 1,2,3") == ["sections", "1", "2", "3"]


def test_words_keep_vowel_signs():
    assert words("किसानों की योजना।") == ["किसानों", "की", "योजना"]


def test_superscripts_do_not_crash():
    assert words("m² ① ½")


def test_identifiers():
    assert identifiers("see SEBI/HO/2024/17, v1.2 and rock/roll") == ["SEBI/HO/2024/17", "v1.2"]


def test_numbers_are_never_split():
    assert subwords("2024123") == ()


@pytest.mark.parametrize(
    "latin,native",
    [
        ("doodh", "दूध"), ("dudh", "दूध"), ("yojana", "योजना"), ("gyan", "ज्ञान"), ("kisan", "किसान"),
        ("chhatravritti", "छात्रवृत्ति"), ("shiksha", "शिक्षा"), ("zameen", "ज़मीन"), ("paal", "பால்"),
        ("vellam", "വെള്ളം"), ("neeru", "నీరు"), ("paisa", "ਪੈਸਾ"), ("kotha", "কথা"), ("pani", "પાણી"),
    ],
)  # fmt: skip
def test_romanised_words_meet_native_ones(latin, native):
    assert phonetic(normalize(native)) in phonetic_keys(latin)


@pytest.mark.parametrize("word", ["", "a", "क", "123", "ᱥᱟᱱ", "中文", "🙂", "é", "्", "़"])
def test_phonetic_handles_unsupported_input(word):
    assert isinstance(phonetic(normalize(word)), str)
    assert isinstance(phonetic_keys(normalize(word)), list)


def test_every_assigned_character_is_survivable():
    for cp in range(0x10FFFF):
        ch = chr(cp)
        if unicodedata.category(ch) not in ("Cn", "Co", "Cs", "Lo", "So"):
            for w in words(ch + "क" + ch):
                phonetic_keys(w)


def test_scripts():
    assert [script_of(w) for w in ("जल", "জল", "water", "پانی", "ᱫᱟᱜ", "ꯏꯁꯤꯡ", "12")] == [
        "deva", "beng", "latn", "arab", "olck", "mtei", "other",
    ]  # fmt: skip
