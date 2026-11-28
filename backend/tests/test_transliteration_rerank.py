"""Choosing among IndicXlit candidates. Candidate lists are the model's real
output (best guess first), so these pin the fixes without loading the model."""

from __future__ import annotations

import pytest

from app._transliteration_rerank import pick_romanization


@pytest.mark.parametrize(
    ("word", "lang", "candidates", "expected"),
    [
        # Model's first guess is an English word or the wrong consonant.
        ("तेरे", "hi", ["there", "tere", "terey", "taire"], "tere"),
        ("వీర", "te", ["vera", "veera", "viira", "weera"], "veera"),
        ("பட்டா", "ta", ["batta", "patta", "bhatta", "battaa"], "patta"),
        ("నేను", "te", ["neenu", "nenu", "naenu", "neanu"], "nenu"),
        # Language rules.
        ("दिल", "hi", ["dill", "dil", "dila", "dhil"], "dil"),  # final schwa dropped
        ("धड़कन", "hi", ["dhadkan", "dhadakan", "dharkan", "dhadkana"], "dhadkan"),  # medial schwa
        ("പ്രണയം", "ml", ["pranayam", "pranyam", "pranaym", "pranayan"], "pranayam"),
        ("പെയ്യുന്നു", "ml", ["peiyunnu", "peyyunnu", "paiyunnu", "peiyunu"], "peyyunnu"),
        ("சூரன்டா", "ta", ["surenta", "suranta", "suranda", "suuranta"], "suranda"),  # voiced after nasal
        ("நெஞ்சு", "ta", ["nenjchu", "nenju"], "nenju"),
    ],
)
def test_picks_the_spelling_that_matches_the_script(word, lang, candidates, expected) -> None:
    assert pick_romanization(word, lang, candidates) == expected


@pytest.mark.parametrize(
    ("word", "candidates"),
    [
        # Tamil stops soften between vowels; the model already had these right
        # and an earlier version of the rules wrongly hardened them.
        ("மொகமா", ["mogama", "mokama", "mogamaa"]),
        ("விட", ["vida", "vita", "veda"]),
        ("பொட", ["poda", "pota", "boda"]),
        ("அசுரா", ["asura", "ashura", "asuraa"]),
        ("சீறணும்", ["seeranum", "cheeranum", "siranum"]),
        ("நிக்கும்", ["nikkum", "nikum", "nickum"]),  # doubled consonant kept
    ],
)
def test_keeps_correct_tamil_first_guesses(word, candidates) -> None:
    assert pick_romanization(word, "ta", candidates) == candidates[0]


def test_kannada_keeps_long_vowels_and_doubles() -> None:
    assert pick_romanization("ನೀನು", "kn", ["neenu", "niinu", "ninu", "nienu"]) == "neenu"
    assert pick_romanization("ಕಣ್ಣಲ್ಲೇ", "kn", ["kannalle", "kannallee", "kannalley", "kanalle"]) == "kannalle"


def test_untested_languages_keep_the_model_pick() -> None:
    assert pick_romanization("আমি", "bn", ["aami", "ami"]) == "aami"


def test_single_or_empty_candidates() -> None:
    assert pick_romanization("दिल", "hi", ["dill"]) == "dill"
    assert pick_romanization("दिल", "hi", []) == "दिल"
