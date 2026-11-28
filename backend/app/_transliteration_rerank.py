"""Choose among IndicXlit's romanizations by how well each matches the script.

IndicXlit's single best guess is often an English-looking word ("there" for
तेरे, "poor" for போர், "vera" for వీర) or ignores the script's own sounds
("batta" for பட்டா). Its other candidates usually include the right one, so
each is scored against a phonetic reading of the original script:

1. Sounds first (vowel length and doubled consonants ignored, since both are
   spelled inconsistently): catches the wrong word or wrong consonant.
2. Then spelling detail (doubled consonants, long vowels): nikkum not nikum.
3. Then the plainer spelling: dil not dill, tera not teraa.
4. Then the model's own order.

Language rules cover Tamil (stops sound different by position), Hindi
(dropped final and medial "a"), Malayalam (final ് sounded "u") and the
Dravidian final anusvara ("m"). Measured on a 74-word answer key across
ta/kn/te/hi/ml: 84% -> 97% with no word made worse. Languages without tested
rules keep the model's own pick.
"""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate

# IndicXlit language code -> sanscript scheme of its script. Tamil goes via
# Devanagari (see _tamil_to_devanagari).
_SCHEMES = {
    "ta": sanscript.DEVANAGARI,
    "kn": sanscript.KANNADA,
    "te": sanscript.TELUGU,
    "hi": sanscript.DEVANAGARI,
    "ml": sanscript.MALAYALAM,
}
RERANK_LANGUAGES = frozenset(_SCHEMES)
_DRAVIDIAN = {"ta", "kn", "te", "ml"}

_ISO_MAP = (
    ("r̥", "r"), ("m̐", "n"), ("ch", "chh"), ("c", "ch"), ("ā", "A"), ("ī", "I"), ("ū", "U"),
    ("ē", "e"), ("ō", "o"), ("ṭ", "t"), ("ḍ", "d"), ("ṇ", "n"), ("ṣ", "sh"), ("ś", "sh"),
    ("ḻ", "zh"), ("ḷ", "l"), ("ṟ", "r"), ("ṉ", "n"), ("ṅ", "n"), ("ñ", "n"), ("ṁ", "n"),
    ("ṃ", "n"), ("ḥ", "h"), ("ẏ", "y"), ("q", "k"), ("w", "v"),
)
_DEVANAGARI_FINAL_CONSONANT = re.compile(r"[क-हक़-य़]़?$")
_CONSONANT = r"(?:[bcdfghjklmnpqrstvwxyz]h?)"
_TA_VOWEL = "[aāiīuūeēoō]"


def _tamil_to_devanagari(word: str) -> str:
    # Tamil's Unicode block mirrors Devanagari's layout, so shifting keeps each
    # letter's plain (voiceless, unaspirated) value. sanscript's own Tamil
    # scheme reads பட்டா as "bhaḍhḍhā".
    return "".join(chr(ord(c) - 0x280) if 0x0B80 <= ord(c) <= 0x0BFF else c for c in word)


def _tamil_spoken(iso: str) -> str:
    """Tamil letters sound different by position; romanize as spoken.

    Doubled stops stay hard (katthi, patta); a single stop between vowels or
    after a nasal softens (mogama, poda, udhiram, asura; nenjam, sooranda);
    word-initial ச is "s" (seeranum); ற்ற is "tr" (mutrilume). Dental த is
    written "th"/"dh", retroflex ட "t"/"d".
    """
    geminates = {"kk": "\x01", "ṭṭ": "\x02", "tt": "\x03", "pp": "\x04", "cc": "\x05", "ṟṟ": "\x06"}
    for spelled, mark in geminates.items():
        iso = iso.replace(spelled, mark)
    iso = re.sub(r"^c", "s", iso)
    iso = re.sub(rf"(?<={_TA_VOWEL})k(?={_TA_VOWEL})", "g", iso)
    iso = re.sub(rf"(?<={_TA_VOWEL})ṭ(?={_TA_VOWEL})", "ḍ", iso)
    iso = re.sub(rf"(?<={_TA_VOWEL})t(?={_TA_VOWEL})", "d", iso)
    iso = re.sub(rf"(?<={_TA_VOWEL})c(?={_TA_VOWEL})", "s", iso)
    iso = re.sub(r"([nñṅṇṉ])c", r"\1j", iso)
    iso = re.sub(r"([nṇṉ])ṭ", r"\1ḍ", iso)
    iso = re.sub(r"([nṉ])t", r"\1d", iso)
    iso = re.sub(r"([nṅṇṉ])k", r"\1g", iso).replace("mp", "mb")
    iso = re.sub(r"t(?!h)", "th", iso)
    iso = re.sub(r"d(?!h)", "dh", iso)
    iso = iso.replace("ṭ", "t").replace("ḍ", "d").replace("ṟ", "r")
    for mark, spoken in {"\x01": "kk", "\x02": "tt", "\x03": "tth", "\x04": "pp", "\x05": "chch", "\x06": "tr"}.items():
        iso = iso.replace(mark, spoken)
    return iso


def _reference_key(word: str, lang: str) -> str:
    source = _tamil_to_devanagari(word) if lang == "ta" else word
    iso = unicodedata.normalize("NFC", transliterate(source, _SCHEMES[lang], sanscript.ISO).lower())
    if lang in _DRAVIDIAN:
        # Final / pre-labial anusvara is "m" in Dravidian languages (pranayam).
        iso = re.sub(r"[ṁṃ](?=$|[pbm])", "m", iso)
    iso = iso.replace("ṛ", "d")  # Hindi ड़ is written d: dhadkan
    if lang == "ta":
        iso = _tamil_spoken(iso)
    for spelled, key in _ISO_MAP:
        iso = iso.replace(spelled, key)
    iso = "".join(c for c in unicodedata.normalize("NFD", iso) if not unicodedata.combining(c))
    if lang == "hi" and _DEVANAGARI_FINAL_CONSONANT.search(word):
        iso = re.sub(r"a$", "", iso)  # Hindi drops a word-final inherent vowel: दिल = dil
    if lang == "ml" and word.endswith("്"):
        iso += "u"  # Malayalam final chandrakkala is sounded "u": paattaanu, manassu
    return re.sub(r"[^a-zA-Z]", "", iso)


def _reference_keys(word: str, lang: str) -> list[str]:
    key = _reference_key(word, lang)
    keys = [key]
    if lang == "hi":
        # Spoken Hindi also drops a medial "a" (धड़कन dhad-kan, सजना saj-na).
        syncopated = re.sub(rf"([aeiou]{_CONSONANT})a({_CONSONANT}[aeiou])", r"\1\2", key, count=1)
        if syncopated != key:
            keys.append(syncopated)
    return keys


def _candidate_key(candidate: str) -> str:
    key = candidate.lower().replace("w", "v").replace("ae", "e")
    for spelled, mark in (("aa", "A"), ("ee", "I"), ("ii", "I"), ("oo", "U"), ("uu", "U")):
        key = key.replace(spelled, mark)
    return re.sub(r"[^a-zA-Z]", "", key)


def _fold(key: str, lang: str, *, detail: bool) -> str:
    if detail:
        if lang == "hi":
            key = key.replace("I", "i").replace("U", "u")  # nahin, zindagi
        # Only a word-final long vowel is optional in practice (tera / teraa).
        return re.sub(r"[AIU]$", lambda m: m.group(0).lower(), key)
    if lang == "ta":
        # Tamil script does not mark voicing or aspiration: compare sound classes.
        for spelled, sound in (
            ("chh", "S"), ("ch", "S"), ("sh", "S"), ("th", "t"), ("dh", "t"), ("bh", "p"),
            ("gh", "k"), ("kh", "k"), ("ph", "p"), ("d", "t"), ("b", "p"), ("g", "k"),
            ("j", "S"), ("s", "S"),
        ):
            key = key.replace(spelled, sound)
    key = key.replace("A", "a").replace("I", "i").replace("U", "u")
    return re.sub(r"([bcdfghjklmnpqrstvxyzS])\1+", r"\1", key)


def _ratio(a: str, b: str) -> float:
    return SequenceMatcher(a=a, b=b, autojunk=False).ratio()


def _sound_score(candidate: str, references: list[str], lang: str) -> float:
    key = _fold(_candidate_key(candidate), lang, detail=False)
    score = max(_ratio(_fold(ref, lang, detail=False), key) for ref in references)
    if lang == "ta":
        initial = _fold(references[0], lang, detail=False)[:1]
        # Native Tamil words never start with a voiced stop: பட்டா is "patta".
        if candidate[:1].lower() in "bdgj" and initial in "ptkS":
            score -= 0.15
        # After a nasal, Tamil stops are voiced: ன்ட "nd", ம்ப "mb", ங்க "ng".
        if re.search(r"n[tk]|mp", candidate.lower()):
            score -= 0.02
    return score


def _detail_score(candidate: str, references: list[str], lang: str) -> float:
    key = _fold(_candidate_key(candidate), lang, detail=True)
    score = max(_ratio(_fold(ref, lang, detail=True), key) for ref in references)
    # Natural romanization writes long u/i as "oo"/"ee" (choodu, neenu).
    return score - 0.001 * len(re.findall(r"uu|ii", candidate.lower()))


def pick_romanization(word: str, lang: str, candidates: list[str]) -> str:
    """Best candidate for ``word``; the first candidate when nothing applies."""
    if not candidates:
        return word
    if lang not in RERANK_LANGUAGES or len(candidates) == 1:
        return candidates[0]
    try:
        references = _reference_keys(word, lang)
    except Exception:  # noqa: BLE001 - a scoring problem must not lose the word
        return candidates[0]
    if not any(references):
        return candidates[0]
    return max(
        candidates,
        key=lambda c: (
            round(_sound_score(c, references, lang), 6),
            round(_detail_score(c, references, lang), 6),
            -len(c),
            -candidates.index(c),
        ),
    )
