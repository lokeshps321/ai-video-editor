"""Speech transcripts must keep the words Whisper heard, in the order heard.

Regressions captured from the Brad Pitt SAG acceptance speech (Groq Whisper):
words swapped wherever Whisper's timestamps ran a few ms backwards, a fast but
real phrase was deleted as an "impossible" word rate, and strict mode deleted a
deliberate refrain and a "Mr. X, Mr. Y" list as hallucinated repeats.
"""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("DATABASE_URL", "sqlite:////tmp/prompt_video_editor_test.db")
os.environ.setdefault("UPLOAD_DIR", "/tmp/prompt_video_editor_uploads")
os.environ.setdefault("RENDER_DIR", "/tmp/prompt_video_editor_renders")
os.environ.setdefault("TMP_DIR", "/tmp/prompt_video_editor_tmp")

from app import _transcription_filters as tf
from app._transcription_payloads import TranscriptWordPayload
from app.transcription_service import _TRANSCRIPTION_RUNTIME


def _build(spec: list[tuple[str, float, float]], source_pass: str = "primary") -> list[TranscriptWordPayload]:
    return [
        TranscriptWordPayload(
            id=f"w{index}", text=text, start_sec=start, end_sec=end, source_pass=source_pass
        )
        for index, (text, start, end) in enumerate(spec)
    ]


def _text(words: list[TranscriptWordPayload]) -> str:
    return " ".join(word.text for word in words)


@pytest.fixture
def speech_runtime():
    previous = (
        getattr(_TRANSCRIPTION_RUNTIME, "profile", None),
        getattr(_TRANSCRIPTION_RUNTIME, "mode", None),
    )
    _TRANSCRIPTION_RUNTIME.profile = "speech"
    _TRANSCRIPTION_RUNTIME.mode = "speech"
    yield
    _TRANSCRIPTION_RUNTIME.profile, _TRANSCRIPTION_RUNTIME.mode = previous


def test_normalize_keeps_recognition_order_when_timestamps_run_backwards() -> None:
    # Real Groq output: "This" stamped 40ms before "sisters".
    words = _build(
        [
            ("my", 5.98, 6.06),
            ("sisters.", 6.08, 6.90),
            ("This", 6.04, 6.90),
            ("means", 6.94, 7.10),
        ]
    )

    normalized = tf._normalize_words(words, 20.0, apply_offset=False)

    assert _text(normalized) == "my sisters. This means"
    starts = [word.start_sec for word in normalized]
    assert starts == sorted(starts)


def test_normalize_still_merges_separate_passes_by_time() -> None:
    primary = _build([("hello", 1.0, 1.4), ("world", 10.0, 10.4)])
    rescue = _build([("there", 5.0, 5.4)], source_pass="rescue")

    normalized = tf._normalize_words(primary + rescue, 20.0, apply_offset=False)

    assert _text(normalized) == "hello there world"


def test_fast_real_speech_survives_rate_filter() -> None:
    # "I've got to add this to my Tinder profile." -- ~9.2 words/sec from Groq.
    words = _build(
        [
            ("I've", 32.800, 32.955),
            ("got", 32.960, 32.975),
            ("to", 32.980, 33.055),
            ("add", 33.060, 33.155),
            ("this", 33.160, 33.295),
            ("to", 33.300, 33.455),
            ("my", 33.460, 33.575),
            ("Tinder", 33.580, 33.815),
            ("profile.", 33.820, 34.640),
        ]
    )

    filtered = tf._drop_impossible_rate_words(words, 60.0)

    assert _text(filtered) == "I've got to add this to my Tinder profile."


def test_strict_mode_keeps_speech_refrain_and_lists(monkeypatch, speech_runtime) -> None:
    monkeypatch.setenv("TRANSCRIBE_HALLUCINATION_STRICT", "true")
    refrain = ["we", "bring", "that", "to", "the", "screen."]
    spec: list[tuple[str, float, float]] = []
    cursor = 0.0
    for lead in (["We", "know", "pain,"], ["moments", "of", "wisdom,"], ["we", "know", "funny", "and"]):
        for token in lead + refrain:
            spec.append((token, cursor, cursor + 0.2))
            cursor += 0.25
        cursor += 2.0
    for token in ["Mr.", "Pacino,", "Mr.", "Dern,"]:
        spec.append((token, cursor, cursor + 0.2))
        cursor += 0.25

    filtered = tf._detect_hallucinations(_build(spec))

    text = _text(filtered)
    assert text.count("we bring that to the screen.") == 3
    assert "Mr. Pacino, Mr. Dern," in text
