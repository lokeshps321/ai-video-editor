"""Forced-alignment word timing: when it runs, how its output is cleaned, and
that any failure keeps the timing the transcript already had."""

from __future__ import annotations

import os

os.environ.setdefault("DATABASE_URL", "sqlite:////tmp/prompt_video_editor_test.db")
os.environ.setdefault("UPLOAD_DIR", "/tmp/prompt_video_editor_uploads")
os.environ.setdefault("RENDER_DIR", "/tmp/prompt_video_editor_renders")
os.environ.setdefault("TMP_DIR", "/tmp/prompt_video_editor_tmp")

import pytest

from app import forced_alignment_service as fa
from app.transcription_service import TranscriptPayload, TranscriptWordPayload


def _payload(source: str, spec: list[tuple[str, str, float, float]]) -> TranscriptPayload:
    words = [
        TranscriptWordPayload(id=word_id, text=text, start_sec=start, end_sec=end)
        for word_id, text, start, end in spec
    ]
    return TranscriptPayload(
        source=source,
        language="ta",
        text=" ".join(word.text for word in words),
        words=words,
        is_mock=False,
    )


def test_only_unmeasured_timing_is_realigned() -> None:
    assert fa.needs_forced_alignment(_payload("sarvam", [("a", "x", 0, 1)]))
    assert fa.needs_forced_alignment(_payload("groq_gapfill_lyrics_ref", [("a", "x", 0, 1)]))
    # Groq word times are measured; leave plain Groq transcripts alone.
    assert not fa.needs_forced_alignment(_payload("groq", [("a", "x", 0, 1)]))


def test_segments_follow_synced_lyric_lines() -> None:
    payload = _payload(
        "sarvam_lyrics_ref",
        [
            ("lyrics-sync-rebuild-0-0", "pattaa", 35.0, 35.5),
            ("lyrics-sync-rebuild-0-1", "katthi", 35.5, 36.0),
            ("lyrics-sync-rebuild-1-0", "vetta", 38.8, 39.2),
            ("lyrics-sync-rebuild-1-1", "ratham", 39.2, 39.6),
        ],
    )

    assert fa._segments_for(payload) == [[0, 1], [2, 3]]


def test_segments_split_plain_transcripts_on_sentence_ends() -> None:
    payload = _payload(
        "sarvam",
        [("w0", "one", 0, 1), ("w1", "two.", 1, 2), ("w2", "three", 2, 3)],
    )

    assert fa._segments_for(payload) == [[0, 1], [2]]


def test_clean_alignment_fixes_stranded_and_runaway_words() -> None:
    # Real failure modes from "Veezha Veera": the first word parked on the
    # intro chant 7s early, and the last word stretched over the outro.
    aligned = [
        fa._AlignedWord(28.20, 28.80, -0.5),
        fa._AlignedWord(36.10, 36.32, -1.0),
        fa._AlignedWord(36.40, 36.68, -0.3),
        fa._AlignedWord(212.86, 238.36, -0.4),
    ]
    segments = [["pattaa", "katthi", "thappa"], ["asura"]]

    cleaned = fa._clean_alignment(aligned, segments, 238.35)

    first_start, first_end = cleaned[0]
    assert 35.0 < first_start < first_end < 36.10
    assert cleaned[3][1] - cleaned[3][0] <= 2.5
    starts = [start for start, _end in cleaned]
    assert starts == sorted(starts)


def test_alignment_retimes_words_in_place(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    payload = _payload(
        "sarvam",
        [("w0", "pattaa", 25.0, 26.0), ("w1", "katthi", 26.0, 27.0)],
    )
    media = tmp_path / "song.mp4"
    media.write_bytes(b"")
    seen: dict[str, object] = {}

    def fake_align(audio_path, segments, language):
        seen["audio"] = audio_path
        return [fa._AlignedWord(35.48, 36.08, -0.4), fa._AlignedWord(36.10, 36.32, -1.0)]

    monkeypatch.setattr(fa, "forced_alignment_available", lambda: True)
    monkeypatch.setattr(fa, "_align", fake_align)

    result = fa.maybe_align_word_timing(payload, media_path=str(media), duration_sec=240.0)

    assert result.source == "sarvam_aligned"
    assert [(w.id, w.text, w.start_sec) for w in result.words] == [
        ("w0", "pattaa", 35.48),
        ("w1", "katthi", 36.1),
    ]
    # No cached vocals next to this media, so the media itself is used.
    assert seen["audio"] == str(media)


def test_alignment_prefers_cached_vocals(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    payload = _payload("sarvam", [("w0", "pattaa", 25.0, 26.0)])
    media = tmp_path / "song.mp4"
    media.write_bytes(b"")
    (tmp_path / "song_vocals.wav").write_bytes(b"RIFF")
    seen: dict[str, object] = {}

    def fake_align(audio_path, segments, language):
        seen["audio"] = audio_path
        return [fa._AlignedWord(35.0, 35.5, -0.4)]

    monkeypatch.setattr(fa, "forced_alignment_available", lambda: True)
    monkeypatch.setattr(fa, "_align", fake_align)

    fa.maybe_align_word_timing(payload, media_path=str(media), duration_sec=240.0)

    assert seen["audio"] == str(tmp_path / "song_vocals.wav")


@pytest.mark.parametrize("failure", ["raises", "returns_none"])
def test_alignment_failure_keeps_existing_timing(
    monkeypatch: pytest.MonkeyPatch, tmp_path, failure: str
) -> None:
    payload = _payload("sarvam", [("w0", "pattaa", 25.0, 26.0)])

    def fake_align(audio_path, segments, language):
        if failure == "raises":
            raise RuntimeError("CUDA out of memory")
        return None

    monkeypatch.setattr(fa, "forced_alignment_available", lambda: True)
    monkeypatch.setattr(fa, "_align", fake_align)

    result = fa.maybe_align_word_timing(
        payload, media_path=str(tmp_path / "song.mp4"), duration_sec=240.0
    )

    assert result is payload


def test_alignment_can_be_switched_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRANSCRIBE_FORCED_ALIGNMENT_ENABLED", "false")

    assert fa.forced_alignment_available() is False
