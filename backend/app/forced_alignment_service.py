"""Word timing by forced alignment (timing only, never recognition).

Cloud ASR decides *what* was said. Sarvam stamps a whole ~25s request window
and synced lyrics stamp only line starts, so neither says *when* each word was
said. A CTC forced aligner (ctc-forced-aligner, Meta MMS, 1100+ languages)
places the known words on the audio itself.

Optional: when the library is missing, disabled with
TRANSCRIBE_FORCED_ALIGNMENT_ENABLED=false, or the result looks wrong, callers
keep the timing they already had.

Licensing: the default MMS weights are CC-BY-NC 4.0 (non-commercial). Point
TRANSCRIBE_FORCED_ALIGNMENT_MODEL at a commercially licensed CTC model before
charging for the product.
"""

from __future__ import annotations

import gc
import logging
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path

from .transcription_service import (
    TranscriptPayload,
    TranscriptWordPayload,
    _copy_word_payload,
    cached_vocal_stem_path,
)

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "MahmoudAshraf/mms-300m-1130-forced-aligner"
# App language labels/codes -> ISO 639-3, which the aligner's romanizer wants.
_ISO3_BY_LANGUAGE = {
    "ta": "tam", "tamil": "tam",
    "kn": "kan", "kannada": "kan",
    "te": "tel", "telugu": "tel",
    "hi": "hin", "hindi": "hin",
    "ml": "mal", "malayalam": "mal",
    "mr": "mar", "marathi": "mar",
    "bn": "ben", "bengali": "ben",
    "gu": "guj", "gujarati": "guj",
    "pa": "pan", "punjabi": "pan",
    "or": "ori", "odia": "ori",
    "en": "eng", "english": "eng",
}
_LATIN_WORD_RE = re.compile(r"^[\x00-\x7F]+$")
# One alignment at a time: the model takes ~2.5 GB of GPU memory, and the
# vocal separator shares the same 6 GB card.
_ALIGN_LOCK = threading.Lock()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def forced_alignment_available() -> bool:
    if not _env_bool("TRANSCRIBE_FORCED_ALIGNMENT_ENABLED", True):
        return False
    try:
        import ctc_forced_aligner  # noqa: F401
    except ImportError:
        return False
    return True


def _iso3(language: str | None) -> str | None:
    if not language:
        return None
    return _ISO3_BY_LANGUAGE.get(language.strip().lower())


@dataclass(frozen=True)
class _AlignedWord:
    start: float
    end: float
    score: float


def _align(audio_path: str, segments: list[list[str]], language: str | None) -> list[_AlignedWord] | None:
    """Align ``segments`` (lines of words) to the audio; one result per word."""
    import torch
    from ctc_forced_aligner import (
        generate_emissions,
        get_alignments,
        get_spans,
        load_alignment_model,
        load_audio,
        postprocess_results,
        preprocess_text,
    )

    words = [word for segment in segments for word in segment]
    if not words:
        return None
    iso = _iso3(language)
    romanize = not all(_LATIN_WORD_RE.match(word) for word in words)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model_path = os.getenv("TRANSCRIBE_FORCED_ALIGNMENT_MODEL", _DEFAULT_MODEL).strip() or _DEFAULT_MODEL

    with _ALIGN_LOCK:
        model = tokenizer = emissions = None
        try:
            model, tokenizer = load_alignment_model(device, model_path=model_path, dtype=dtype)
            waveform = load_audio(audio_path, model.dtype, model.device)
            emissions, stride = generate_emissions(model, waveform, batch_size=4)
            # One text segment per line: the aligner may skip audio between
            # segments (intros, instrumental breaks) instead of stretching
            # words across it.
            text = "\n".join(" ".join(segment) for segment in segments if segment)
            tokens_starred, text_starred = preprocess_text(
                text, romanize=romanize, language=iso or "eng", split_size="word"
            )
            alignments, scores, blank = get_alignments(emissions, tokens_starred, tokenizer)
            spans = get_spans(tokens_starred, alignments, blank)
            results = postprocess_results(text_starred, spans, stride, scores)
        finally:
            # Free the card for the next separation or alignment.
            del model, tokenizer, emissions
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

    if len(results) != len(words):
        logger.warning(
            "forced alignment returned %d spans for %d words; keeping existing timing",
            len(results),
            len(words),
        )
        return None
    return [
        _AlignedWord(start=float(item["start"]), end=float(item["end"]), score=float(item["score"]))
        for item in results
    ]


def _clean_alignment(
    aligned: list[_AlignedWord], segments: list[list[str]], duration_sec: float
) -> list[tuple[float, float]]:
    """Fix the aligner's usual failure modes on songs.

    CTC alignment can park a line's first word on an earlier sound (an intro
    chant) and let a word absorb an instrumental break or the outro. Those show
    up as a word stranded far before the next word of its own line, or as an
    absurdly long word.
    """
    max_word_sec = _env_float("TRANSCRIBE_FORCED_ALIGNMENT_MAX_WORD_SEC", 2.5)
    stranded_gap_sec = _env_float("TRANSCRIBE_FORCED_ALIGNMENT_STRANDED_GAP_SEC", 2.0)
    times = [(word.start, word.end) for word in aligned]

    index = 0
    for segment in segments:
        for position in range(len(segment)):
            start, end = times[index]
            if end - start > max_word_sec:
                end = start + max_word_sec
            next_in_line = position + 1 < len(segment)
            if next_in_line:
                next_start = aligned[index + 1].start
                if next_start - end > stranded_gap_sec:
                    length = min(end - start, 0.6)
                    end = next_start - 0.02
                    start = end - length
            times[index] = (start, end)
            index += 1

    cleaned: list[tuple[float, float]] = []
    previous_start = -1.0
    for start, end in times:
        start = max(start, previous_start + 0.01, 0.0)
        end = min(max(end, start + 0.05), duration_sec)
        cleaned.append((round(start, 3), round(end, 3)))
        previous_start = start
    return cleaned


def _segments_for(payload: TranscriptPayload) -> list[list[int]]:
    """Group word indices into lines: lyric lines when rebuilt from synced
    lyrics (ids carry the line number), otherwise sentence punctuation."""
    groups: list[list[int]] = []
    current: list[int] = []
    current_key: str | None = None
    for index, word in enumerate(payload.words):
        match = re.match(r"^(lyrics-sync(?:-rebuild|-rescue)?-\d+)-\d+$", word.id or "")
        key = match.group(1) if match else None
        if current and key != current_key and (key or current_key):
            groups.append(current)
            current = []
        current.append(index)
        current_key = key
        if key is None and re.search(r"[.!?।]$", word.text or ""):
            groups.append(current)
            current = []
            current_key = None
    if current:
        groups.append(current)
    return groups


def needs_forced_alignment(payload: TranscriptPayload) -> bool:
    """Only where existing word timing is not measured from the audio."""
    source = str(payload.source or "").lower()
    return "sarvam" in source or "lyrics_ref" in source


def maybe_align_word_timing(
    payload: TranscriptPayload,
    *,
    media_path: str,
    duration_sec: float,
) -> TranscriptPayload:
    """Re-time the transcript's words on the audio; unchanged on any failure."""
    if payload.is_mock or not payload.words or not needs_forced_alignment(payload):
        return payload
    if not forced_alignment_available():
        return payload

    vocals = cached_vocal_stem_path(media_path)
    audio_path = str(vocals) if vocals.exists() else media_path
    groups = _segments_for(payload)
    segments = [[payload.words[index].text for index in group] for group in groups]
    try:
        aligned = _align(audio_path, segments, payload.language)
    except Exception as exc:  # noqa: BLE001 - alignment is an enhancement
        logger.warning("forced alignment failed; keeping existing timing: %s", exc)
        return payload
    if aligned is None:
        return payload

    cleaned = _clean_alignment(aligned, segments, duration_sec)
    order = [index for group in groups for index in group]
    retimed = list(payload.words)
    for index, (start, end) in zip(order, cleaned):
        retimed[index] = _copy_word_payload(payload.words[index], start_sec=start, end_sec=end)
    logger.info(
        "forced alignment re-timed %d words from %s",
        len(retimed),
        Path(audio_path).name,
    )
    return TranscriptPayload(
        source=f"{payload.source}_aligned",
        language=payload.language,
        text=payload.text,
        words=retimed,
        is_mock=payload.is_mock,
    )
