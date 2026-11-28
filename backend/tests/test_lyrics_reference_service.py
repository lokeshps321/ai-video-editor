from app.lyrics_reference_service import (
    LyricsReference,
    align_reference_lyrics,
    looks_like_song_media,
    parse_track_hints,
)
from app.transcription_service import TranscriptPayload, TranscriptWordPayload


def _payload(entries: list[tuple[float, float, str]]) -> TranscriptPayload:
    words = [
        TranscriptWordPayload(id=f"w{idx}", text=text, start_sec=start_sec, end_sec=end_sec)
        for idx, (start_sec, end_sec, text) in enumerate(entries)
    ]
    return TranscriptPayload(
        source="chunked:groq_gapfill",
        language="English",
        text=" ".join(word.text for word in words),
        words=words,
        is_mock=False,
    )


def _entries_from_tokens(tokens: list[str], *, step_sec: float = 0.2) -> list[tuple[float, float, str]]:
    entries: list[tuple[float, float, str]] = []
    cursor = 0.0
    for token in tokens:
        start_sec = round(cursor, 3)
        end_sec = round(cursor + step_sec, 3)
        entries.append((start_sec, end_sec, token))
        cursor += step_sec
    return entries


def test_parse_track_hints_strips_music_video_noise() -> None:
    artist, track, query = parse_track_hints(
        "Coolio_-_Gangsta_s_Paradise_feat._L.V._Official_Music_Video_1080P.mp4"
    )
    assert artist == "Coolio"
    assert track == "Gangsta s Paradise feat. L.V"
    assert query == "Coolio Gangsta s Paradise feat. L.V"


def test_parse_track_hints_extracts_track_and_artist_from_movie_song_filename() -> None:
    artist, track, query = parse_track_hints(
        "Lose My Mind (Movie Version) 4K  Don Toliver (feat. Doja Cat) [From F1® The Movie]  #F1Movie_1080p.mp4"
    )
    assert artist == "Don Toliver (feat. Doja Cat)"
    assert track == "Lose My Mind"
    assert query == "Don Toliver (feat. Doja Cat) Lose My Mind"


def test_looks_like_song_media_matches_music_video_filename() -> None:
    assert looks_like_song_media(
        "Googly_-_Bisilu_Kudreyondu_Full_Song_Video_Yash_Kriti_Kharbanda_720P.mp4"
    )
    assert not looks_like_song_media("weekly_product_walkthrough_meeting.mp4")


def test_align_reference_lyrics_replaces_bad_asr_words_with_reference() -> None:
    payload = _payload(
        [
            (0.0, 0.2, "They've"),
            (0.2, 0.4, "been"),
            (0.4, 0.6, "spending"),
            (0.6, 0.8, "most"),
            (0.8, 1.0, "our"),
            (1.0, 1.2, "lives"),
            (1.2, 1.4, "living"),
            (1.4, 1.6, "in"),
            (1.6, 1.8, "the"),
            (1.8, 2.0, "justice"),
            (2.0, 2.2, "paradise"),
            (2.2, 2.4, "Tell"),
            (2.4, 2.6, "me"),
            (2.6, 2.8, "why"),
            (2.8, 3.0, "are"),
            (3.0, 3.2, "we"),
            (3.2, 3.4, "so"),
            (3.4, 3.6, "blind"),
            (3.6, 3.8, "to"),
            (3.8, 4.0, "see"),
        ]
    )
    reference = LyricsReference(
        track_name="Gangsta's Paradise",
        artist_name="Coolio",
        plain_lyrics=(
            "They've been spending most their lives living in the gangsta's paradise "
            "Tell me why are we so blind to see"
        ),
        duration_sec=4.0,
        score=0.99,
    )

    result = align_reference_lyrics(payload, reference, duration_sec=4.0)

    assert "justice" not in result.text.lower()
    assert "gangsta's paradise" in result.text.lower()
    assert result.source.endswith("_lyrics_ref")
    assert all(word.source_pass == "manual" for word in result.words)
    assert any((word.quality_score or 0) < 1.0 for word in result.words)


def test_align_reference_lyrics_preserves_repeated_chorus_order() -> None:
    payload = _payload(
        _entries_from_tokens(
            [
                "Keep",
                "spendin'",
                "most",
                "our",
                "lives",
                "livin'",
                "in",
                "the",
                "gangsta's",
                "paradise",
                "Tell",
                "me",
                "why",
                "are",
                "we",
                "so",
                "blind",
                "to",
                "see",
                "That",
                "the",
                "ones",
                "we",
                "hurt",
                "are",
                "you",
                "and",
                "me",
                "Keep",
                "spendin'",
                "most",
                "our",
                "me",
                "lives",
                "livin'",
                "in",
                "the",
                "justice",
                "paradise",
                "Share",
                "me",
                "why",
                "are",
                "we",
                "so",
                "blind",
                "to",
                "see",
                "That",
                "the",
                "ones",
                "we",
                "hurt",
                "are",
                "you",
                "and",
                "me",
            ]
        )
    )
    reference = LyricsReference(
        track_name="Gangsta's Paradise",
        artist_name="Coolio",
        plain_lyrics="\n".join(
            [
                "Keep spendin' most our lives livin' in the gangsta's paradise",
                "Tell me why are we so blind to see",
                "That the ones we hurt are you and me",
                "Keep spendin' most our lives livin' in the gangsta's paradise",
                "Tell me why are we so blind to see",
                "That the ones we hurt are you and me",
            ]
        ),
        duration_sec=11.4,
        score=0.99,
    )

    result = align_reference_lyrics(payload, reference, duration_sec=11.4)
    lower_text = result.text.lower()

    assert "justice" not in lower_text
    assert "share me why" not in lower_text
    assert (
        lower_text.count("keep spendin' most our lives livin' in the gangsta's paradise")
        == 2
    )
    assert lower_text.count("tell me why are we so blind to see") == 2
    assert len({word.id for word in result.words}) == len(result.words)



def test_align_reference_lyrics_prefers_synced_lyrics_when_available() -> None:
    payload = _payload(
        _entries_from_tokens(
            [
                "as",
                "i",
                "walk",
                "through",
                "the",
                "valley",
                "of",
                "the",
                "shadow",
                "of",
                "death",
                "i",
                "take",
                "a",
                "look",
                "at",
                "my",
                "life",
                "and",
                "realise",
                "there's",
                "nothing",
                "left",
                "cause",
                "i've",
                "been",
                "blasting",
                "and",
                "laughing",
                "so",
                "long",
                "that",
                "my",
                "mind",
                "is",
                "gone",
            ],
            step_sec=0.25,
        )
    )
    synced_lines = [
        "[00:00.00] As I walk through the valley",
        "[00:02.00] of the shadow of death",
        "[00:04.00] I take a look at my life",
        "[00:06.00] and realize there's nothing left",
        "[00:08.00] Cause I've been blasting and laughing",
        "[00:10.00] so long that my mind is gone",
    ]
    reference = LyricsReference(
        track_name="Gangsta's Paradise",
        artist_name="Coolio",
        plain_lyrics=" ".join(line.split("] ", 1)[1] for line in synced_lines),
        duration_sec=12.0,
        score=0.99,
        synced_lyrics="\n".join(synced_lines),
    )

    result = align_reference_lyrics(payload, reference, duration_sec=12.0)
    lower_text = result.text.lower()

    assert lower_text.startswith("as i walk through the valley of the shadow of death")
    assert "realize there's nothing left" in lower_text or "realise there's nothing left" in lower_text
    assert result.words[0].start_sec == 0.0
    assert any(word.text.lower() in {"realize", "realise"} for word in result.words)


def test_align_reference_lyrics_trims_synced_prefix_noise() -> None:
    payload = _payload(
        _entries_from_tokens(
            [
                "comments",
                "questions",
                "please",
                "post",
                "them",
                "below",
                "as",
                "i",
                "walk",
                "through",
                "the",
                "valley",
                "of",
                "the",
                "shadow",
                "of",
                "death",
                "i",
                "take",
                "a",
                "look",
                "at",
                "my",
                "life",
                "and",
                "realize",
                "there's",
                "nothing",
                "left",
            ],
            step_sec=0.25,
        )
    )
    synced_lines = [
        "[00:01.50] As I walk through the valley",
        "[00:03.50] of the shadow of death",
        "[00:05.50] I take a look at my life",
        "[00:07.50] and realize there's nothing left",
        "[00:09.50] Cause I've been blasting and laughing",
        "[00:11.50] so long that my mind is gone",
    ]
    reference = LyricsReference(
        track_name="Gangsta's Paradise",
        artist_name="Coolio",
        plain_lyrics=" ".join(line.split("] ", 1)[1] for line in synced_lines),
        duration_sec=14.0,
        score=0.99,
        synced_lyrics="\n".join(synced_lines),
    )

    result = align_reference_lyrics(payload, reference, duration_sec=14.0)

    assert result.text.lower().startswith("as i walk through the valley")
    assert "comments questions please" not in result.text.lower()


def test_align_reference_lyrics_keeps_asr_line_when_synced_lyrics_disagree_too_much() -> None:
    payload = _payload(
        _entries_from_tokens(
            [
                "to",
                "be",
                "treated",
                "like",
                "a",
                "punk",
                "you",
                "know",
                "that's",
                "unheard",
                "of",
                "still",
                "more",
                "words",
                "to",
                "keep",
                "alignment",
                "safe",
                "for",
                "testing",
                "more",
                "tokens",
                "again",
                "here",
            ],
            step_sec=0.5,
        )
    )
    synced_lines = [
        "[00:00.00] Me be treated like a punk you know that's unheard of",
        "[00:06.00] different words for another line right here now",
        "[00:12.00] more different words for another line right here",
        "[00:18.00] more different words for another line right here",
        "[00:24.00] more different words for another line right here",
        "[00:30.00] more different words for another line right here",
    ]
    reference = LyricsReference(
        track_name="Gangsta's Paradise",
        artist_name="Coolio",
        plain_lyrics=" ".join(line.split("] ", 1)[1] for line in synced_lines),
        duration_sec=36.0,
        score=0.99,
        synced_lyrics="\n".join(synced_lines),
    )

    result = align_reference_lyrics(payload, reference, duration_sec=36.0)
    lower_text = result.text.lower()

    assert "to be treated like a punk" in lower_text
    assert "me be treated like a punk" not in lower_text


def test_align_reference_lyrics_rescues_synced_line_when_timestamps_drift() -> None:
    payload = _payload(
        _entries_from_tokens(
            [
                "As",
                "I",
                "walk",
                "through",
                "the",
                "valley",
                "of",
                "the",
                "shadow",
                "of",
                "death",
                "I",
                "take",
                "a",
                "look",
                "at",
                "my",
                "life",
                "and",
                "realize",
                "there's",
                "nothing",
                "left",
                "To",
                "be",
                "treated",
                "like",
                "a",
                "punk",
                "you",
                "know",
                "that's",
                "unheard",
                "of",
            ],
            step_sec=0.35,
        )
    )
    synced_lines = [
        "[00:00.00] As I walk through the valley of the shadow of death",
        "[00:05.20] I take a look at my life and realize there's nothing left",
        "[00:12.80] To be treated like a punk you know that's unheard of",
        "[00:18.00] more different words for another line right here",
        "[00:24.00] more different words for another line right here",
        "[00:30.00] more different words for another line right here",
    ]
    reference = LyricsReference(
        track_name="Gangsta's Paradise",
        artist_name="Coolio",
        plain_lyrics=" ".join(line.split("] ", 1)[1] for line in synced_lines),
        duration_sec=36.0,
        score=0.99,
        synced_lyrics="\n".join(synced_lines),
    )

    result = align_reference_lyrics(payload, reference, duration_sec=36.0)
    lower_text = result.text.lower()

    assert "to be treated like a punk" in lower_text
    assert result.source.endswith("_lyrics_ref")


def test_align_reference_lyrics_estimates_global_synced_offset() -> None:
    payload = _payload(
        _entries_from_tokens(
            [
                "As",
                "I",
                "walk",
                "through",
                "the",
                "valley",
                "of",
                "the",
                "shadow",
                "of",
                "death",
                "I",
                "take",
                "a",
                "look",
                "at",
                "my",
                "life",
                "and",
                "realize",
                "there's",
                "nothing",
                "left",
                "Cause",
                "I've",
                "been",
                "blastin'",
                "and",
                "laughin'",
                "so",
                "long",
                "that",
                "my",
                "mind",
                "is",
                "gone",
            ],
            step_sec=0.33,
        )
    )
    synced_lines = [
        "[00:12.00] As I walk through the valley of the shadow of death",
        "[00:15.20] I take a look at my life and realize there's nothing left",
        "[00:18.40] Cause I've been blastin' and laughin' so long that my mind is gone",
        "[00:24.00] more different words for another line right here",
        "[00:30.00] more different words for another line right here",
        "[00:36.00] more different words for another line right here",
    ]
    reference = LyricsReference(
        track_name="Gangsta's Paradise",
        artist_name="Coolio",
        plain_lyrics=" ".join(line.split("] ", 1)[1] for line in synced_lines),
        duration_sec=42.0,
        score=0.99,
        synced_lyrics="\n".join(synced_lines),
    )

    result = align_reference_lyrics(payload, reference, duration_sec=42.0)
    lower_text = result.text.lower()

    assert lower_text.startswith("as i walk through the valley of the shadow of death")
    assert "realize there's nothing left" in lower_text
    assert result.source.endswith("_lyrics_ref")


def test_align_reference_lyrics_sanitizes_obvious_reference_corruption() -> None:
    payload = _payload(
        _entries_from_tokens(
            [
                "But",
                "I",
                "ain't",
                "never",
                "crossed",
                "a",
                "man",
                "that",
                "didn't",
                "deserve",
                "it",
                "Me",
                "be",
                "treated",
                "like",
                "a",
                "punk",
                "you",
                "know",
                "that's",
                "unheard",
                "of",
            ],
            step_sec=0.35,
        )
    )
    synced_lines = [
        "[00:00.00] But I ain't never crossed a man that didn't deserve it",
        "[00:04.20] Me be treated like a punk you know that's unheard of",
        "[00:10.00] more different words for another line right here",
        "[00:16.00] more different words for another line right here",
        "[00:22.00] more different words for another line right here",
        "[00:28.00] more different words for another line right here",
    ]
    reference = LyricsReference(
        track_name="Gangsta's Paradise",
        artist_name="Coolio",
        plain_lyrics=" ".join(line.split("] ", 1)[1] for line in synced_lines),
        duration_sec=34.0,
        score=0.99,
        synced_lyrics="\n".join(synced_lines),
    )

    result = align_reference_lyrics(payload, reference, duration_sec=34.0)
    lower_text = result.text.lower()

    assert "to be treated like a punk" in lower_text
    assert "me be treated like a punk" not in lower_text


def test_align_reference_lyrics_skips_when_alignment_ratio_is_too_low(monkeypatch) -> None:
    monkeypatch.setenv("TRANSCRIBE_LYRICS_REFERENCE_MIN_ALIGNMENT_RATIO", "0.95")
    payload = _payload([(0.0, 0.2, "hello"), (0.2, 0.4, "world")] * 12)
    reference = LyricsReference(
        track_name="Song",
        artist_name="Artist",
        plain_lyrics="different words entirely " * 10,
        duration_sec=4.8,
        score=0.99,
    )

    result = align_reference_lyrics(payload, reference, duration_sec=4.8)
    assert result is payload


def _span_words(entries: list[tuple[float, float, str]]) -> list[TranscriptWordPayload]:
    return [
        TranscriptWordPayload(id=f"s{idx}", text=text, start_sec=start_sec, end_sec=end_sec)
        for idx, (start_sec, end_sec, text) in enumerate(entries)
    ]


def test_synced_line_span_uses_short_gap_directly() -> None:
    from app.lyrics_reference_service import _synced_line_span

    span = _synced_line_span(
        ["one", "two", "three"],
        adjusted_start_sec=10.0,
        next_start_sec=13.0,
    )
    assert abs(span - 2.98) < 1e-6


def test_synced_line_span_heuristic_for_long_gap_without_asr() -> None:
    from app.lyrics_reference_service import _synced_line_span

    tokens = ["w"] * 10
    span = _synced_line_span(
        tokens,
        adjusted_start_sec=10.0,
        next_start_sec=16.0,
    )
    # 0.24 * 10 * 1.6 = 3.84 — no longer squeezed to 2.4s, still under the gap
    assert abs(span - 3.84) < 1e-6


def test_synced_line_span_caps_at_ceiling_for_huge_gap() -> None:
    from app.lyrics_reference_service import _synced_line_span

    tokens = ["w"] * 30
    span = _synced_line_span(
        tokens,
        adjusted_start_sec=10.0,
        next_start_sec=25.0,
    )
    assert span <= 8.0


def test_synced_line_span_measures_from_asr_words() -> None:
    from app.lyrics_reference_service import _synced_line_span

    tokens = ["w"] * 10
    asr_words = _span_words(
        [(10.0 + 0.55 * i, 10.0 + 0.55 * i + 0.4, f"t{i}") for i in range(10)]
    )
    span = _synced_line_span(
        tokens,
        adjusted_start_sec=10.0,
        next_start_sec=16.0,
        asr_words=asr_words,
    )
    # Last ASR word ends at 10 + 0.55*9 + 0.4 = 15.35 → measured span 5.35s
    assert abs(span - 5.35) < 1e-6


def test_synced_line_span_falls_back_when_asr_sparse() -> None:
    from app.lyrics_reference_service import _synced_line_span

    tokens = ["w"] * 10
    asr_words = _span_words([(10.0, 10.4, "t0"), (11.0, 11.4, "t1")])
    span = _synced_line_span(
        tokens,
        adjusted_start_sec=10.0,
        next_start_sec=16.0,
        asr_words=asr_words,
    )
    assert abs(span - 3.84) < 1e-6


def _indic_mode():
    from app.lyrics_reference_service import _INDIC_MATCH_MODE

    return _INDIC_MATCH_MODE


def test_normalize_token_romanizes_kannada_script() -> None:
    from app.lyrics_reference_service import _normalize_token

    token = _indic_mode().set(True)
    try:
        assert _normalize_token("ಸಿಗದಾರೆ") != ""
        assert _normalize_token("ಸಿಗದಾರೆ") == _normalize_token("sigadhare")
        assert _normalize_token("ನೀ") == _normalize_token("nee")
    finally:
        _indic_mode().reset(token)


def test_phonetic_fold_collapses_aspirates_and_long_vowels() -> None:
    from app.lyrics_reference_service import _phonetic_fold

    for left, right in [
        ("sigadhare", "sigadare"),
        ("naanu", "nanu"),
        ("bhoomi", "bumi"),
        ("kaadhal", "kadal"),
        ("thalli", "tali"),
    ]:
        assert _phonetic_fold(left) == right


def test_normalize_token_english_unchanged_outside_indic_mode() -> None:
    from app.lyrics_reference_service import _normalize_token

    assert _normalize_token("that") == "that"
    assert _normalize_token("sigadhare") == "sigadhare"
    assert _normalize_token("that") != _normalize_token("tat")


def test_align_reference_lyrics_rebuilds_from_synced_for_kannada_asr() -> None:
    kannada_words = [
        "ನೀ", "ಸಿಗದಾರೆ", "ನೀ", "ನಗದಿರೆ", "ಗಾಳಿ", "ಮಾತು",
        "ಮಳೆ", "ಹನಿ", "ಕನಸು", "ಕಣ್ಣು", "ಪ್ರೀತಿ", "ಜೀವನ",
    ]
    romanized_lines = [
        "nee sigadhare nee nagadire",
        "gaali maathu male hani",
        "kanasu kannu preethi jeevana",
        "nee sigadhare nee nagadire",
        "gaali maathu male hani",
        "kanasu kannu preethi jeevana",
    ]
    # Sarvam-style flat ~1s word timings, repeated to reach >= 20 words
    entries = []
    cursor = 5.0
    for _ in range(2):
        for w in kannada_words:
            entries.append((cursor, cursor + 1.0, w))
            cursor += 1.0
    payload = _payload(entries)
    synced = "\n".join(
        f"[{int(5 + i * 4) // 60:02d}:{int(5 + i * 4) % 60:02d}.00] {line}"
        for i, line in enumerate(romanized_lines)
    )
    reference = LyricsReference(
        track_name="Test Song",
        artist_name="Test Artist",
        plain_lyrics="\n".join(romanized_lines),
        duration_sec=40.0,
        score=0.95,
        synced_lyrics=synced,
    )
    result = align_reference_lyrics(payload, reference, duration_sec=40.0)
    texts = [word.text for word in result.words]
    assert any(t in {"sigadhare", "nagadire", "jeevana"} for t in texts), texts
    rebuilt = [w for w in result.words if w.id.startswith("lyrics-sync-rebuild")]
    assert rebuilt, [w.id for w in result.words][:5]


def test_snap_synced_line_start_moves_to_asr_when_lrc_early() -> None:
    from app.lyrics_reference_service import _snap_synced_line_start

    # ASR words for the line actually start at 10.8, LRC claims 10.0
    entries = [(10.8 + 0.4 * i, 10.8 + 0.4 * i + 0.35, t) for i, t in
               enumerate(["shadow", "valley", "death", "evaluate", "myself"])]
    asr_words = _span_words(entries)
    start, next_idx = _snap_synced_line_start(
        ["shadow", "valley", "death", "evaluate", "myself"],
        asr_words,
        expected_start_sec=10.0,
        expected_end_sec=13.5,
        start_word_idx=0,
    )
    assert abs(start - 10.8) < 1e-6
    assert next_idx == 5


def test_snap_synced_line_start_keeps_lrc_when_no_match() -> None:
    from app.lyrics_reference_service import _snap_synced_line_start

    entries = [(10.8 + 0.4 * i, 10.8 + 0.4 * i + 0.35, f"unrelated{i}") for i in range(5)]
    asr_words = _span_words(entries)
    start, next_idx = _snap_synced_line_start(
        ["shadow", "valley", "death", "evaluate", "myself"],
        asr_words,
        expected_start_sec=10.0,
        expected_end_sec=13.5,
        start_word_idx=0,
    )
    assert abs(start - 10.0) < 1e-6
    assert next_idx == 0


def test_snap_synced_line_start_ignores_tiny_and_huge_drift() -> None:
    from app.lyrics_reference_service import _snap_synced_line_start

    tokens = ["shadow", "valley", "death", "evaluate", "myself"]
    # Tiny drift (0.05s) — keep LRC
    entries = [(10.05 + 0.4 * i, 10.05 + 0.4 * i + 0.35, t) for i, t in enumerate(tokens)]
    start, _ = _snap_synced_line_start(
        tokens,
        _span_words(entries),
        expected_start_sec=10.0,
        expected_end_sec=13.5,
        start_word_idx=0,
    )
    assert abs(start - 10.0) < 1e-6


def test_parse_track_hints_strips_downloader_site_tags() -> None:
    for filename in (
        "vidssave.com Queen - We Will Rock You (Official Video) 360p.mp4",
        "y2mate.com - Queen - We Will Rock You_360p.mp4",
        "Queen - We Will Rock You (Official Video) [vidssave.com].mp4",
    ):
        assert parse_track_hints(filename) == (
            "Queen",
            "We Will Rock You",
            "Queen We Will Rock You",
        ), filename


def test_fetch_lyrics_reference_falls_back_to_track_only_query(monkeypatch) -> None:
    from urllib.parse import parse_qs, urlparse

    from app import lyrics_reference_service as service

    hit = {
        "trackName": "We Will Rock You",
        "artistName": "Queen",
        "duration": 134.0,
        "plainLyrics": " ".join(["buddy you're a boy make a big noise"] * 8),
        "syncedLyrics": "",
    }
    seen: list[dict[str, list[str]]] = []

    def fake_request_json(url: str, timeout_sec: float) -> object:
        params = parse_qs(urlparse(url).query)
        seen.append(params)
        return [hit] if set(params) == {"track_name"} else []

    monkeypatch.setattr(service, "_request_json", fake_request_json)
    reference = service.fetch_lyrics_reference("Queen - We Will Rock You.mp4", 134.5)

    assert reference is not None
    assert reference.artist_name == "Queen"
    assert {"track_name"} in [set(params) for params in seen]


def _we_will_rock_you_reference() -> LyricsReference:
    synced = "\n".join(
        [
            "[00:12.84] Buddy, you're a boy, make a big noise",
            "[00:15.58] Playing in the street, gonna be a big man someday",
            "[00:18.50] You've got mud on your face, you big disgrace",
            "[00:21.78] Kicking your can all over the place, singin'",
            "[00:24.98] We will, we will rock you",
            "[00:30.55] We will, we will rock you",
            "[00:36.54] Buddy, you're a young man, hard man",
            "[00:39.19] Shouting in the street, gonna take on the world someday",
        ]
    )
    plain = "\n".join(line.split("] ", 1)[1] for line in synced.splitlines())
    return LyricsReference(
        track_name="We Will Rock You",
        artist_name="Queen",
        plain_lyrics=plain,
        duration_sec=134.0,
        score=1.2,
        synced_lyrics=synced,
    )


def _we_will_rock_you_asr() -> TranscriptPayload:
    # Real Groq timings: the video runs ~5.4s behind the LRC, and ASR missed
    # the opening verse entirely.
    return _payload(
        [
            (30.00, 30.40, "We"), (30.42, 31.60, "will,"), (31.70, 31.94, "we"),
            (31.96, 32.70, "will"), (32.74, 33.30, "rock"), (33.36, 34.00, "you."),
            (35.98, 36.30, "We"), (36.32, 37.60, "will,"), (37.66, 37.92, "we"),
            (37.94, 38.50, "will"), (38.56, 39.30, "rock"), (39.34, 40.00, "you."),
            (41.98, 42.48, "Buddy,"), (42.50, 42.58, "you're"), (42.60, 42.74, "a"),
            (42.76, 42.98, "young"), (43.00, 43.46, "man,"), (43.48, 43.78, "hot"),
            (43.80, 44.10, "man,"), (44.12, 44.44, "shouting"), (44.46, 44.74, "in"),
            (44.76, 44.84, "the"), (44.86, 45.18, "street."), (45.20, 45.44, "Gonna"),
            (45.46, 45.82, "take"), (45.84, 46.04, "on"), (46.06, 46.30, "the"),
            (46.32, 46.68, "world"), (46.70, 47.20, "someday."),
        ]
    )


def test_synced_rebuild_does_not_drag_unheard_first_verse_onto_first_asr_word() -> None:
    result = align_reference_lyrics(
        _we_will_rock_you_asr(), _we_will_rock_you_reference(), duration_sec=134.467
    )

    first = result.words[0]
    assert first.text == "Buddy,"
    # LRC 12.84s + ~5.4s offset, not the first ASR word at 30.0s.
    assert 17.0 < first.start_sec < 20.0
    starts = [word.start_sec for word in result.words]
    assert starts == sorted(starts)


def test_synced_rebuild_uses_asr_word_timing_inside_heard_lines() -> None:
    result = align_reference_lyrics(
        _we_will_rock_you_asr(), _we_will_rock_you_reference(), duration_sec=134.467
    )

    chorus = [word for word in result.words if 29.95 <= word.start_sec < 34.5]
    assert [word.text for word in chorus] == ["We", "will,", "we", "will", "rock", "you"]
    # Sung rhythm from ASR, not a flat even spread across the line.
    assert [round(word.start_sec, 2) for word in chorus] == [30.0, 30.42, 31.7, 31.96, 32.74, 33.36]


def test_parse_track_hints_reads_song_from_indian_piped_titles() -> None:
    cases = {
        "Veezha Veera Lyrical (Tamil) | OM | Dhanush | Mammootty | Sai Pallavi | Sai Abhyankkar.mp4": "Veezha Veera",
        "Kaavaalaa - Video Song | Jailer | Superstar Rajinikanth | Tamannaah | Anirudh.mp4": "Kaavaalaa",
        "Naatu Naatu Full Video Song (Telugu) | RRR Songs | NTR, Ram Charan | M M Keeravaani.mp4": "Naatu Naatu",
        "Arabic Kuthu - Official Lyric Video | Beast | Thalapathy Vijay | Anirudh.mp4": "Arabic Kuthu",
    }
    for filename, track in cases.items():
        assert parse_track_hints(filename) == (None, track, track), filename


def test_lyrics_lookup_retries_transient_server_errors(monkeypatch) -> None:
    from urllib.error import HTTPError

    from app import lyrics_reference_service as service

    calls: list[int] = []

    class _Response:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self) -> bytes:
            return b"[]"

    def flaky_urlopen(request, timeout):
        calls.append(1)
        if len(calls) < 3:
            raise HTTPError(request.full_url, 503, "Service Unavailable", {}, None)
        return _Response()

    monkeypatch.setattr(service, "urlopen", flaky_urlopen)
    monkeypatch.setattr(service.time, "sleep", lambda _sec: None)

    assert service._request_json("https://lrclib.net/api/search?q=x", 5.0) == []
    assert len(calls) == 3


def test_sarvam_window_timing_does_not_shift_or_duplicate_synced_lines() -> None:
    """Sarvam stamps a whole ~25s request window, so its per-word times are
    spread guesses. Lines must land on the LRC stamps, not on those guesses,
    and the guessed copies must not survive next to the rebuilt lyrics."""
    vocab = [
        "pattaa", "katthi", "vetta", "ratham", "kattam", "suthu", "thatta",
        "thundu", "pori", "theri", "vedi", "idichida", "sooranda", "othaikku",
        "erangi", "nikkanum", "thottavan", "arandu", "motthama", "adangi",
        "asacha", "kaathu", "padaiye", "therandu", "veezha", "veera", "theeya",
        "eriyum", "ellaam", "veeranum", "seeranum", "sigaram", "kotti",
    ]
    # 26 distinct lines sung every 3.8s from 35s (after a 35s intro).
    lyric_lines = [
        (35.0 + 3.8 * i, " ".join(vocab[(i + k) % len(vocab)] + str(i) for k in range(5)))
        for i in range(26)
    ]
    synced = "\n".join(
        f"[{int(start // 60):02d}:{start % 60:05.2f}] {text}" for start, text in lyric_lines
    )
    reference = LyricsReference(
        track_name="Veezha Veera",
        artist_name="Sai Abhyankkar",
        plain_lyrics="\n".join(text for _start, text in lyric_lines),
        duration_sec=236.0,
        score=0.96,
        synced_lyrics=synced,
    )
    # Sarvam windows of 25s from 25s on: each window's lines are spread evenly
    # over the whole window, so lines read early or late, never on time.
    entries: list[tuple[float, float, str]] = []
    for window_start in range(25, 150, 25):
        window_lines = [
            text for start, text in lyric_lines if window_start <= start < window_start + 25
        ]
        tokens = " ".join(window_lines).split()
        if not tokens:
            continue
        step = 25.0 / len(tokens)
        entries += [
            (window_start + i * step, window_start + (i + 1) * step - 0.01, token)
            for i, token in enumerate(tokens)
        ]
    payload = TranscriptPayload(
        source="sarvam",
        language="ta",
        text=" ".join(text for _start, _end, text in entries),
        words=[
            TranscriptWordPayload(id=f"w{i}", text=text, start_sec=start, end_sec=end)
            for i, (start, end, text) in enumerate(entries)
        ],
        is_mock=False,
    )

    result = align_reference_lyrics(payload, reference, duration_sec=238.0)

    first_tokens = [text.split()[0] for _start, text in lyric_lines]
    placed = {word.text: word.start_sec for word in result.words if word.text in first_tokens}
    for (start, text), token in zip(lyric_lines, first_tokens):
        assert abs(placed[token] - start) < 0.05, (token, placed[token], start)
    assert sum(1 for word in result.words if word.text == first_tokens[0]) == 1


def _kannada_reference() -> LyricsReference:
    synced = "\n".join(
        [
            "[00:20.68] ಕಾಗದದ ದೋಣಿಯಲ್ಲಿ ನಾ ಕೂರುವಂತ ಹೊತ್ತಾಯಿತೇ",
            "[00:28.45] ಕಾಣಿಸದ ಹನಿಯೊಂದು ಕಣ್ಣಲ್ಲೇ ಕೂತು ಮುತ್ತಾಯಿತೇ",
            "[00:39.79] ಹಗುರಾದೀತೇನೋ ನನ್ನೆದೆಯ ಭಾರ",
            "[00:44.24] ಕಂಡಿತೇನೋ ತಂಪಾದ ತೀರ",
            "[00:51.09] ಸಿಕ್ಕೀತೆ ಮುಂದಿನ ದಾರಿ",
            "[00:54.77] ನನ್ನೆಲ್ಲ ಕಲ್ಪನೆ ಮೀರಿ",
        ]
    )
    return LyricsReference(
        track_name="Kaagadada Doniyalli",
        artist_name="Vasuki Vaibhav",
        plain_lyrics="\n".join(line.split("] ", 1)[1] for line in synced.splitlines()),
        duration_sec=265.0,
        score=1.09,
        synced_lyrics=synced,
    )


# Real Groq output for the song: same sounds, different word boundaries
# ("ನಾಕುರುವನ್ತ" for "ನಾ ಕೂರುವಂತ"), which word-by-word matching cannot pair.
_KANNADA_HEARD = (
    "ನಾಕುರುವನ್ತ ಹತ್ತಾಯಿತೆ ಕಾಣಿ ಜದ ಹನಿಯಂದು ಕಣ್ನಲ್ಲೆ ಕೂತು ಮುತ್ತಾಯಿತೆ ಹಗುರಾದಿ "
    "ತೇನು ನನ್ನೆ ದೇಯ ಭಾರ ಕಣ್ಡಿತೇನು ತಮ್ಪಾದ ತಿರಾ ಸಿಕ್ಕಿರ್ತೆ ಮುಂದಿನ ದಾರಿ ನನ್ನೆಲ್ಲ"
)


def test_language_from_lyrics_reads_the_script() -> None:
    from app.lyrics_reference_service import language_from_lyrics

    assert language_from_lyrics(_kannada_reference()) == "kn"
    assert language_from_lyrics(_we_will_rock_you_reference()) is None
    assert language_from_lyrics(None) is None


def test_letter_coverage_ignores_word_boundaries() -> None:
    from app.lyrics_reference_service import lyrics_letter_coverage

    lyrics = _kannada_reference().plain_lyrics
    assert lyrics_letter_coverage(_KANNADA_HEARD, lyrics) > 0.6
    assert lyrics_letter_coverage("totally different english words here", lyrics) < 0.2


def _kannada_payload() -> TranscriptPayload:
    tokens = _KANNADA_HEARD.split()
    return _payload([(23.8 + i * 1.5, 24.9 + i * 1.5, token) for i, token in enumerate(tokens)])


def test_lyrics_become_transcript_for_alignment_when_words_do_not_pair(monkeypatch) -> None:
    from app import forced_alignment_service
    from app.lyrics_reference_service import _lyrics_for_forced_alignment

    monkeypatch.setattr(forced_alignment_service, "forced_alignment_available", lambda: True)

    result = _lyrics_for_forced_alignment(
        _kannada_payload(), _kannada_reference(), duration_sec=265.9
    )

    assert result.source.endswith("_lyrics_ref")
    assert result.words[0].text == "ಕಾಗದದ"
    assert abs(result.words[0].start_sec - 20.68) < 0.01
    assert result.words[0].id == "lyrics-sync-rebuild-0-0"


def test_lyrics_not_used_without_alignment_or_for_another_song(monkeypatch) -> None:
    from app import forced_alignment_service
    from app.lyrics_reference_service import _lyrics_for_forced_alignment

    payload = _kannada_payload()
    monkeypatch.setattr(forced_alignment_service, "forced_alignment_available", lambda: False)
    assert _lyrics_for_forced_alignment(payload, _kannada_reference(), duration_sec=265.9) is payload

    monkeypatch.setattr(forced_alignment_service, "forced_alignment_available", lambda: True)
    other_song = _payload([(1.0 + i, 1.8 + i, w) for i, w in enumerate("totally different english words here".split())])
    assert _lyrics_for_forced_alignment(other_song, _kannada_reference(), duration_sec=265.9) is other_song


def test_failed_lyrics_lookup_is_not_cached(monkeypatch) -> None:
    from app import lyrics_reference_service as service

    calls: list[str] = []

    def flaky(filename, duration_sec):
        calls.append(filename)
        return None if len(calls) == 1 else _kannada_reference()

    monkeypatch.setattr(service, "_fetch_lyrics_reference_uncached", flaky)
    monkeypatch.setattr(service, "_REFERENCE_CACHE", {})

    assert service.fetch_lyrics_reference("song.mp4", 265.0) is None
    assert service.fetch_lyrics_reference("song.mp4", 265.0) is not None
    assert service.fetch_lyrics_reference("song.mp4", 265.0) is not None
    assert len(calls) == 2
