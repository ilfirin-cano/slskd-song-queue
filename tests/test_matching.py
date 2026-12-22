import time

import app
from app import Song, deep_search_queries, extract_audio_candidates, match_score, normalize, rank_candidates


def candidate(score, fmt, bitrate=0):
    return {
        "score": score,
        "format": fmt,
        "format_priority": {"MP3": 2, "FLAC": 1}[fmt],
        "bitrate": bitrate,
    }


def test_normalize_drops_brackets_and_punctuation():
    assert normalize("Teardrop (Remastered 2019) [Live]!") == "teardrop"
    assert normalize("Кино — Группа крови") == "кино группа крови"


def test_folder_name_counts_for_artist():
    song = Song(artist="Massive Attack", title="Teardrop")
    in_folder = match_score(song, "Music\\Massive Attack - Mezzanine\\01 - Teardrop.mp3")
    no_artist = match_score(song, "Music\\Various\\01 - Teardrop.mp3")
    assert in_folder > no_artist
    assert in_folder >= app.MIN_MATCH_SCORE


def test_title_must_be_in_file_name_not_folder():
    song = Song(artist="Massive Attack", title="Teardrop")
    wrong_track = match_score(song, "Massive Attack - Teardrop (Single)/02 - Euro Zero Zero.mp3")
    right_track = match_score(song, "Massive Attack - Teardrop (Single)/01 - Teardrop.mp3")
    assert right_track > wrong_track


def test_mp3_wins_only_near_ties():
    close = rank_candidates([candidate(0.90, "FLAC"), candidate(0.88, "MP3")])
    assert close[0]["format"] == "MP3"
    far = rank_candidates([candidate(0.95, "FLAC"), candidate(0.60, "MP3")])
    assert far[0]["format"] == "FLAC"


def test_extract_candidates_filters_formats_and_threshold():
    song = Song(artist="Daft Punk", title="Giorgio by Moroder")
    payload = [{
        "username": "peer1",
        "files": [
            {"filename": "Daft Punk/RAM/03 Giorgio by Moroder.flac", "size": 10, "bitRate": 0},
            {"filename": "Daft Punk/RAM/03 Giorgio by Moroder.m4a", "size": 10},
            {"filename": "Other/Something else.mp3", "size": 10},
        ],
    }]
    found = extract_audio_candidates(song, payload, app.MIN_MATCH_SCORE)
    assert [c["format"] for c in found] == ["FLAC"]


def test_deep_search_queries_strip_feat_and_brackets():
    song = Song(artist="Artist", title="Track (Radio Edit) feat. Someone")
    assert deep_search_queries(song) == ["Artist Track", "Track"]


def test_prune_batches_keeps_recent_and_limits_history(monkeypatch):
    now = time.time()
    monkeypatch.setattr(app, "BATCHES", {})
    monkeypatch.setattr(app, "CURRENT_BATCH_ID", "running")
    monkeypatch.setattr(app, "BATCH_HISTORY_LIMIT", 2)
    app.BATCHES["running"] = {"finished": False, "finished_at": None}
    app.BATCHES["old"] = {"finished": True, "finished_at": now - 2 * 86400}
    for index in range(3):
        app.BATCHES[f"new{index}"] = {"finished": True, "finished_at": now - index}
    app.prune_batches(now)
    assert set(app.BATCHES) == {"running", "new0", "new1"}
