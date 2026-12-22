import asyncio

import httpx
import pytest
from fastapi import HTTPException

import recommendations as rec


def deezer_artist(artist_id, name):
    return {"id": artist_id, "name": name}


def deezer_track(artist, title):
    return {"title": title, "artist": {"name": artist}, "album": {"title": "LP"},
            "link": f"https://www.deezer.com/track/{abs(hash(title)) % 1000}"}


def fake_transport(routes, seen=None):
    def handler(request: httpx.Request):
        if seen is not None:
            seen.append(request)
        key = request.url.host + request.url.path
        if key not in routes:
            return httpx.Response(404, json={"error": "not found"})
        value = routes[key]
        value = value(request) if callable(value) else value
        if isinstance(value, httpx.Response):
            return value
        return httpx.Response(200, json=value)
    return httpx.MockTransport(handler)


def run(request, account, routes, seen=None):
    async def go():
        async with httpx.AsyncClient(transport=fake_transport(routes, seen)) as client:
            return await rec.build_recommendations(request, account, client)
    return asyncio.run(go())


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    async def instant(_):
        return None
    monkeypatch.setattr(rec.asyncio, "sleep", instant)


def test_parse_jspf_handles_identifier_list():
    payload = {"payload": {"jspf": {"playlist": {"track": [
        {"title": "Angel", "creator": "Massive Attack",
         "identifier": ["https://musicbrainz.org/recording/abc"]},
        {"title": "", "creator": "Nobody"},
    ]}}}}
    assert rec.parse_jspf_tracks(payload) == [{
        "artist": "Massive Attack", "title": "Angel", "album": "",
        "url": "https://musicbrainz.org/recording/abc",
    }]


def test_artist_discovery_uses_deezer_related_and_excludes_seed():
    routes = {
        "api.deezer.com/search/artist": {"data": [deezer_artist(1, "Massive Attack")]},
        "api.deezer.com/artist/1/related": {"data": [deezer_artist(2, "Portishead"), deezer_artist(3, "Tricky")]},
        "api.deezer.com/artist/2/top": {"data": [deezer_track("Portishead", "Roads")]},
        "api.deezer.com/artist/3/top": {"data": [deezer_track("Tricky", "Overcome")]},
        "api.listenbrainz.org/1/explore/lb-radio": {"payload": {"jspf": {"playlist": {"track": [
            {"title": "Teardrop", "creator": "Massive Attack"},
            {"title": "Roads", "creator": "Portishead"},
        ]}}}},
    }
    request = rec.RecommendationRequest(mode="artist_discovery", artist="Massive Attack", count=10)
    result = run(request, {}, routes)
    titles = [item["title"] for item in result["items"]]
    assert titles[0] == "Roads"  # two sources agree
    assert "Teardrop" not in titles  # the seed artist's own tracks are skipped
    assert result["items"][0]["support"] == 2
    assert result["items"][0]["url"].startswith("https://www.deezer.com/")


def test_history_mix_skips_heard_tracks_and_sends_token():
    seen = []
    routes = {
        "api.listenbrainz.org/1/stats/user/me/recordings": {"payload": {"recordings": [
            {"artist_name": "Portishead", "track_name": "Roads", "listen_count": 9},
        ]}},
        "api.deezer.com/search/artist": {"data": [deezer_artist(2, "Portishead")]},
        "api.deezer.com/artist/2/related": {"data": [deezer_artist(3, "Beth Gibbons")]},
        "api.deezer.com/artist/3/top": {"data": [deezer_track("Beth Gibbons", "Mysteries"),
                                                 deezer_track("Portishead", "Roads")]},
        "api.listenbrainz.org/1/explore/lb-radio": httpx.Response(401, json={"error": "auth"}),
    }
    request = rec.RecommendationRequest(mode="history_mix", history_basis="top", period="quarter")
    result = run(request, {"listenbrainz_username": "me", "listenbrainz_token": "tok"}, routes, seen)
    assert [item["title"] for item in result["items"]] == ["Mysteries"]
    assert any("ListenBrainz Radio" in w for w in result["warnings"])
    stats = next(r for r in seen if r.url.path.endswith("/recordings"))
    assert stats.headers["Authorization"] == "Token tok"
    assert stats.url.params["range"] == "quarter"


def test_history_mix_needs_username():
    with pytest.raises(HTTPException) as info:
        run(rec.RecommendationRequest(mode="history_mix"), {}, {})
    assert info.value.status_code == 401


def test_history_mix_with_no_stats_returns_hint():
    routes = {"api.listenbrainz.org/1/stats/user/me/recordings": httpx.Response(204)}
    result = run(rec.RecommendationRequest(mode="history_mix"), {"listenbrainz_username": "me"}, routes)
    assert result["count"] == 0
    assert result["warnings"]


def test_tag_discovery_combines_radio_and_musicbrainz():
    routes = {
        "api.listenbrainz.org/1/explore/lb-radio": {"payload": {"jspf": {"playlist": {"track": [
            {"title": "Glory Box", "creator": "Portishead"},
        ]}}}},
        "musicbrainz.org/ws/2/artist": {"artists": [{"name": "Tricky"}]},
        "api.deezer.com/search/artist": {"data": [deezer_artist(3, "Tricky")]},
        "api.deezer.com/artist/3/top": {"data": [deezer_track("Tricky", "Hell Is Round the Corner")]},
    }
    result = run(rec.RecommendationRequest(mode="tag_discovery", tag="trip hop"), {}, routes)
    assert {item["artist"] for item in result["items"]} == {"Portishead", "Tricky"}


def test_all_sources_failing_raises_502():
    routes = {"api.listenbrainz.org/1/explore/lb-radio": httpx.Response(500, text="boom")}
    with pytest.raises(HTTPException) as info:
        run(rec.RecommendationRequest(mode="tag_discovery", tag="x"), {}, routes)
    assert info.value.status_code == 502


def test_deezer_error_object_is_reported():
    routes = {"api.deezer.com/search/artist": {"error": {"type": "Exception", "message": "Quota limit exceeded", "code": 4}}}
    with pytest.raises(HTTPException) as info:
        run(rec.RecommendationRequest(mode="artist_discovery", artist="X"), {}, routes)
    assert "Quota" in info.value.detail
