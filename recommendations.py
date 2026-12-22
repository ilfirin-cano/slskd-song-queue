"""Music recommendations from free sources: ListenBrainz, MusicBrainz and Deezer.

Last.fm made its read API Pro-only in December 2026, so recommendations are
built from public APIs that need no paid subscription:

* ListenBrainz: the user's listening history and top recordings, plus
  LB Radio playlists for artist and tag prompts.
* Deezer: similar artists and their popular tracks (no key required).
* MusicBrainz: artists by tag, used for tag discovery.
"""

import asyncio
import json
import os
import re
import tempfile
from typing import Literal
from urllib.parse import quote

import httpx
from fastapi import HTTPException
from pydantic import BaseModel, Field

from version import APP_VERSION

LISTENBRAINZ_URL = os.getenv("LISTENBRAINZ_URL", "https://api.listenbrainz.org").rstrip("/")
DEEZER_URL = os.getenv("DEEZER_URL", "https://api.deezer.com").rstrip("/")
MUSICBRAINZ_URL = os.getenv("MUSICBRAINZ_URL", "https://musicbrainz.org").rstrip("/")
RECOMMENDATION_SETTINGS_PATH = os.getenv(
    "RECOMMENDATION_SETTINGS_PATH", "/data/recommendation_settings.json"
)
USER_AGENT = f"slskd-song-queue/{APP_VERSION} ( https://github.com/ilfirin-cano/slskd-song-queue )"

# Periods offered in the UI, mapped to ListenBrainz statistics ranges.
PERIOD_TO_RANGE = {
    "week": "week",
    "month": "month",
    "quarter": "quarter",
    "half_yearly": "half_yearly",
    "year": "year",
    "all_time": "all_time",
}


class RecommendationAccount(BaseModel):
    listenbrainz_username: str = Field(min_length=1, max_length=100)
    listenbrainz_token: str | None = Field(default=None, max_length=200)


class RecommendationRequest(BaseModel):
    mode: Literal["history_mix", "artist_discovery", "tag_discovery"]
    artist: str | None = Field(default=None, max_length=200)
    tag: str | None = Field(default=None, max_length=100)
    history_basis: Literal["recent", "top"] = "top"
    period: Literal["week", "month", "quarter", "half_yearly", "year", "all_time"] = "quarter"
    count: int = Field(default=40, ge=5, le=100)


class SourceError(Exception):
    """A recommendation source failed; the message is safe to show the user."""


def normalize(value: str) -> str:
    value = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", str(value or "").lower())
    value = re.sub(r"[^a-z0-9а-яё]+", " ", value)
    return " ".join(value.split())


# --- stored account -------------------------------------------------------

def load_account(path: str = None) -> dict:
    path = path or RECOMMENDATION_SETTINGS_PATH
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, dict) and payload.get("listenbrainz_username"):
            return payload
    except (OSError, ValueError, TypeError):
        pass
    return {}


def save_account(account: dict, path: str = None):
    path = path or RECOMMENDATION_SETTINGS_PATH
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, mode=0o700, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(prefix=".recommendations-", suffix=".tmp", dir=directory)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(account, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
        os.chmod(path, 0o600)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


def clear_account(path: str = None):
    try:
        os.remove(path or RECOMMENDATION_SETTINGS_PATH)
    except FileNotFoundError:
        pass


ACCOUNT = load_account()


# --- HTTP helpers ---------------------------------------------------------

async def get_json(client: httpx.AsyncClient, url: str, *, source: str, params=None, headers=None):
    try:
        response = await client.get(url, params=params, headers=headers)
    except httpx.HTTPError as exc:
        raise SourceError(f"{source}: нет связи ({str(exc)[:150]})") from exc
    if response.status_code == 204:
        return None
    if response.status_code >= 400:
        detail = response.text.strip()[:200]
        try:
            payload = response.json()
            if isinstance(payload, dict):
                detail = str(payload.get("error") or payload.get("message") or detail)[:200]
        except ValueError:
            pass
        raise SourceError(f"{source} вернул HTTP {response.status_code}: {detail}")
    try:
        payload = response.json()
    except ValueError as exc:
        raise SourceError(f"{source}: ответ не в формате JSON") from exc
    # Deezer reports errors with HTTP 200 and an "error" object.
    if isinstance(payload, dict) and isinstance(payload.get("error"), dict):
        error = payload["error"]
        raise SourceError(f"{source}: {error.get('message') or error.get('type') or 'ошибка API'}")
    return payload


def listenbrainz_headers(account: dict) -> dict:
    token = (account or {}).get("listenbrainz_token")
    return {"Authorization": f"Token {token}"} if token else {}


# --- parsers (pure, unit-tested) -----------------------------------------

def parse_listens(payload) -> list[dict]:
    listens = ((payload or {}).get("payload") or {}).get("listens") or []
    tracks = []
    for listen in listens:
        meta = (listen or {}).get("track_metadata") or {}
        artist = str(meta.get("artist_name") or "").strip()
        title = str(meta.get("track_name") or "").strip()
        if artist and title:
            tracks.append({"artist": artist, "title": title, "count": 1})
    return tracks


def parse_top_recordings(payload) -> list[dict]:
    recordings = ((payload or {}).get("payload") or {}).get("recordings") or []
    tracks = []
    for recording in recordings:
        artist = str((recording or {}).get("artist_name") or "").strip()
        title = str((recording or {}).get("track_name") or "").strip()
        if artist and title:
            try:
                count = int(recording.get("listen_count") or 1)
            except (TypeError, ValueError):
                count = 1
            tracks.append({"artist": artist, "title": title, "count": count})
    return tracks


def parse_jspf_tracks(payload) -> list[dict]:
    """Extract tracks from an LB Radio response (a JSPF playlist)."""
    root = (payload or {}).get("payload") or payload or {}
    playlist = ((root.get("jspf") or {}).get("playlist")) or {}
    tracks = []
    for track in playlist.get("track") or []:
        artist = str((track or {}).get("creator") or "").strip()
        title = str((track or {}).get("title") or "").strip()
        if not artist or not title:
            continue
        identifier = track.get("identifier")
        if isinstance(identifier, list):
            identifier = identifier[0] if identifier else None
        url = identifier if isinstance(identifier, str) and identifier.startswith("http") else None
        tracks.append({
            "artist": artist,
            "title": title,
            "album": str(track.get("album") or "").strip(),
            "url": url,
        })
    return tracks


def parse_deezer_tracks(payload) -> list[dict]:
    tracks = []
    for raw in (payload or {}).get("data") or []:
        artist = str(((raw or {}).get("artist") or {}).get("name") or "").strip()
        title = str((raw or {}).get("title") or "").strip()
        if artist and title:
            tracks.append({
                "artist": artist,
                "title": title,
                "album": str((raw.get("album") or {}).get("title") or "").strip(),
                "url": raw.get("link"),
                "popularity": raw.get("rank") or 0,
            })
    return tracks


def pick_deezer_artist(payload, name: str):
    artists = [a for a in (payload or {}).get("data") or [] if isinstance(a, dict) and a.get("id")]
    if not artists:
        return None
    wanted = normalize(name)
    for artist in artists:
        if normalize(artist.get("name")) == wanted:
            return artist
    return artists[0]


def history_seeds(tracks: list[dict], artist_limit: int = 4):
    """Return (heard track keys, heard artist keys, most-listened artists)."""
    heard = set()
    artists = {}
    for track in tracks:
        heard.add((normalize(track["artist"]), normalize(track["title"])))
        key = normalize(track["artist"])
        entry = artists.setdefault(key, {"name": track["artist"], "count": 0})
        entry["count"] += int(track.get("count") or 1)
    top_artists = sorted(artists.values(), key=lambda item: item["count"], reverse=True)[:artist_limit]
    return heard, set(artists), top_artists


# --- aggregation ----------------------------------------------------------

def add_candidate(bucket: dict, track: dict, *, source: str, weight: float = 1.0):
    key = (normalize(track["artist"]), normalize(track["title"]))
    if not all(key):
        return
    entry = bucket.setdefault(key, {
        "kind": "track",
        "artist": track["artist"],
        "title": track["title"],
        "album": track.get("album") or "",
        "url": track.get("url"),
        "score": 0.0,
        "support": 0,
        "reasons": [],
    })
    if not entry.get("url") and track.get("url"):
        entry["url"] = track["url"]
    if not entry.get("album") and track.get("album"):
        entry["album"] = track["album"]
    entry["score"] += max(0.05, weight)
    if source not in entry["reasons"]:
        entry["reasons"].append(source)
        entry["support"] += 1


def finalize(bucket: dict, count: int, *, exclude_tracks=frozenset(), exclude_artists=frozenset()):
    entries = [
        entry for key, entry in bucket.items()
        if key not in exclude_tracks and key[0] not in exclude_artists
    ]
    entries.sort(key=lambda item: (item["support"], item["score"]), reverse=True)
    # Keep the list varied: at most three tracks per artist.
    per_artist = {}
    results = []
    for entry in entries:
        artist_key = normalize(entry["artist"])
        if per_artist.get(artist_key, 0) >= 3:
            continue
        per_artist[artist_key] = per_artist.get(artist_key, 0) + 1
        item = {k: v for k, v in entry.items() if k not in {"score", "reasons"}}
        item["rank"] = len(results) + 1
        item["recommendation_score"] = round(entry["score"], 3)
        item["recommendation_reason"] = " • ".join(entry["reasons"][:3])
        results.append(item)
        if len(results) >= count:
            break
    return results


# --- source calls ---------------------------------------------------------

class Sources:
    def __init__(self, client: httpx.AsyncClient, account: dict):
        self.client = client
        self.account = account or {}
        self.warnings: list[str] = []
        self._deezer_ids: dict[str, dict | None] = {}

    def warn(self, message: str):
        if message not in self.warnings:
            self.warnings.append(message)

    async def listenbrainz_history(self, username: str, basis: str, period: str):
        user = quote(username, safe="")
        headers = listenbrainz_headers(self.account)
        if basis == "recent":
            payload = await get_json(
                self.client, f"{LISTENBRAINZ_URL}/1/user/{user}/listens",
                source="ListenBrainz", params={"count": 100}, headers=headers,
            )
            return parse_listens(payload)
        payload = await get_json(
            self.client, f"{LISTENBRAINZ_URL}/1/stats/user/{user}/recordings",
            source="ListenBrainz",
            params={"range": PERIOD_TO_RANGE.get(period, "quarter"), "count": 100},
            headers=headers,
        )
        if payload is None:
            self.warn("ListenBrainz ещё не посчитал статистику за этот период. Попробуйте «Последние прослушивания».")
        return parse_top_recordings(payload)

    async def lb_radio(self, prompt: str) -> list[dict]:
        try:
            payload = await get_json(
                self.client, f"{LISTENBRAINZ_URL}/1/explore/lb-radio",
                source="ListenBrainz Radio",
                params={"prompt": prompt, "mode": "easy"},
                headers=listenbrainz_headers(self.account),
            )
        except SourceError as exc:
            self.warn(str(exc))
            return []
        return parse_jspf_tracks(payload)

    async def deezer_artist(self, name: str):
        key = normalize(name)
        if key in self._deezer_ids:
            return self._deezer_ids[key]
        payload = await get_json(
            self.client, f"{DEEZER_URL}/search/artist",
            source="Deezer", params={"q": name, "limit": 5},
        )
        artist = pick_deezer_artist(payload, name)
        self._deezer_ids[key] = artist
        return artist

    async def deezer_related(self, artist_id, limit: int):
        payload = await get_json(
            self.client, f"{DEEZER_URL}/artist/{int(artist_id)}/related",
            source="Deezer", params={"limit": limit},
        )
        return [a for a in (payload or {}).get("data") or [] if isinstance(a, dict) and a.get("id")]

    async def deezer_top(self, artist_id, limit: int):
        payload = await get_json(
            self.client, f"{DEEZER_URL}/artist/{int(artist_id)}/top",
            source="Deezer", params={"limit": limit},
        )
        await asyncio.sleep(0.1)  # Deezer allows ~50 requests per 5 seconds.
        return parse_deezer_tracks(payload)

    async def musicbrainz_tag_artists(self, tag: str, limit: int):
        query = 'tag:"' + tag.replace('"', " ") + '"'
        payload = await get_json(
            self.client, f"{MUSICBRAINZ_URL}/ws/2/artist",
            source="MusicBrainz", params={"query": query, "fmt": "json", "limit": limit},
        )
        names = []
        for artist in (payload or {}).get("artists") or []:
            name = str((artist or {}).get("name") or "").strip()
            if name and normalize(name) not in {normalize(n) for n in names}:
                names.append(name)
        return names

    async def similar_artist_tracks(self, bucket, seed_name: str, *, related_limit=6, top_limit=4,
                                    weight=1.0, source=None):
        try:
            seed = await self.deezer_artist(seed_name)
            if not seed:
                self.warn(f"Deezer не нашёл исполнителя «{seed_name}».")
                return
            related = await self.deezer_related(seed["id"], related_limit)
            for position, artist in enumerate(related):
                artist_weight = weight * (1.0 - position / (2 * max(1, len(related))))
                for track in await self.deezer_top(artist["id"], top_limit):
                    add_candidate(
                        bucket, track,
                        source=source or f"Похож на {seed.get('name') or seed_name}",
                        weight=artist_weight,
                    )
        except SourceError as exc:
            self.warn(str(exc))

    async def artist_top_tracks(self, bucket, name: str, *, limit=4, weight=1.0, source=""):
        try:
            artist = await self.deezer_artist(name)
            if artist:
                for track in await self.deezer_top(artist["id"], limit):
                    add_candidate(bucket, track, source=source, weight=weight)
        except SourceError as exc:
            self.warn(str(exc))


async def build_recommendations(request: RecommendationRequest, account: dict, client: httpx.AsyncClient):
    sources = Sources(client, account)
    bucket = {}
    exclude_tracks = set()
    exclude_artists = set()

    if request.mode == "history_mix":
        username = (account or {}).get("listenbrainz_username")
        if not username:
            raise HTTPException(status_code=401, detail="Укажите имя пользователя ListenBrainz.")
        label = f"По прослушиваниям {username}"
        try:
            history = await sources.listenbrainz_history(username, request.history_basis, request.period)
        except SourceError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        if not history:
            return {
                "mode": request.mode, "label": label, "kind": "track", "count": 0, "items": [],
                "warnings": sources.warnings or [
                    "В ListenBrainz нет прослушиваний для этого режима. Проверьте, что плеер отправляет туда скробблы."
                ],
            }
        exclude_tracks, _, top_artists = history_seeds(history)
        for seed in top_artists:
            await sources.similar_artist_tracks(
                bucket, seed["name"], related_limit=6, top_limit=3,
                source=f"Похож на {seed['name']}, которого вы слушаете",
            )
        for seed in top_artists[:2]:
            for track in await sources.lb_radio(f"artist:({seed['name']})"):
                add_candidate(bucket, track, source=f"Радио ListenBrainz: {seed['name']}", weight=0.8)

    elif request.mode == "artist_discovery":
        artist = (request.artist or "").strip()
        if not artist:
            raise HTTPException(status_code=422, detail="Укажите исполнителя.")
        label = f"Похожие на {artist}"
        await sources.similar_artist_tracks(
            bucket, artist,
            related_limit=min(12, max(5, request.count // 3)), top_limit=4,
        )
        for track in await sources.lb_radio(f"artist:({artist})"):
            add_candidate(bucket, track, source=f"Радио ListenBrainz: {artist}", weight=0.8)
        exclude_artists = {normalize(artist)}

    else:  # tag_discovery
        tag = (request.tag or "").strip()
        if not tag:
            raise HTTPException(status_code=422, detail="Укажите жанр или тег.")
        label = f"По тегу {tag}"
        for track in await sources.lb_radio(f"tag:({tag})"):
            add_candidate(bucket, track, source=f"Радио ListenBrainz по тегу {tag}", weight=1.0)
        try:
            artists = await sources.musicbrainz_tag_artists(tag, limit=10)
        except SourceError as exc:
            sources.warn(str(exc))
            artists = []
        for position, name in enumerate(artists[:8]):
            await sources.artist_top_tracks(
                bucket, name, limit=4, weight=1.0 - position * 0.05,
                source=f"Тег {tag} в MusicBrainz",
            )

    results = finalize(bucket, request.count, exclude_tracks=exclude_tracks, exclude_artists=exclude_artists)
    if not results and sources.warnings:
        raise HTTPException(status_code=502, detail="; ".join(sources.warnings))
    return {
        "mode": request.mode,
        "label": label,
        "kind": "track",
        "count": len(results),
        "items": results,
        "warnings": sources.warnings,
    }


def http_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(headers={"User-Agent": USER_AGENT}, timeout=25, follow_redirects=True)
