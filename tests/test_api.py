from fastapi.testclient import TestClient

import app
import recommendations


def test_health_reports_version():
    client = TestClient(app.app)
    body = client.get("/health").json()
    assert body["version"] == app.APP_VERSION


def test_access_token_required_when_configured(monkeypatch):
    monkeypatch.setattr(app, "ACCESS_TOKEN", "secret")
    client = TestClient(app.app)
    assert client.get("/health").status_code == 200
    assert client.get("/settings").status_code == 401
    assert client.get("/settings", headers={"X-Access-Token": "secret"}).status_code == 200


def test_validation_error_for_too_many_songs():
    client = TestClient(app.app)
    songs = [{"artist": "a", "title": str(i)} for i in range(101)]
    response = client.post("/songs", json={"songs": songs})
    assert response.status_code == 422
    assert isinstance(response.json()["detail"], list)


def test_current_batch_without_batches(monkeypatch):
    monkeypatch.setattr(app, "BATCHES", {})
    monkeypatch.setattr(app, "CURRENT_BATCH_ID", None)
    assert TestClient(app.app).get("/batches/current").json() == {"batch_id": None}


def test_recommendation_account_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(recommendations, "RECOMMENDATION_SETTINGS_PATH", str(tmp_path / "rec.json"))
    monkeypatch.setattr(recommendations, "ACCOUNT", {})
    client = TestClient(app.app)
    saved = client.put("/recommendations/account", json={"listenbrainz_username": "me", "listenbrainz_token": "t"})
    assert saved.json() == {"connected": True, "listenbrainz_username": "me", "has_token": True}
    # Re-saving only the name keeps the token.
    client.put("/recommendations/account", json={"listenbrainz_username": "me"})
    assert recommendations.load_account(str(tmp_path / "rec.json"))["listenbrainz_token"] == "t"
    client.delete("/recommendations/account")
    assert client.get("/recommendations/account").json()["connected"] is False
