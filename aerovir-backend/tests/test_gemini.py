import json
import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.services import gemini_service as gs


class _Resp:
    def __init__(self, text):
        self.text = text
        self.candidates = []


class _FakeModels:
    def __init__(self, text):
        self._text = text

    def generate_content(self, **kwargs):
        return _Resp(self._text)


class _FakeClient:
    def __init__(self, text):
        self.models = _FakeModels(text)


GOOD = json.dumps({
    "location": "Patiala, Punjab", "observed_at": "2026-12-03 10:00", "reported_aqi": 180,
    "pollutants": {"pm25": 95.2, "pm10": 160, "no": None, "no2": 40, "so2": "n/a",
                   "co": 1.2, "o3": -5, "nh3": None, "benzene": None},
})


def test_parses_and_cleans_values():
    out = gs.fetch_live_aqi("Patiala", client=_FakeClient("```json\n" + GOOD + "\n```"))
    assert out["pollutants"]["pm25"] == 95.2
    assert out["pollutants"]["so2"] is None      # non-numeric dropped
    assert out["pollutants"]["o3"] is None       # negative dropped
    assert "benzene" in out["missing_pollutants"]
    assert out["source"] == "gemini_google_search"
    assert out["computed_aqi"] is not None


def test_no_json_raises():
    with pytest.raises(gs.GeminiParseError):
        gs.fetch_live_aqi("X", client=_FakeClient("sorry, cannot help"))


def test_all_null_raises():
    empty = json.dumps({"pollutants": {p: None for p in gs.POLLUTANTS}, "reported_aqi": None})
    with pytest.raises(gs.GeminiParseError):
        gs.fetch_live_aqi("X", client=_FakeClient(empty))


def test_needs_location_or_coords():
    with pytest.raises(ValueError):
        gs.fetch_live_aqi(None, None, None, client=_FakeClient(GOOD))


def test_endpoint_without_key_returns_503(monkeypatch):
    monkeypatch.setattr(gs.settings, "GEMINI_API_KEY", "")
    r = TestClient(app).post("/api/v1/gemini/aqi", json={"location": "Patiala"})
    assert r.status_code == 503
    assert "GEMINI_API_KEY" in r.json()["detail"]


def test_endpoint_validation():
    r = TestClient(app).post("/api/v1/gemini/aqi", json={})
    assert r.status_code == 422
