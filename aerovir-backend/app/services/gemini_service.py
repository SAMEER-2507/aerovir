"""
Gemini + Google Search grounding: fetches the latest reported air-quality
readings for a location from the web.

This is NOT a model prediction. Values are whatever public sources report
(CPCB, SAFAR, AQI.in, IQAir, etc.). Anything Gemini cannot find stays null —
we never fill gaps with guesses.

The trained-model pipeline (prediction_service.py) is untouched.
"""
import json
import math
import re

from app.config import settings
from app.services.aqi_service import calculate_aqi
from app.utils.logging import get_logger

logger = get_logger(__name__)

POLLUTANTS = ["pm25", "pm10", "no", "no2", "so2", "co", "o3", "nh3", "benzene"]

PROMPT_TEMPLATE = """Find the most recent REAL air-quality readings for: {place}.
Use current data from official or reputable sources (e.g. CPCB / state pollution
control board, SAFAR, IQAir, AQI.in, OpenAQ).

Reply with ONLY one JSON object, no markdown, no commentary, in exactly this shape:
{{
  "location": "<resolved place name>",
  "observed_at": "<timestamp or date the reading refers to, or null>",
  "reported_aqi": <number or null>,
  "pollutants": {{
    "pm25": <ug/m3 or null>, "pm10": <ug/m3 or null>, "no": <ug/m3 or null>,
    "no2": <ug/m3 or null>, "so2": <ug/m3 or null>, "co": <mg/m3 or null>,
    "o3": <ug/m3 or null>, "nh3": <ug/m3 or null>, "benzene": <ug/m3 or null>
  }}
}}
Rules: units are ug/m3 except CO in mg/m3. If a value is not published for this
place, use null. Do NOT estimate, interpolate or invent any number."""


class GeminiUnavailable(Exception):
    """Key missing / SDK missing / upstream call failed."""


class GeminiParseError(Exception):
    """Gemini answered but not with usable JSON."""


def _clean_number(v):
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f) or f < 0:
        return None
    return round(f, 3)


def _extract_json(text: str) -> dict:
    if not text:
        raise GeminiParseError("empty response from Gemini")
    fenced = re.sub(r"```(?:json)?", "", text).strip()
    start, end = fenced.find("{"), fenced.rfind("}")
    if start == -1 or end <= start:
        raise GeminiParseError("no JSON object found in Gemini response")
    try:
        return json.loads(fenced[start : end + 1])
    except json.JSONDecodeError:
        raise GeminiParseError("Gemini returned malformed JSON")


def _sources(response) -> list[dict]:
    out, seen = [], set()
    try:
        meta = response.candidates[0].grounding_metadata
        for chunk in (meta.grounding_chunks or []):
            web = getattr(chunk, "web", None)
            uri = getattr(web, "uri", None)
            if uri and uri not in seen:
                seen.add(uri)
                out.append({"title": getattr(web, "title", None) or uri, "url": uri})
    except (AttributeError, IndexError, TypeError):
        pass
    return out


def _build_client():
    if not settings.GEMINI_API_KEY:
        raise GeminiUnavailable("GEMINI_API_KEY is not configured on the server")
    try:
        from google import genai
    except ImportError:
        raise GeminiUnavailable("google-genai package is not installed")
    return genai.Client(api_key=settings.GEMINI_API_KEY)


def fetch_live_aqi(location: str | None = None, lat: float | None = None,
                   lon: float | None = None, client=None) -> dict:
    if not location and (lat is None or lon is None):
        raise ValueError("provide a location name or both lat and lon")

    place = location if location else f"coordinates {lat:.4f}, {lon:.4f}"
    if location and lat is not None and lon is not None:
        place = f"{location} (coordinates {lat:.4f}, {lon:.4f})"

    client = client or _build_client()

    try:
        from google.genai import types
        config = types.GenerateContentConfig(
            tools=[types.Tool(google_search=types.GoogleSearch())],
            temperature=0,
        )
        response = client.models.generate_content(
            model=settings.GEMINI_MODEL,
            contents=PROMPT_TEMPLATE.format(place=place),
            config=config,
        )
    except GeminiUnavailable:
        raise
    except Exception as e:  # network/auth/quota — keep details in logs only
        logger.error(f"gemini call failed: {type(e).__name__}: {e}")
        raise GeminiUnavailable("Gemini request failed")

    data = _extract_json(getattr(response, "text", "") or "")

    raw = data.get("pollutants") or {}
    pollutants = {p: _clean_number(raw.get(p)) for p in POLLUTANTS}
    found = [p for p, v in pollutants.items() if v is not None]
    if not found and _clean_number(data.get("reported_aqi")) is None:
        raise GeminiParseError("no air-quality values found for this location")

    # Same AQI module as the trained-model path; only uses pollutants present.
    computed_aqi, category = calculate_aqi(pollutants)

    return {
        "source": "gemini_google_search",
        "location": data.get("location") or location or place,
        "observed_at": data.get("observed_at"),
        "pollutants": pollutants,
        "missing_pollutants": [p for p in POLLUTANTS if pollutants[p] is None],
        "reported_aqi": _clean_number(data.get("reported_aqi")),
        "computed_aqi": computed_aqi if found else None,
        "aqi_category": category if found else None,
        "sources": _sources(response),
    }
