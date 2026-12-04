from fastapi import APIRouter, HTTPException
from app.schemas.prediction import LiveAQIRequest, LiveAQIResponse
from app.services.gemini_service import fetch_live_aqi, GeminiUnavailable, GeminiParseError
from app.utils.logging import get_logger

router = APIRouter()
logger = get_logger(__name__)


@router.post("/gemini/aqi", response_model=LiveAQIResponse)
def gemini_aqi(req: LiveAQIRequest):
    try:
        return fetch_live_aqi(req.location, req.lat, req.lon)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except GeminiUnavailable as e:
        logger.warning(f"gemini unavailable: {e}")
        raise HTTPException(status_code=503, detail=str(e))
    except GeminiParseError as e:
        logger.warning(f"gemini parse problem: {e}")
        raise HTTPException(status_code=502, detail=f"could not read live data: {e}")
