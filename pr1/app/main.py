"""Веб-сторінка і JSON-ендпоінт застосунку."""

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from . import weather

app = FastAPI(title="Погода — ПР1")

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"
WEATHER_ERROR_STATUS = {
    "invalid_city": 400,
    "city_not_found": 404,
    "request_rejected": 502,
    "invalid_response": 502,
    "unavailable": 503,
    "timeout": 504,
}


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    """Віддати сторінку з формою вводу міста."""
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/weather")
def api_weather(city: str = "") -> dict[str, str | float | None]:
    """Повернути поточну погоду в місті у форматі JSON."""
    try:
        return weather.get_current_weather(city)
    except weather.WeatherError as exc:
        raise HTTPException(
            status_code=WEATHER_ERROR_STATUS[exc.code],
            detail=str(exc),
        ) from exc
