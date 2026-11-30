"""Геокодування й поточна погода з Open-Meteo."""

from dataclasses import dataclass
import logging
from sys import float_info

import requests

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
TIMEOUT_SECONDS = 5
TEMPERATURE_FIELD = "temperature_2m"
WIND_FIELD = "wind_speed_10m"

logger = logging.getLogger(__name__)


class WeatherError(Exception):
    """Очікуваний збій із кодом і повідомленням для користувача."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class InvalidWeatherResponse(WeatherError):
    """Сервіс повернув дані, які застосунок не може використати."""

    def __init__(self) -> None:
        super().__init__("invalid_response", "Сервіс погоди повернув дані в неочікуваному форматі.")


@dataclass(frozen=True)
class City:
    name: str
    latitude: float
    longitude: float
    country: str | None


def _get_json(url: str, params: dict[str, str | int | float]) -> dict:
    try:
        response = requests.get(url, params=params, timeout=TIMEOUT_SECONDS)
    except requests.Timeout as exc:
        raise WeatherError("timeout", "Сервіс погоди відповідає надто довго. Спробуйте ще раз.") from exc
    except requests.RequestException as exc:
        raise WeatherError("unavailable", "Сервіс погоди недоступний. Спробуйте пізніше.") from exc

    status = response.status_code
    if not 200 <= status < 300:
        logger.warning("Open-Meteo: %s повернув HTTP %s", url, status)
        if status == 429 or 500 <= status < 600:
            raise WeatherError("unavailable", "Сервіс погоди тимчасово недоступний. Спробуйте пізніше.")
        if 400 <= status < 500:
            raise WeatherError("request_rejected", "Сервіс погоди відхилив запит застосунку.")
        raise InvalidWeatherResponse()

    try:
        payload = _read_object(response.json())
    except ValueError as exc:
        raise InvalidWeatherResponse() from exc
    if payload.get("error") is True:
        raise InvalidWeatherResponse()
    return payload


def _read_object(value: object) -> dict:
    if not isinstance(value, dict):
        raise InvalidWeatherResponse()
    return value


def _read_number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidWeatherResponse()
    if not -float_info.max <= value <= float_info.max:
        raise InvalidWeatherResponse()
    return float(value)


def _read_text(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InvalidWeatherResponse()
    return value


def find_city(name: str) -> City:
    """Повернути перший збіг Open-Meteo та його координати."""
    name = name.strip()
    if not name:
        raise WeatherError("invalid_city", "Введіть назву міста.")

    data = _get_json(GEOCODING_URL, {"name": name, "count": 1, "language": "uk"})
    results = data.get("results", [])
    if not isinstance(results, list):
        raise InvalidWeatherResponse()
    if not results:
        raise WeatherError("city_not_found", f"Місто «{name}» не знайдено. Перевірте назву.")

    match = _read_object(results[0])
    latitude = _read_number(match.get("latitude"))
    longitude = _read_number(match.get("longitude"))
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise InvalidWeatherResponse()
    country = match.get("country")
    return City(
        name=_read_text(match.get("name")),
        latitude=latitude,
        longitude=longitude,
        country=_read_text(country) if country is not None else None,
    )


def get_current_weather(city: str) -> dict[str, str | float | None]:
    """Знайти місто й повернути показники погоди з одиницями."""
    location = find_city(city)
    forecast = _get_json(
        FORECAST_URL,
        {
            "latitude": location.latitude,
            "longitude": location.longitude,
            "current": f"{TEMPERATURE_FIELD},{WIND_FIELD}",
            "temperature_unit": "celsius",
            "wind_speed_unit": "kmh",
        },
    )
    current = _read_object(forecast.get("current"))
    units = _read_object(forecast.get("current_units"))
    return {
        "city": location.name,
        "country": location.country,
        "temperature": _read_number(current.get(TEMPERATURE_FIELD)),
        "temperature_unit": _read_text(units.get(TEMPERATURE_FIELD)),
        "wind_speed": _read_number(current.get(WIND_FIELD)),
        "wind_speed_unit": _read_text(units.get(WIND_FIELD)),
    }
