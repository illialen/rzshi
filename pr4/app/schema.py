"""Схема картки звернення й локальна перевірка."""

import json

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

TOPICS = ["доставка", "оплата", "повернення", "гарантія", "підтримка", "інше"]
PROPERTIES = {
    "reply": {"type": "string", "minLength": 1},
    "topic": {"type": "string", "enum": TOPICS},
    "grounded": {"type": "boolean"},
    "needs_clarification": {"type": "boolean"},
    "handoff": {"type": "boolean"},
    "order_number": {"type": ["string", "null"]},
}
SCHEMA = {
    "type": "object", "properties": PROPERTIES, "required": list(PROPERTIES),
    "additionalProperties": False,
}


def output_schema() -> dict:
    return SCHEMA


def validate(raw: str) -> dict:
    try:
        value = json.loads(raw)
        Draft202012Validator(SCHEMA).validate(value)
    except (ValueError, ValidationError) as exc:
        raise ValueError("Некоректна картка звернення.") from exc
    if not value["reply"].strip():
        raise ValueError("Порожній текст відповіді.")
    return value
