"""Контракт відповіді RAG."""

import json

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

PROPERTIES = {
    "answer": {"type": "string", "minLength": 1},
    "found": {"type": "boolean"},
    "citations": {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {"ref": {"type": "integer", "minimum": 1},
                           "quote": {"type": "string", "minLength": 5}},
            "required": ["ref", "quote"],
            "additionalProperties": False,
        },
    },
}
SCHEMA = {"type": "object", "properties": PROPERTIES, "required": list(PROPERTIES),
          "additionalProperties": False}


def output_schema() -> dict:
    return SCHEMA


def validate(raw: str) -> dict:
    try:
        result = json.loads(raw)
        Draft202012Validator(SCHEMA).validate(result)
    except (ValueError, ValidationError) as exc:
        raise ValueError("Модель повернула дані поза схемою.") from exc
    return result
