"""Form fields of the upload endpoints, validated the way FastAPI's ``Form()`` does.

The upload endpoints parse their multipart body themselves (see
:mod:`audio_intel.server.uploads`), so FastAPI no longer reads the fields from
the signature. These models keep the same names, defaults and coercion, answer
``422`` with FastAPI's error shape, and describe the body in the OpenAPI schema.
"""

from __future__ import annotations

from typing import Any

from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ConfigDict, ValidationError


class TranscriptionForm(BaseModel):
    model_config = ConfigDict(extra="ignore", protected_namespaces=())

    model: str = "whisper-1"
    response_format: str = "verbose_json"
    temperature: float = 0.0
    language: str | None = None
    aed_min_score: float | None = None
    aed_top_k: int | None = None
    aed_merge_gap_s: float | None = None
    aed_min_duration_s: float | None = None
    aed_exclude_speech: bool | None = None
    aed_smooth_s: float | None = None
    aed_debug_top_n: int = 0
    align: bool = False
    diarize: bool = False
    sound_events: bool = False
    separate: bool = False


class EmbedForm(BaseModel):
    model_config = ConfigDict(extra="ignore")

    speakers: str
    min_speech_s: float = 3.0
    max_clip_s: float = 30.0


def validate_form(model: type[BaseModel], fields: dict[str, str], *, has_file: bool) -> Any:
    """Build ``model`` from text fields; raise FastAPI's ``422`` on bad or missing ones.

    Like FastAPI, an empty field counts as absent and takes its default.
    """
    present = {name: value for name, value in fields.items() if value != ""}
    errors: list[dict[str, Any]] = []
    if not has_file:
        errors.append(
            {"type": "missing", "loc": ("body", "file"), "msg": "Field required", "input": None}
        )
    try:
        form = model.model_validate(present)
    except ValidationError as exc:
        for err in exc.errors(include_url=False, include_context=False):
            errors.append({**err, "loc": ("body", *err["loc"])})
        form = None
    if errors:
        raise RequestValidationError(errors)
    return form


def multipart_openapi(model: type[BaseModel]) -> dict[str, Any]:
    """``openapi_extra`` describing a multipart body of ``file`` plus ``model``'s fields."""
    schema = model.model_json_schema()
    properties = {"file": {"type": "string", "format": "binary"}, **schema.get("properties", {})}
    return {
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "properties": properties,
                        "required": ["file", *schema.get("required", [])],
                    }
                }
            },
        }
    }
