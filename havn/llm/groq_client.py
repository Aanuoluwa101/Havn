"""Thin Groq wrapper: structured text extraction.

Hand-rolled against the SDK on purpose -- no LangChain/CrewAI. At this tool
count a framework buys no capability and costs the ability to say exactly what
happened on each call.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Type, TypeVar

if not __package__:
    # Run as a plain file (python havn/llm/groq_client.py): put the project root
    # on the path so the `havn` package imports below resolve.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from groq import Groq
from pydantic import BaseModel, ValidationError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from havn.config import GROQ_EXTRACTION_MODEL, load_settings

T = TypeVar("T", bound=BaseModel)

# Groq reserves a call's whole max output against the per-minute output quota
# before running it. Uncapped, it reserved 2,048 against the free tier's 1,000
# and refused outright ("Request too large"), no retry helps. The longest seed
# extraction used ~350, so this leaves room without tripping the quota.
MAX_OUTPUT_TOKENS = 900

_client: Groq | None = None


def get_client() -> Groq:
    global _client
    if _client is None:
        # The free tier allows 1,000 output tokens a minute, and one listing
        # makes two extraction calls. The SDK waits out a 429 by its
        # retry-after header; the default of 2 retries gives up too soon.
        _client = Groq(api_key=load_settings().groq_api_key, max_retries=6)
    return _client


class ExtractionError(RuntimeError):
    pass


def _strip_reasoning(content: str) -> str:
    """Qwen models can emit a <think> block ahead of the JSON payload."""
    if "</think>" in content:
        content = content.rsplit("</think>", 1)[1]
    content = content.strip()
    if content.startswith("```"):
        content = content.split("```")[1]
        if content.startswith("json"):
            content = content[4:]
    start, end = content.find("{"), content.rfind("}")
    if start != -1 and end != -1:
        content = content[start : end + 1]
    return content.strip()


def _strictify(node: Any) -> Any:
    """Make a Pydantic JSON Schema acceptable to Groq's strict mode.

    Strict mode is what actually binds the model to our field names: with
    `strict: false` qwen reads the listing correctly and then answers in a
    schema of its own invention ("rent_naira", "legal_percent"). Strict mode
    requires every property listed in `required` and `additionalProperties:
    false` on every object, so optional fields must be emitted as null rather
    than omitted -- which is exactly what our Optional[...] fields already
    allow.
    """
    if isinstance(node, dict):
        if node.get("type") == "object" and "properties" in node:
            node["required"] = list(node["properties"])
            node["additionalProperties"] = False
        for value in node.values():
            _strictify(value)
    elif isinstance(node, list):
        for value in node:
            _strictify(value)
    return node


@retry(
    retry=retry_if_exception_type(ExtractionError),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    reraise=True,
)
def structured_call(
    messages: list[dict[str, Any]],
    schema: Type[T],
    *,
    model: str = GROQ_EXTRACTION_MODEL,
    temperature: float = 0.0,
) -> T:
    """Call Groq and validate the reply against a Pydantic model.

    Tries native json_schema structured output in strict mode, falling back to
    json_object with the schema inlined in the prompt -- support varies by model
    and a hard failure here would take the whole ingestion run down.
    """
    json_schema = _strictify(schema.model_json_schema())
    client = get_client()

    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_completion_tokens=MAX_OUTPUT_TOKENS,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "schema": json_schema,
                    "strict": True,
                },
            },
        )
    except Exception:
        primed = list(messages)
        primed.append({
            "role": "system",
            "content": (
                "Reply with a single JSON object, no prose, matching this JSON "
                f"Schema exactly:\n{json.dumps(json_schema)}"
            ),
        })
        response = client.chat.completions.create(
            model=model,
            messages=primed,
            temperature=temperature,
            max_completion_tokens=MAX_OUTPUT_TOKENS,
            response_format={"type": "json_object"},
        )

    content = response.choices[0].message.content or ""
    try:
        return schema.model_validate_json(_strip_reasoning(content))
    except ValidationError as exc:
        raise ExtractionError(
            f"{model} returned JSON that does not match {schema.__name__}: {exc}"
        ) from exc


if __name__ == "__main__":
    # Groq rotates its dev tier fast; a 404 on the model ID is the usual failure.
    available = {m.id for m in get_client().models.list().data}
    status = "available" if GROQ_EXTRACTION_MODEL in available else "NOT AVAILABLE"
    print(f"{GROQ_EXTRACTION_MODEL}: {status}")
