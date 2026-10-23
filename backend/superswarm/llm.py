"""The model connection: an OpenAI-compatible chat API that must answer with a tool call."""

import json
from pathlib import Path

from dotenv import dotenv_values
from openai import OpenAI

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"  # backend/.env
REQUIRED = ("OPENAI_API_KEY", "MODEL_NAME", "OPENAI_BASE_URL")


def settings() -> dict[str, str]:
    """The model settings, read only from backend/.env (never from the shell environment)."""
    values = dotenv_values(ENV_FILE) if ENV_FILE.is_file() else {}
    return {key: (values.get(key) or "").strip() for key in REQUIRED}


def missing() -> list[str]:
    return [key for key, value in settings().items() if not value]


def configured() -> bool:
    return not missing()


NUDGE = "Respond only by calling one of the provided tools."


def call_tool(system: str, user: str, tools: list[dict]) -> tuple[str, dict]:
    """
    Ask the model to call one of `tools`; return its name and parsed arguments.

    tool_choice is left at its default because some models (e.g. DeepSeek in thinking
    mode) reject "required", so a reply without a tool call gets one retry with a nudge.
    """
    if absent := missing():
        raise RuntimeError(f"set {', '.join(absent)} in {ENV_FILE}")
    config = settings()
    client = OpenAI(
        api_key=config["OPENAI_API_KEY"],
        base_url=config["OPENAI_BASE_URL"],
        timeout=120.0,
        max_retries=1,
    )
    messages = [
        {"role": "system", "content": f"{system}\n\n{NUDGE}"},
        {"role": "user", "content": user},
    ]
    for _ in range(2):
        response = client.chat.completions.create(
            model=config["MODEL_NAME"],
            messages=messages,
            tools=[{"type": "function", "function": tool} for tool in tools],
            max_tokens=8192,
        )
        message = response.choices[0].message
        if message.tool_calls:
            call = message.tool_calls[0].function
            return call.name, json.loads(call.arguments or "{}")
        messages += [
            {"role": "assistant", "content": message.content or ""},
            {"role": "user", "content": NUDGE},
        ]
    raise RuntimeError("model did not call a tool")
