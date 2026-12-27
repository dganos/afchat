"""Reads the body of `POST /v1/chat/completions` into a `ChatRequest`.

The fields, their other names, their default values and their limits follow llama.cpp (commit 3a4d30417d94):
`tools/server/server-schema.cpp` for the task fields (the line of each field is in `_FIELDS` below) and
`tools/server/server-common.cpp:1608-1783` for the chat fields.

How a number field is read (`tools/server/server-schema.cpp:623-642`): the first of its names that the body
has, with a value that is not null, counts. A value outside a soft limit is moved to the limit. A value
outside a hard limit is an error. The default values of the sampling fields are llama.cpp's
(`common/common.h:237-254`).

Fields of llama.cpp that change the output and that this server does not have are an error when they are
set to a value that does something (`_UNSUPPORTED`): a request never runs with a setting silently left out.

The `model` field is not read: as in llama.cpp, an answer holds the server's own model name
(`tools/server/server-context.cpp:5383`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .grammar import GrammarError, response_schema
from .sampler import SamplerParams

INT32_MAX = 2**31 - 1
EFFORT_LEVELS = ("low", "high", "xhigh")
"""The thinking depths that `GET /props` reports and that Qwen4's chat template supports natively."""
EFFORT_ALIASES: dict[str, str] = {"medium": "high"}
"""Graceful compatibility aliases for callers sending OpenAI / Qwen3.8 effort names (e.g. "medium" -> "high")."""

# name -> (other names, kind, low, high, hard limit?)        line in tools/server/server-schema.cpp
_FIELDS: dict[str, tuple[tuple[str, ...], type, float | None, float | None, bool]] = {
    "sse_ping_interval": ((), int, -1, INT32_MAX, True),                                      # 42-44
    "n_predict": (("max_completion_tokens", "max_tokens"), int, -1, INT32_MAX, True),         # 46-50
    "top_k": ((), int, 0, INT32_MAX, False),                                                  # 91-93
    "top_p": ((), float, 0.0, 1.0, False),                                                    # 95-97
    "min_p": ((), float, 0.0, 1.0, False),                                                    # 99-101
    "temperature": ((), float, 0.0, math.inf, False),                                         # 118-120
    "repeat_last_n": ((), int, 0, INT32_MAX, True),                                           # 128-130
    "repeat_penalty": (("repetition_penalty",), float, None, None, False),                    # 132-134
    "frequency_penalty": ((), float, None, None, False),                                      # 136-137
    "presence_penalty": ((), float, None, None, False),                                       # 139-140
    "seed": ((), int, None, None, False),                                                     # 179-180
    "reasoning_budget_tokens": (("thinking_budget_tokens", "thinking_budget"), int, -1, INT32_MAX, True),  # 355-357
}

# field -> values that mean "off". Any other value is an error: this server does not have the feature.
_UNSUPPORTED: dict[str, tuple] = {
    "stop": (None, [], ""),
    "n": (None, 1),
    "logprobs": (None, False),
    "n_probs": (None, 0),
    "logit_bias": (None, [], {}),
    "grammar": (None, ""),
    "json_schema": (None,),
    "samplers": (None,),
    "mirostat": (None, 0),
    "dry_multiplier": (None, 0, 0.0),
    "xtc_probability": (None, 0, 0.0),
    "typical_p": (None, 1, 1.0),
    "dynatemp_range": (None, 0, 0.0),
    "n_indent": (None, 0),
    "t_max_predict_ms": (None, -1, 0),
}


class RequestError(ValueError):
    """A request that cannot be served. `code` is the HTTP status, `kind` the `type` of llama.cpp's error
    object (`tools/server/server-common.cpp:101-143`)."""

    def __init__(self, message: str, code: int = 400, kind: str = "invalid_request_error", **extra: Any):
        super().__init__(message)
        self.code, self.kind, self.extra = code, kind, extra


@dataclass
class ChatRequest:
    """One chat request, checked."""

    messages: list
    tools: list | None            # None: no tools, or `tool_choice` is "none"
    stream: bool
    include_usage: bool
    return_progress: bool
    ping_sec: int | None          # seconds of silence before a stream sends a ping; None: the server's value
    cache_prompt: bool
    id_slot: int                  # -1: any slot
    max_tokens: int               # -1: until the context is full
    sampler: SamplerParams
    enable_thinking: bool | None  # None: the chat format decides (thinking on)
    reasoning_effort: str | None
    preserve_thinking: bool | None
    budget_tokens: int            # -1: no limit on thinking
    budget_message: str
    schema: dict | None           # the JSON schema of `response_format`, or None

    def shown(self) -> dict:
        """The values that `GET /slots` shows for the request."""
        s = self.sampler
        return {"n_predict": self.max_tokens, "seed": s.seed, "temperature": s.temperature, "top_k": s.top_k,
                "top_p": s.top_p, "min_p": s.min_p, "repeat_last_n": s.repeat_last_n,
                "repeat_penalty": s.repeat_penalty, "presence_penalty": s.presence_penalty,
                "frequency_penalty": s.frequency_penalty, "stream": self.stream,
                "reasoning_budget_tokens": self.budget_tokens}


def _number(body: dict, name: str, default: Any) -> Any:
    """The value of a number field, with the rules of `field_num::eval`."""
    others, kind, low, high, hard = _FIELDS[name]
    for key in (name, *others):
        value = body.get(key)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise RequestError(f"Field '{key}': type must be number, but is {type(value).__name__}")
        if kind is int:
            if isinstance(value, float) and not math.isfinite(value):
                raise RequestError(f"Field '{key}': the value is not a finite number")
            value = int(value)
        else:
            value = float(value)
        if low is not None and not low <= value <= high:
            if hard:
                raise RequestError(f"Field '{key}': Value must be between {low} <= value <= {high}, "
                                   f"but got {value}")
            value = max(low, min(high, value))
        return value
    return default


def _is_off(value: Any, off_values: tuple) -> bool:
    """True when `value` is one of the values that switch a feature off (same type and equal)."""
    return any(value is off or (type(value) is type(off) and value == off) for off in off_values)


def _flag(body: dict, name: str, default: bool) -> bool:
    value = body.get(name)
    if value is None:
        return default
    if not isinstance(value, bool):
        raise RequestError(f"Field '{name}': type must be boolean, but is {type(value).__name__}")
    return value


def _check_messages(messages: Any) -> list:
    """The checks of `tools/server/server-common.cpp:1640-1672`."""
    if not isinstance(messages, list):
        raise RequestError("Expected 'messages' to be an array")
    for message in messages:
        if not isinstance(message, dict):
            raise RequestError("Expected each message to be an object")
        role = message.get("role")
        if role != "assistant" and "content" not in message:
            raise RequestError("All non-assistant messages must contain 'content'")
        if role == "assistant" and "content" not in message and "tool_calls" not in message:
            raise RequestError("Assistant message must contain either 'content' or 'tool_calls'!")
        content = message.get("content")
        if content is not None and not isinstance(content, (str, list)):
            raise RequestError("Expected 'content' to be a string or an array")
    if not messages:
        raise RequestError("'messages' must hold at least one message")
    return messages


def parse_chat_request(body: Any) -> ChatRequest:
    """Check the body of a chat request. Raises `RequestError` (HTTP 400) for a body that cannot be served."""
    if not isinstance(body, dict):
        raise RequestError("the request body must be a JSON object")
    for name, off_values in _UNSUPPORTED.items():
        if name in body and not _is_off(body[name], off_values):
            raise RequestError(f"Field '{name}' is not supported by this server")
    if "messages" not in body:
        raise RequestError("'messages' is required")
    messages = _check_messages(body["messages"])

    tools = body.get("tools")
    if tools is not None and not isinstance(tools, list):
        raise RequestError("Expected 'tools' to be an array")
    choice = body.get("tool_choice")
    if choice not in (None, "auto", "none"):
        raise RequestError(f"tool_choice {choice!r} is not supported by this server: use \"auto\" or \"none\"")
    if not tools or choice == "none":
        tools = None

    try:
        schema = response_schema(body.get("response_format"))
    except GrammarError as err:
        raise RequestError(str(err)) from err
    if tools and schema is not None:
        raise RequestError("Cannot use response_format or json_schema with tools.")

    # chat_template_kwargs and the top-level reasoning_effort (tools/server/server-common.cpp:1720-1756)
    kwargs = body.get("chat_template_kwargs")
    if kwargs is None:
        kwargs = {}
    if not isinstance(kwargs, dict):
        raise RequestError("Expected 'chat_template_kwargs' to be an object")
    enable_thinking = kwargs.get("enable_thinking")
    if enable_thinking is None and "enable_thinking" in body:
        enable_thinking = body.get("enable_thinking")
    if isinstance(enable_thinking, str):
        raise RequestError('invalid type for "enable_thinking" (expected boolean, got string)')
    if not isinstance(enable_thinking, bool):
        enable_thinking = None
    effort = kwargs.get("reasoning_effort")
    if effort is not None and not isinstance(effort, str):
        raise RequestError("chat_template_kwargs.reasoning_effort must be a string")
    if isinstance(effort, str):
        norm_kw_effort = effort.strip().lower()
        if not norm_kw_effort:
            effort = None
        else:
            effort = EFFORT_ALIASES.get(norm_kw_effort, norm_kw_effort)
            if effort in ("none", "off") and enable_thinking is not True:
                enable_thinking, effort = False, None
    top_effort = body.get("reasoning_effort")
    if top_effort is not None and not isinstance(top_effort, str):
        raise RequestError("Field 'reasoning_effort': type must be string")
    if isinstance(top_effort, str) and top_effort.strip():
        norm_top = top_effort.strip().lower()
        mapped_top = EFFORT_ALIASES.get(norm_top, norm_top)
        if mapped_top in ("none", "off"):
            enable_thinking, effort = False, None
        elif mapped_top not in EFFORT_LEVELS:
            raise RequestError(f'reasoning_effort "{top_effort}" is not supported by the chat template, '
                               f"supported levels: {', '.join(EFFORT_LEVELS)}")
        else:
            effort = None if enable_thinking is False else mapped_top
    if enable_thinking is False and effort is not None:
        effort = None

    stream_options = body.get("stream_options")
    if stream_options is not None and not isinstance(stream_options, dict):
        raise RequestError("Expected 'stream_options' to be an object")
    message = body.get("reasoning_budget_message")
    if message is not None and not isinstance(message, str):
        raise RequestError("Field 'reasoning_budget_message': type must be string")
    id_slot = body.get("id_slot")

    defaults = SamplerParams()
    sampler = SamplerParams(
        temperature=_number(body, "temperature", defaults.temperature),
        top_k=_number(body, "top_k", defaults.top_k),
        top_p=_number(body, "top_p", defaults.top_p),
        min_p=_number(body, "min_p", defaults.min_p),
        repeat_penalty=_number(body, "repeat_penalty", defaults.repeat_penalty),
        presence_penalty=_number(body, "presence_penalty", defaults.presence_penalty),
        frequency_penalty=_number(body, "frequency_penalty", defaults.frequency_penalty),
        repeat_last_n=_number(body, "repeat_last_n", defaults.repeat_last_n),
        seed=_number(body, "seed", None),
    )
    return ChatRequest(
        messages=messages,
        tools=tools,
        stream=_flag(body, "stream", False),
        include_usage=_flag(stream_options or {}, "include_usage", False),
        return_progress=_flag(body, "return_progress", False),
        ping_sec=_number(body, "sse_ping_interval", None),
        cache_prompt=_flag(body, "cache_prompt", True),
        id_slot=id_slot if isinstance(id_slot, int) and not isinstance(id_slot, bool) and id_slot >= 0 else -1,
        max_tokens=_number(body, "n_predict", -1),
        sampler=sampler,
        enable_thinking=enable_thinking,
        reasoning_effort=effort,
        preserve_thinking=kwargs.get("preserve_thinking"),
        budget_tokens=_number(body, "reasoning_budget_tokens", -1),
        budget_message=message or "",
        schema=schema,
    )
