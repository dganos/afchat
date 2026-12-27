"""Splits the model's output tokens into reasoning text, answer text and tool calls.

The output format is the model's own, as its official files define it:

  * `encoding_qwen4.py` (`parse_assistant_response_ids`, lines 743-814): the boundaries are control TOKEN IDS.
    A body that starts with `<think>` has its reasoning up to the first `</think>`; the answer text follows,
    up to the first `<tool_call>`; each tool call is the text between `<tool_call>` and `</tool_call>`; text
    between two calls is not used. A special token inside a text part is written as its name.
  * `qwen4_detector.py` (the official tool parser for SGLang, lines 20-130): the markup inside a call,
    and how a parameter value gets its type from the tool's JSON schema.

The body starts with the think prefill that the prompt wrote (`<think>` or `<think></think>`), so the parser
gets those tokens first (`start`).

What the stream looks like follows llama.cpp (commit 3a4d30417d94):
  * Reasoning that holds only white space is not sent (`common/chat-peg-parser.cpp:306-318`).
  * A tool call is sent as one piece, with its id, name and whole arguments, when it is complete
    (`common/chat.cpp:303-307` sends a new call like this).
  * With a `response_format`, only the JSON value is answer text; the white space around it is not
    (`common/chat-auto-parser-generator.cpp:133-139`).
  * Text is cut at character boundaries only; bytes of a character that never completes are not sent at the
    end of the output (`tools/server/server-context.cpp:2145-2182`).

Two points are decided here: a tool call whose markup is wrong, or that is not closed when the output ends,
is dropped with a log line (the SGLang parser does the same; `parse_assistant_response_ids` raises an
error); a call with an empty name is dropped (`qwen4_detector.py` lines 109-113).
"""
from __future__ import annotations

import json
import logging
import re
import secrets
from typing import Any

from .tokenizer import StreamDecoder, Tokenizer

log = logging.getLogger(__name__)

_WS = " \n\r\t"
_ID_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"

# The text between <tool_call> and </tool_call> (`encoding_qwen4.py` lines 720-729, without the two tags).
_CALL_RE = re.compile(r"\r?\n<function=(?P<name>.*?)>\r?\n(?P<body>.*?)</function>\r?\n", re.DOTALL)
_PARAMETER_RE = re.compile(r"(?:^|\r?\n)<parameter=(?P<key>.*?)>\r?\n(?P<value>.*?)\r?\n</parameter>", re.DOTALL)

_REASONING, _CONTENT, _TOOL, _AFTER_TOOL = range(4)


def random_id(length: int = 32) -> str:
    """`length` random characters of 0-9, A-Z, a-z (llama.cpp `random_string`,
    `tools/server/server-common.cpp:176-189`)."""
    return "".join(secrets.choice(_ID_CHARS) for _ in range(length))


def _schema_types(schema: Any) -> list[str]:
    """Ordered candidate JSON types for `schema` (expanding `anyOf`/`oneOf` and `type` lists)."""
    if not isinstance(schema, dict):
        return []
    direct = schema.get("type")
    if isinstance(direct, str):
        return [direct.lower()]
    if isinstance(direct, list):
        return [str(item).lower() for item in direct if item is not None]
    for key in ("anyOf", "oneOf"):
        choices = schema.get(key)
        if isinstance(choices, list):
            out: list[str] = []
            for choice in choices:
                for t in _schema_types(choice):
                    if t not in out:
                        out.append(t)
            return out
    if "properties" in schema:
        return ["object"]
    if "items" in schema:
        return ["array"]
    if isinstance(schema.get("enum"), list):
        values = [item for item in schema["enum"] if item is not None]
        if not values:
            return ["null"]
        if all(isinstance(item, str) for item in values):
            return ["string"]
        if all(isinstance(item, bool) for item in values):
            return ["boolean"]
        if all(isinstance(item, int) and not isinstance(item, bool) for item in values):
            return ["integer"]
        if all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in values):
            return ["number"]
    return []


def schema_type(schema: Any) -> str | None:
    """The JSON type that a parameter schema names, or None. Rules of `qwen4_detector.py` lines 36-66."""
    types = _schema_types(schema)
    if not types:
        return None
    non_null = [t for t in types if t != "null"]
    return non_null[0] if non_null else "null"


def _match_json_type(value: Any, kind: str) -> tuple[bool, Any]:
    if kind == "integer":
        if isinstance(value, int) and not isinstance(value, bool):
            return True, value
        if isinstance(value, float) and value.is_integer():
            return True, int(value)
        return False, value
    if kind == "number":
        return (isinstance(value, (int, float)) and not isinstance(value, bool)), value
    if kind == "boolean":
        return isinstance(value, bool), value
    if kind == "object":
        return isinstance(value, dict), value
    if kind == "array":
        return isinstance(value, list), value
    if kind == "null":
        return (value is None), None
    return False, value


def decode_value(raw: str, schema: Any = None) -> Any:
    """A parameter value from its text. Rules of `qwen4_detector.py` lines 69-93: a `string`-only parameter
    keeps the text; for union schemas (`anyOf`/`oneOf`, e.g. `string` | `array`), valid JSON matching a
    non-string branch is decoded to that type while unmatched/plain text stays `raw`; without a schema type,
    the JSON value (or the text) is the result."""
    types = _schema_types(schema)
    if not types:
        try:
            return json.loads(raw)
        except (json.JSONDecodeError, TypeError, ValueError):
            return raw

    non_null = [t for t in types if t != "null"]
    if non_null == ["string"]:
        return raw

    try:
        value = json.loads(raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        return raw

    for kind in types:
        if kind == "string":
            continue
        ok, coerced = _match_json_type(value, kind)
        if ok:
            return coerced
    return raw


def parameter_schemas(name: str, tools: list[Any] | None) -> dict[str, Any]:
    """The `properties` of the tool called `name` (`qwen4_detector.py` lines 96-106)."""
    for tool in tools or []:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            continue
        function = tool.get("function")
        if not isinstance(function, dict) or function.get("name") != name:
            continue
        properties = (function.get("parameters") or {}).get("properties") or {}
        return properties if isinstance(properties, dict) else {}
    return {}


def parse_tool_call(inner: str, tools: list[Any] | None) -> dict[str, str] | None:
    """{"name", "arguments"} from the text between `<tool_call>` and `</tool_call>`; `arguments` is a JSON
    object as text. None when the markup is wrong or the name is empty."""
    match = _CALL_RE.fullmatch(inner)
    if match is None:
        return None
    name = match.group("name").strip()
    if not name:
        return None
    body = match.group("body").replace("\r\n", "\n")
    schemas = parameter_schemas(name, tools)
    arguments = {m.group("key"): decode_value(m.group("value"), schemas.get(m.group("key")))
                 for m in _PARAMETER_RE.finditer(body)}
    return {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}


class OutputParser:
    """Takes the output tokens one by one and gives the pieces to send.

    A piece is a dict with one key, in the form of an OpenAI stream `delta`:
      {"reasoning_content": text} | {"content": text} |
      {"tool_calls": [{"index", "id", "type": "function", "function": {"name", "arguments"}}]}

    tools           the `tools` of the request (for the types of the parameter values)
    answer_is_json  True with a `response_format`: white space before and after the JSON value is not sent

    After the last token call `finish`. The attributes `reasoning`, `content` and `tool_calls` hold all that
    was sent.
    """

    def __init__(self, tokenizer: Tokenizer, tools: list[Any] | None = None, *, answer_is_json: bool = False,
                 allow_tool_calls: bool = True):
        self._tok = tokenizer
        self._tools = tools
        self._json = answer_is_json
        self._allow_tool_calls = allow_tool_calls
        self._state = _CONTENT
        self._n = 0                                  # tokens seen so far
        self._decoder = StreamDecoder()
        self._held = ""                              # white space that is sent only when other text follows
        self._started = False                        # the current text part has sent something
        self._call = bytearray()
        self.reasoning = ""
        self.content = ""
        self.tool_calls: list[dict[str, str]] = []   # [{"id", "name", "arguments"}]

    def start(self, prefill: list[int]) -> None:
        """Take the think prefill of the prompt. It gives no pieces."""
        for token in prefill:
            self.feed(token)

    def feed(self, token: int) -> list[dict]:
        """Take one output token. Returns the pieces that are complete now (often none)."""
        tok = self._tok
        first = self._n == 0
        self._n += 1
        if self._state == _REASONING:
            if token == tok.think_close:
                out = self._text("reasoning_content", self._decoder.flush())
                self._enter(_CONTENT)
                return out
            return self._text("reasoning_content", self._decoder.feed(tok.token_bytes(token)))
        if self._state == _CONTENT:
            if first and token == tok.think_open:
                self._enter(_REASONING)
                return []
            if self._allow_tool_calls and token == tok.tool_call_open:
                out = self._text("content", self._decoder.flush())
                self._enter(_TOOL)
                return out
            return self._text("content", self._decoder.feed(tok.token_bytes(token)))
        if self._state == _TOOL:
            if token == tok.tool_call_close:
                out = self._finish_call()
                self._enter(_AFTER_TOOL)
                return out
            self._call += tok.token_bytes(token)
            return []
        if token == tok.tool_call_open:              # _AFTER_TOOL: text between two calls is not used
            self._enter(_TOOL)
        return []

    def finish(self) -> list[dict]:
        """The output is complete. Returns the last pieces (none in this version: held white space and an
        incomplete character at the end are not sent)."""
        if self._state == _TOOL:
            log.warning("the output ended inside a tool call; the call is dropped")
        self._decoder.drop()
        self._held = ""
        return []

    # ---- helpers -----------------------------------------------------------------------------------------

    def _enter(self, state: int) -> None:
        self._state = state
        self._decoder = StreamDecoder()
        self._held = ""
        self._started = False
        self._call = bytearray()

    def _text(self, key: str, text: str) -> list[dict]:
        """A text piece for `key`, after the white-space rules."""
        if not text:
            return []
        if key == "reasoning_content":
            # White space at the start waits: reasoning with nothing else in it is not sent.
            if not self._started:
                self._held += text
                if not self._held.strip(_WS):
                    return []
                text, self._held, self._started = self._held, "", True
        elif self._json:
            # Only the JSON value is the answer: no white space before it, and none after it.
            text = self._held + text
            if not self._started:
                text = text.lstrip(_WS)
            body = text.rstrip(_WS)
            self._held = text[len(body):]
            text = body
            if not text:
                return []
            self._started = True
        if key == "reasoning_content":
            self.reasoning += text
        else:
            self.content += text
        return [{key: text}]

    def _finish_call(self) -> list[dict]:
        inner = bytes(self._call).decode("utf-8", "replace")
        call = parse_tool_call(inner, self._tools)
        if call is None:
            log.warning("a tool call with wrong markup is dropped: %r", inner[:200])
            return []
        call_id = random_id()
        self.tool_calls.append({"id": call_id, **call})
        return [{"tool_calls": [{"index": len(self.tool_calls) - 1, "id": call_id, "type": "function",
                                 "function": {"name": call["name"], "arguments": call["arguments"]}}]}]
