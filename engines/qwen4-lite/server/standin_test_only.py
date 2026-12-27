"""TEST ONLY: a small stand-in for the model's official chat encoder.

A real server renders prompts with the official encoder file of the model (start option `--encoder`). This
module exists so that the tests of the server, and a trial run with the fake engine, work without that file.

It writes the format that the official file `encoding_qwen4.py` and `README-tokenizer.md` describe, for text
messages. It is not the official code and it is not checked against it here: the test
`tests/server/test_srv_official_encoder.py` makes that comparison when it is allowed to run. Left out: image,
video and audio parts (an error here), and the re-ordering of tool results by their call id.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Any

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
TOOL_CALL_OPEN, TOOL_CALL_CLOSE = "<tool_call>", "</tool_call>"
ROLES = ("system", "user", "assistant", "tool")
EFFORTS = ("xhigh", "high", "low", "off")

_TOOLS_HEAD = ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
               "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
_TOOLS_TAIL = "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
_TOOLS_EXAMPLE = ("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n"
                  "</parameter>\n</function>\n")


@dataclass
class Segment:
    """A piece of the prompt text. `allow_special`: names of special tokens in it are control tokens."""

    text: str
    allow_special: bool


def effective_effort(enable_thinking: bool | None, reasoning_effort: str | None) -> str:
    """The effort that the two thinking settings give together. A pair that contradicts itself is an error."""
    if enable_thinking is not None and not isinstance(enable_thinking, bool):
        raise ValueError(f"unsupported enable_thinking value: {enable_thinking!r}, expected True, False, or None")
    if reasoning_effort is not None and reasoning_effort not in EFFORTS:
        raise ValueError(f"unsupported reasoning_effort value: {reasoning_effort!r}, expected one of {EFFORTS}")
    if enable_thinking is False:
        if reasoning_effort in (None, "off"):
            return "off"
    elif reasoning_effort is None:
        return "high"
    elif enable_thinking is None or reasoning_effort != "off":
        return reasoning_effort
    raise ValueError(f"conflict thinking settings: {enable_thinking=} {reasoning_effort=} ")


def _as_text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _content_texts(content: Any) -> list[str]:
    """The text pieces of a `content` field."""
    if content is None:
        return []
    if isinstance(content, str):
        return [content]
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, str):
                out.append(part)
            elif part.get("type") == "text":
                out.append(part.get("text", ""))
            else:
                raise ValueError(f"unsupported content part type: {part.get('type')!r}")
        return out
    return [_as_text(content)]


def _reasoning_text(reasoning: Any) -> str:
    if reasoning is None:
        return ""
    if isinstance(reasoning, str):
        return reasoning
    if isinstance(reasoning, list):
        return "".join(part if isinstance(part, str)
                       else part.get("text", "") if isinstance(part, dict) and part.get("type") in (None, "text")
                       else _as_text(part) for part in reasoning)
    return _as_text(reasoning)


def _argument_pairs(arguments: Any) -> list[tuple[Any, Any]]:
    """The (name, value) pairs of a tool call's arguments: a JSON string, a dict, or a list of dicts."""
    if arguments is None:
        return []
    if isinstance(arguments, str):
        if not arguments.strip():
            return []
        try:
            arguments = json.loads(arguments.strip())
        except json.JSONDecodeError:
            raise ValueError(f"tool arguments not valid JSON: {arguments!r}") from None
    if isinstance(arguments, dict):
        return list(arguments.items())
    if isinstance(arguments, list):
        pairs: list[tuple[Any, Any]] = []
        for item in arguments:
            if not isinstance(item, dict):
                raise ValueError(f"list argument element must be dict, got {item!r}")
            pairs.extend(item.items())
        return pairs
    raise ValueError(f"unsupported arguments type: {type(arguments)}")


def _tool_specs(tools: Any) -> list[dict]:
    out = []
    for tool in tools or []:
        if not isinstance(tool, dict):
            raise ValueError(f"unsupported tool spec: {tool!r}")
        if tool.get("type") == "function" and "function" in tool:
            out.append(tool)
        else:
            out.append({"type": "function", "function": tool.get("function", tool)})
    return out


class StandInRenderer:
    """TEST ONLY. Same constructor and `encode` signature as the official `Qwen4ChatEncoder`."""

    def __init__(self, tokenizer: Any = None):
        self.tok = tokenizer

    def encode(self, messages: list[dict], tools: list[dict] | None = None, *, add_generation_prompt: bool = False,
               enable_thinking: bool | None = None, reasoning_effort: str | None = None,
               preserve_thinking: bool | None = True) -> list[Segment]:
        """The segments of a conversation."""
        effort = effective_effort(enable_thinking, reasoning_effort)
        if preserve_thinking is not None and not isinstance(preserve_thinking, bool):
            raise ValueError(f"unsupported preserve_thinking value: {preserve_thinking!r}, expected True, False, or None")
        msgs = copy.deepcopy(list(messages))
        for m in msgs:
            if m.get("role") == "developer":
                m["role"] = "system"
            if m["role"] not in ROLES:
                raise ValueError(f"unsupported message role: {m['role']!r}, expected {ROLES}")
            if "reasoning_content" not in m and "reasoning" in m:
                m["reasoning_content"] = m.pop("reasoning")
        if preserve_thinking is False:
            # Reasoning of assistant turns before the last user turn is not shown to the model again.
            last_user = max((i for i, m in enumerate(msgs) if m["role"] == "user"), default=-1)
            for m in msgs[:max(last_user, 0)]:
                if m["role"] == "assistant":
                    m["reasoning_content"] = None

        # The first turn is always a system turn that states the effort. The tools are listed in it.
        msgs.insert(0, {"role": "system", "content": f"Reasoning effort is set to {effort}."})
        tool_specs = _tool_specs(tools)
        out: list[Segment] = []
        for index, m in enumerate(msgs):
            role = m["role"]
            if role == "system":
                self._system(out, m, tool_specs if index == 0 else [])
            elif role == "user":
                self._add(out, f"{IM_START}user\n", True)
                self._content(out, m.get("content"))
                self._add(out, f"{IM_END}\n", True)
            elif role == "tool":
                self._add(out, f"{IM_START}tool\n", True)
                self._content(out, m.get("content"))
                self._add(out, f"\n{IM_END}\n", True)
            else:
                self._assistant(out, m)
        if add_generation_prompt:
            self._add(out, f"{IM_START}assistant\n", True)
            self._add(out, THINK_OPEN, True)
            if effort == "off":
                self._add(out, THINK_CLOSE, True)
        return out

    @staticmethod
    def _add(out: list[Segment], text: str, allow_special: bool) -> None:
        if text:
            out.append(Segment(text, allow_special))

    def _content(self, out: list[Segment], content: Any) -> None:
        for text in _content_texts(content):
            self._add(out, text, False)

    def _system(self, out: list[Segment], m: dict, tool_specs: list[dict]) -> None:
        self._add(out, f"{IM_START}system\n", True)
        texts = _content_texts(m.get("content"))
        for text in texts:
            self._add(out, text, False)
        if tool_specs:
            if any(texts):
                self._add(out, "\n\n", True)
            self._add(out, _TOOLS_HEAD, True)
            for spec in tool_specs:
                self._add(out, json.dumps(spec, ensure_ascii=False), False)
                self._add(out, "\n", True)
            self._add(out, _TOOLS_TAIL, True)
            self._add(out, f"{TOOL_CALL_OPEN}\n", True)
            self._add(out, _TOOLS_EXAMPLE, False)
            self._add(out, TOOL_CALL_CLOSE, True)
        self._add(out, f"{IM_END}\n", True)

    def _assistant(self, out: list[Segment], m: dict) -> None:
        self._add(out, f"{IM_START}assistant\n", True)
        # One tight think block in every earlier assistant turn; outer white space of the text is removed.
        self._add(out, THINK_OPEN, True)
        self._add(out, _reasoning_text(m.get("reasoning_content")).strip(), False)
        self._add(out, THINK_CLOSE, True)
        texts = _content_texts(m.get("content"))
        for i in range(len(texts)):                        # remove white space at the start of the content
            texts[i] = texts[i].lstrip()
            if texts[i]:
                break
        for i in range(len(texts) - 1, -1, -1):            # and at its end
            texts[i] = texts[i].rstrip()
            if texts[i]:
                break
        for text in texts:
            self._add(out, text, False)
        for call in m.get("tool_calls") or []:
            function = call["function"] if isinstance(call.get("function"), dict) else call
            body = ["<function=", function.get("name", ""), ">\n"]
            for key, value in _argument_pairs(function.get("arguments")):
                body += ["<parameter=", _as_text(key), ">\n", _as_text(value), "\n</parameter>\n"]
            body.append("</function>\n")
            self._add(out, f"{TOOL_CALL_OPEN}\n", True)
            self._add(out, "".join(body), False)
            self._add(out, TOOL_CALL_CLOSE, True)
        self._add(out, IM_END, True)
        self._add(out, "\n", True)
