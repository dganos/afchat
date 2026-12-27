"""From chat messages to prompt tokens.

The model's official chat encoder (the file `encoding_qwen4.py` of the model folder, class
`Qwen4ChatEncoder`) turns messages into text segments; each segment says whether the names of special tokens
in it are control tokens (`allow_special`) or plain data. This module loads that file from a path at run
time, calls `encode`, and tokenizes each segment with its own flag. That is what the encoder's own
`to_tokens` does (`encoding_qwen4.py` lines 324-329); here the token offsets of the turns are kept too.

The encoder file is not part of this repository. The server gets its path as a start option.
"""
from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence

from .tokenizer import IM_START, Tokenizer

_MEDIA_PARTS = ("image", "image_url", "video", "video_url", "audio", "audio_url")
# Qwen4's chat encoder accepts ("off", "low", "high", "xhigh"); gracefully map OpenAI / Qwen3.8 "medium" -> "high"
# and "none" -> "off" so callers never hit a 400 template error.
EFFORT_ALIASES: dict[str, str] = {"medium": "high", "none": "off"}


class ChatFormatError(ValueError):
    """The messages, the tools or the thinking settings of a request cannot be rendered."""


class Renderer(Protocol):
    """The part of `Qwen4ChatEncoder` that the server calls. A segment has `text` and `allow_special`."""

    def encode(self, messages: list[dict], tools: list[dict] | None = None, *, add_generation_prompt: bool = False,
               enable_thinking: bool | None = None, reasoning_effort: str | None = None,
               preserve_thinking: bool | None = True) -> list[Any]: ...


@dataclass
class Prompt:
    """The tokens of one request.

    tokens   the whole prompt; it ends with the assistant header and the think prefill
    marks    token counts at which the engine is asked to keep a snapshot, in ascending order: the end of
             the leading system turns, the start of the last user turn, the end of the prompt
    prefill  the tokens after the assistant header: `<think>`, or `<think></think>` when thinking is off.
             They are the start of the model's output, written by the prompt.
    """

    tokens: list[int]
    marks: list[int] = field(default_factory=list)
    prefill: list[int] = field(default_factory=list)
    # What each mark is: "sys" (the end of the leading system turns), "user" (the start of the last user turn, when
    # it is not the same position) or "end" (the end of the prompt). The scheduler's adaptive snapshots use it.
    mark_kinds: dict[int, str] = field(default_factory=dict)


def load_official_encoder(path: str | Path) -> type:
    """Load the official encoder file and return its class `Qwen4ChatEncoder`.

    This runs the code of the file. The file uses the standard library only.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"the chat encoder file does not exist: {path}")
    name = "q4_official_chat_encoder"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load the chat encoder from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module                # dataclasses look the module up while its classes are built
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    try:
        return module.Qwen4ChatEncoder
    except AttributeError:
        sys.modules.pop(name, None)
        raise ImportError(f"{path} has no class Qwen4ChatEncoder") from None


def reject_media(messages: Sequence[Any]) -> None:
    """Raise when a message holds an image, video or audio part: this engine runs the text model only.
    (The official encoder would render such a part as media control tokens.)"""
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") in _MEDIA_PARTS:
                    raise ChatFormatError(f"content part type {part.get('type')!r} is not supported: "
                                          "this server runs the text model only")


class ChatFormat:
    """Renders requests with one renderer class and one tokenizer.

    renderer_class  `Qwen4ChatEncoder`, or a class with the same `__init__(tokenizer)` and `encode`
    name            what `/props` reports as the chat format in use
    """

    def __init__(self, renderer_class: type, tokenizer: Tokenizer, name: str):
        self.tokenizer = tokenizer
        self.name = name
        self._renderer: Renderer = renderer_class(tokenizer)
        self._header = tokenizer.tokenize_segment(f"{IM_START}assistant\n", allow_special=True)

    def render(self, messages: list[dict], tools: list[dict] | None = None, *, enable_thinking: bool | None = None,
               reasoning_effort: str | None = None, preserve_thinking: bool | None = True) -> Prompt:
        """The prompt of a request, with the generation prompt at its end."""
        reject_media(messages)
        if isinstance(reasoning_effort, str):
            norm_effort = reasoning_effort.strip().lower()
            reasoning_effort = EFFORT_ALIASES.get(norm_effort, norm_effort) if norm_effort else None
        if enable_thinking is False and reasoning_effort not in (None, "off"):
            reasoning_effort = "off"
        try:
            segments = self._renderer.encode(messages, tools or None, add_generation_prompt=True,
                                             enable_thinking=enable_thinking, reasoning_effort=reasoning_effort,
                                             preserve_thinking=preserve_thinking)
        except ChatFormatError:
            raise
        except (ValueError, TypeError, KeyError, AttributeError) as err:
            text = str(err) if not isinstance(err, KeyError) else f"a message has no field {err}"
            raise ChatFormatError(text) from err

        tokens: list[int] = []
        turns: list[tuple[str, int]] = []                  # (role, token offset where the turn starts)
        for segment in segments:
            if segment.allow_special and segment.text.startswith(IM_START):
                role = segment.text[len(IM_START):].split("\n", 1)[0]
                turns.append((role, len(tokens)))
            tokens.extend(self.tokenizer.tokenize_segment(segment.text, allow_special=segment.allow_special))

        if not turns or turns[-1][0] != "assistant":
            raise ChatFormatError("the rendered prompt does not end with an assistant turn")
        start = turns[-1][1] + len(self._header)
        if tokens[turns[-1][1]:start] != self._header:
            raise ChatFormatError("the rendered prompt has an unexpected assistant header")
        prefill = tokens[start:]
        think = (self.tokenizer.think_open, self.tokenizer.think_close)
        if prefill not in ([think[0]], [think[0], think[1]]):
            raise ChatFormatError("the rendered prompt has an unexpected think prefill")

        marks: set[int] = {len(tokens)}
        kinds: dict[int, str] = {len(tokens): "end"}
        first_other = next((offset for role, offset in turns if role != "system"), None)
        if turns[0][0] == "system" and first_other:
            marks.add(first_other)
            kinds[first_other] = "sys"
        last_user = next((offset for role, offset in reversed(turns) if role == "user"), None)
        if last_user:
            marks.add(last_user)
            kinds.setdefault(last_user, "user")
        return Prompt(tokens=tokens, marks=sorted(marks), prefill=prefill, mark_kinds=kinds)
