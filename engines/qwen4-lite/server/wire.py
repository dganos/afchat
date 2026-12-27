"""The JSON that goes over HTTP, in the forms of llama.cpp's server (commit 3a4d30417d94).

  stream chunks        `tools/server/server-task.cpp:1122-1175` (while the output is written) and
                       `454-518` (the end: a chunk with the finish reason and an empty delta; with
                       `stream_options.include_usage` a chunk with no choices and the usage; `timings` on the
                       last chunk)
  one delta            `tools/server/server-chat.cpp:697-725`
  non-stream answer    `tools/server/server-task.cpp:406-452`, the message in `common/chat.cpp:157-242`
  usage                `tools/server/server-task.cpp:357-364`
  prompt_progress      `tools/server/server-task.cpp:234-241`
  error object         `tools/server/server-common.cpp:101-143`
  ids                  `tools/server/server-common.cpp:176-197`
  server-sent events   `tools/server/server-common.cpp:2009-2026`; the stream ends with `data: [DONE]`
                       (`tools/server/server-context.cpp:5507-5519`)

llama.cpp writes JSON with sorted keys, no spaces and raw UTF-8; `dumps` does the same.
"""
from __future__ import annotations

import json
import time
from typing import Any

from . import __version__
from .parser import OutputParser, random_id
from .scheduler import Done, Pieces, Progress

SYSTEM_FINGERPRINT = f"q4-server-{__version__}"
SSE_DONE = b"data: [DONE]\n\n"


def dumps(value: Any) -> str:
    """JSON text as llama.cpp writes it."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def sse(value: Any) -> bytes:
    """One server-sent event."""
    return b"data: " + dumps(value).encode("utf-8") + b"\n\n"


def error_object(code: int, message: str, kind: str, **extra: Any) -> dict:
    """The body of an error answer."""
    return {"error": {"code": code, "message": message, "type": kind, **extra}}


def usage(done: Done) -> dict:
    return {"completion_tokens": done.n_decoded, "prompt_tokens": done.n_prompt_tokens,
            "total_tokens": done.n_decoded + done.n_prompt_tokens,
            "prompt_tokens_details": {"cached_tokens": done.n_prompt_cached}}


class Reply:
    """Builds the answer objects of one request. `model` (the server's model name) is in every object."""

    def __init__(self, model: str):
        self.id = "chatcmpl-" + random_id()
        self.model = model

    def _chunk(self, choices: list) -> dict:
        return {"choices": choices, "created": int(time.time()), "id": self.id, "model": self.model,
                "system_fingerprint": SYSTEM_FINGERPRINT, "object": "chat.completion.chunk"}

    def delta_chunk(self, delta: dict, finish_reason: str | None = None) -> dict:
        return self._chunk([{"finish_reason": finish_reason, "index": 0, "delta": delta}])

    def role_chunk(self) -> dict:
        """The first chunk of the output, and the carrier of every progress report."""
        return self.delta_chunk({"role": "assistant", "content": None})

    def progress_chunk(self, progress: Progress) -> dict:
        chunk = self.role_chunk()
        chunk["prompt_progress"] = {"total": progress.total, "cache": progress.cache,
                                    "processed": progress.processed, "time_ms": progress.time_ms}
        return chunk

    def piece_chunks(self, pieces: Pieces) -> list[dict]:
        """The chunks for one sampled token: the role chunk before the first token's text, then one chunk
        for each piece."""
        chunks = [self.role_chunk()] if pieces.n_decoded == 1 else []
        chunks.extend(self.delta_chunk(piece) for piece in pieces.pieces)
        return chunks

    def final_chunks(self, done: Done, include_usage: bool) -> list[dict]:
        chunks = [self.delta_chunk({}, done.finish_reason)]
        if include_usage:
            last = self._chunk([])
            last["usage"] = usage(done)
            chunks.append(last)
        chunks[-1]["timings"] = done.timings
        return chunks

    def completion(self, done: Done, parser: OutputParser) -> dict:
        """The whole answer of a request without `stream`."""
        message: dict = {"role": "assistant", "content": parser.content}
        if parser.reasoning:
            message["reasoning_content"] = parser.reasoning
        if parser.tool_calls:
            message["tool_calls"] = [{"type": "function", "id": call["id"],
                                      "function": {"name": call["name"], "arguments": call["arguments"]}}
                                     for call in parser.tool_calls]
        return {"choices": [{"finish_reason": done.finish_reason, "index": 0, "message": message}],
                "created": int(time.time()), "model": self.model, "system_fingerprint": SYSTEM_FINGERPRINT,
                "object": "chat.completion", "usage": usage(done), "id": self.id, "timings": done.timings}
