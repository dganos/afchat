"""The HTTP endpoints, with FastAPI. They answer as llama.cpp's `llama-server` does (commit 3a4d30417d94) for
the part of its interface that the application uses.

  GET  /health                 `tools/server/server-context.cpp:5749-5760`; 503 "Loading model" until the
                               engine is loaded (`tools/server/server-http.cpp:394-416`)
  GET  /props                  `tools/server/server-context.cpp:5668-5720`
  GET  /slots                  `tools/server/server-context.cpp:5824-5864`, one slot: `842-876`
  GET  /v1/models              a short list with the one model
  POST /tokenize               `tools/server/server-context.cpp:6440-6479`
  POST /v1/chat/completions    stream and non-stream (`tools/server/server-context.cpp:5402-5586`).
                               A stream starts (status 200) when its slot starts to read the prompt
                               (`4312-4322`: the first progress report, or a result that only starts the
                               answer). An error before that is a plain HTTP error (5444-5457); a later one
                               is a `data: {"error": ...}` event and the stream ends without `[DONE]`
                               (5553-5557). While a stream is silent for `sse_ping_interval` seconds, the
                               comment line `:` goes out (5526-5545), so a client's read time limit does not
                               end a long silent part (a long prompt, or a tool call: it is sent only when
                               it is complete).

A request is prepared (chat format, tokens, grammar) in a worker thread, then handed to the scheduler. When
the client goes away, the request is cancelled.
"""
from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator

from fastapi import Depends, FastAPI, Request
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import Response, StreamingResponse

from .chatformat import ChatFormat, ChatFormatError, Prompt
from .generation import Generation
from .grammar import GrammarError, Grammars
from .params import EFFORT_LEVELS, ChatRequest, RequestError, parse_chat_request
from .sampler import SamplerParams
from .scheduler import Done, Failed, Pieces, Progress, Scheduler, Started, Task
from .tokenizer import Tokenizer
from .wire import SSE_DONE, SYSTEM_FINGERPRINT, Reply, dumps, error_object, sse

DISCONNECT_POLL_SEC = 0.25
SSE_PING = b":\n\n"
_PING = object()


@dataclass
class Server:
    """What the endpoints work with.

    alias       the model name that `/props` reports and that every answer holds. As in llama.cpp, the `model`
                field of a request is not read (`tools/server/server-context.cpp:5383`: the answer gets the
                server's own model name)
    model_path  what `/props` reports as the model file
    n_ctx       tokens for each slot (the engine is created with the same value)
    n_slots     number of slots
    ping_sec    seconds of silence before a stream sends a ping, for requests that do not say
                (llama.cpp `common/common.h:662`: 30); 0 or less: no pings
    """

    tokenizer: Tokenizer
    chat: ChatFormat
    grammars: Grammars
    scheduler: Scheduler
    alias: str
    model_path: str
    n_ctx: int
    n_slots: int
    ping_sec: int = 30

    def prepare(self, request: ChatRequest) -> tuple[Prompt, Generation]:
        """The prompt and the generation state of a request. Runs in a worker thread."""
        messages = request.messages
        has_xgrammar = getattr(self.grammars, "_compiler", None) is not None
        if request.schema is not None and not has_xgrammar:
            messages = _inject_json_fallback(messages, request.schema)
        try:
            prompt = self.chat.render(messages, request.tools, enable_thinking=request.enable_thinking,
                                      reasoning_effort=request.reasoning_effort,
                                      preserve_thinking=request.preserve_thinking)
        except ChatFormatError as err:
            raise RequestError(str(err)) from err
        n_prompt = len(prompt.tokens)
        # llama.cpp: the check in tools/server/server-context.cpp:4090-4098, the two extra fields of the error
        # object in tools/server/server-task.cpp:1560-1567.
        if n_prompt >= self.n_ctx:
            raise RequestError(f"request ({n_prompt} tokens) exceeds the available context size "
                               f"({self.n_ctx} tokens), try increasing it", 400, "exceed_context_size_error",
                               n_prompt_tokens=n_prompt, n_ctx=self.n_ctx)
        grammar = None
        if request.schema is not None and has_xgrammar:
            try:
                grammar = self.grammars.session(request.schema, prompt.prefill)
            except GrammarError as err:
                raise RequestError(str(err)) from err
        generation = Generation(self.tokenizer, prompt, request.sampler, n_ctx=self.n_ctx,
                                max_tokens=request.max_tokens, grammar=grammar,
                                budget_tokens=request.budget_tokens, budget_message=request.budget_message,
                                tools=request.tools)
        return prompt, generation


def _message_text(msg: dict) -> str:
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict) and isinstance(p.get("text"), str))
    return ""


def _inject_json_fallback(messages: list, schema: dict) -> list:
    """When `xgrammar` is not installed (air-gapped x86_64 venv without torch), serve `response_format`
    (`json_object` / `json_schema`) via prompt guidance in the leading system turn instead of HTTP 400,
    preserving static system prefixes for SnapshotTree reuse."""
    is_generic_obj = schema == {"type": "object"}
    joined = "\n".join(_message_text(m) for m in messages if isinstance(m, dict))
    if is_generic_obj:
        if "json" in joined.lower():
            return messages
        cue = "Answer with one valid JSON object only, with no surrounding prose."
    else:
        schema_str = dumps(schema)
        if schema_str in joined:
            return messages
        cue = ("Answer with only one JSON object that matches this schema "
               f"(leave out fields that do not apply):\n{schema_str}")
    out = [dict(m) if isinstance(m, dict) else m for m in messages]
    for i, m in enumerate(out):
        if isinstance(m, dict) and m.get("role") in ("system", "developer") and isinstance(m.get("content"), str):
            out[i] = {**m, "content": f"{m['content']}\n\n{cue}" if m["content"] else cue}
            return out
    return [{"role": "system", "content": cue}, *out]


class _NotReady(Exception):
    """The engine is not loaded (yet)."""


class WireJSON(Response):
    """A JSON answer in llama.cpp's form."""

    def __init__(self, content: Any, status_code: int = 200):
        super().__init__(dumps(content).encode("utf-8"), status_code=status_code,
                         media_type="application/json; charset=utf-8")


def _error(code: int, message: str, kind: str, **extra: Any) -> WireJSON:
    return WireJSON(error_object(code, message, kind, **extra), status_code=code)


class Events:
    """The events that the scheduler sends for one request, as the endpoint reads them.

    The connection is looked at every DISCONNECT_POLL_SEC seconds. This also happens while events come one
    after the other: a slot that generates sends an event for each token.
    """

    def __init__(self, request: Request, queue: asyncio.Queue):
        self.request = request
        self.queue = queue
        self.checked = time.monotonic()

    async def next(self, ping_sec: float = 0) -> Any:
        """The next event. None: the client has gone away. `_PING`: no event came for `ping_sec` seconds
        (0 or less: never)."""
        start = time.monotonic()
        while True:
            now = time.monotonic()
            if now - self.checked >= DISCONNECT_POLL_SEC:
                self.checked = now
                if await self.request.is_disconnected():
                    return None
            if ping_sec > 0 and now - start > ping_sec:
                return _PING
            try:
                return await asyncio.wait_for(self.queue.get(), DISCONNECT_POLL_SEC)
            except asyncio.TimeoutError:
                pass


def build_app(server: Server) -> FastAPI:
    """The FastAPI application. The scheduler is started with the application and stopped with it."""
    scheduler = server.scheduler

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        scheduler.start()
        try:
            yield
        finally:
            await asyncio.to_thread(scheduler.stop)

    async def ready() -> None:
        if not scheduler.ready.is_set() or scheduler.error is not None:
            raise _NotReady()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.server = server
    guarded = [Depends(ready)]

    @app.exception_handler(_NotReady)
    async def not_ready(request: Request, exc: _NotReady) -> Response:
        if scheduler.error is not None:
            return _error(500, f"the engine could not be loaded: {scheduler.error}", "server_error")
        return _error(503, "Loading model", "unavailable_error")

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> Response:
        kind = "not_found_error" if exc.status_code == 404 else "invalid_request_error"
        return _error(exc.status_code, str(exc.detail), kind)

    @app.exception_handler(Exception)
    async def any_error(request: Request, exc: Exception) -> Response:
        return _error(500, f"{type(exc).__name__}: {exc}", "server_error")

    @app.get("/health", dependencies=guarded)
    @app.get("/v1/health", dependencies=guarded)
    async def health() -> Response:
        return WireJSON({"status": "ok"})

    @app.get("/props", dependencies=guarded)
    @app.get("/v1/props", dependencies=guarded)
    async def props() -> Response:
        defaults = SamplerParams()
        return WireJSON({
            "default_generation_settings": {
                "n_ctx": server.n_ctx,
                "params": {"n_predict": -1, "seed": 0xFFFFFFFF, "temperature": defaults.temperature,
                           "top_k": defaults.top_k, "top_p": defaults.top_p, "min_p": defaults.min_p,
                           "repeat_last_n": defaults.repeat_last_n, "repeat_penalty": defaults.repeat_penalty,
                           "presence_penalty": defaults.presence_penalty,
                           "frequency_penalty": defaults.frequency_penalty},
            },
            "total_slots": server.n_slots,
            "model_alias": server.alias,
            "model_path": server.model_path,
            "modalities": {"vision": False, "video": False, "audio": False},
            "endpoint_slots": True,
            "endpoint_props": False,
            "endpoint_metrics": False,
            "chat_template_caps": {
                "supports_string_content": True, "supports_typed_content": True, "supports_tools": True,
                "supports_tool_calls": True, "supports_parallel_tool_calls": True,
                "supports_system_role": True, "supports_preserve_reasoning": True,
                "supports_reasoning_effort": True, "supports_object_arguments": True,
                "reasoning_effort_levels": list(EFFORT_LEVELS),
            },
            "chat_format": server.chat.name,
            "bos_token": "",
            "eos_token": server.tokenizer.eos_token,
            "build_info": SYSTEM_FINGERPRINT,
            "is_sleeping": False,
        })

    @app.get("/slots", dependencies=guarded)
    @app.get("/v1/slots", dependencies=guarded)
    async def slots(request: Request) -> Response:
        if request.query_params.get("fail_on_no_slot") and scheduler.n_idle() == 0:
            return _error(503, "no slot available", "unavailable_error")
        return WireJSON(scheduler.slots_view())

    def _model_entry() -> dict[str, Any]:
        return {"id": server.alias, "object": "model", "created": int(time.time()), "owned_by": "qwen4-lite",
                "meta": {"n_vocab": server.tokenizer.n_vocab, "n_ctx": server.n_ctx}}

    @app.get("/v1/models", dependencies=guarded)
    @app.get("/models", dependencies=guarded)
    async def models() -> Response:
        return WireJSON({"object": "list", "data": [_model_entry()]})

    @app.get("/v1/models/{model_id}", dependencies=guarded)
    @app.get("/models/{model_id}", dependencies=guarded)
    async def model_detail(model_id: str) -> Response:
        entry = _model_entry()
        if model_id != server.alias:
            entry = {**entry, "id": server.alias, "requested_id": model_id}
        return WireJSON(entry)

    @app.post("/tokenize", dependencies=guarded)
    @app.post("/v1/tokenize", dependencies=guarded)
    async def tokenize(request: Request) -> Response:
        try:
            body = await request.json()
        except Exception:
            return _error(400, "the request body is not valid JSON", "invalid_request_error")
        if not isinstance(body, dict) or "content" not in body:
            return WireJSON({"tokens": []})
        tok = server.tokenizer
        try:
            tokens = tok.tokenize_mixed(body["content"], parse_special=bool(body.get("parse_special", True)))
        except (ValueError, TypeError) as err:
            return _error(400, str(err), "invalid_request_error")
        if any(not 0 <= t < tok.n_vocab for t in tokens):
            return _error(400, "a token id is out of range", "invalid_request_error")
        if not body.get("with_pieces", False):
            return WireJSON({"tokens": tokens})
        pieces = []
        for token in tokens:
            raw = tok.token_bytes(token)
            try:
                piece: Any = raw.decode("utf-8")
            except UnicodeDecodeError:
                piece = list(raw)                           # not valid UTF-8 alone: the byte values
            pieces.append({"id": token, "piece": piece})
        return WireJSON({"tokens": pieces})

    @app.post("/v1/chat/completions", dependencies=guarded)
    @app.post("/chat/completions", dependencies=guarded)
    async def chat(request: Request) -> Response:
        try:
            body = await request.json()
        except Exception:
            return _error(400, "the request body is not valid JSON", "invalid_request_error")
        try:
            req = parse_chat_request(body)
            prompt, generation = await asyncio.to_thread(server.prepare, req)
        except RequestError as err:
            return _error(err.code, str(err), err.kind, **err.extra)

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        task = Task(prompt, generation, lambda event: loop.call_soon_threadsafe(queue.put_nowait, event),
                    id_slot=req.id_slot, cache_prompt=req.cache_prompt,
                    progress=req.stream and req.return_progress, info=req.shown())
        try:
            scheduler.submit(task)
        except RuntimeError as err:
            return _error(503, str(err), "unavailable_error")
        reply = Reply(server.alias)
        events = Events(request, queue)

        if not req.stream:
            try:
                while True:
                    event = await events.next()
                    if event is None:
                        return Response(status_code=499)    # nobody reads this answer
                    if isinstance(event, Failed):
                        return _error(event.code, event.message, event.kind, **event.extra)
                    if isinstance(event, Done):
                        return WireJSON(reply.completion(event, generation.parser))
            finally:
                scheduler.cancel(task)

        # A stream: wait until the slot starts on the prompt, so that an error before that is a plain HTTP
        # error.
        try:
            first = await events.next()
        except BaseException:
            scheduler.cancel(task)
            raise
        if first is None or isinstance(first, Failed):
            scheduler.cancel(task)
            if first is None:
                return Response(status_code=499)
            return _error(first.code, first.message, first.kind, **first.extra)
        ping_sec = server.ping_sec if req.ping_sec is None else req.ping_sec

        async def lines() -> AsyncIterator[bytes]:
            try:
                event: Any = first
                while True:
                    if isinstance(event, Progress):
                        yield sse(reply.progress_chunk(event))
                    elif isinstance(event, Pieces):
                        for chunk in reply.piece_chunks(event):
                            yield sse(chunk)
                    elif isinstance(event, Done):
                        for chunk in reply.final_chunks(event, req.include_usage):
                            yield sse(chunk)
                        yield SSE_DONE
                        return
                    elif isinstance(event, Failed):
                        yield sse(error_object(event.code, event.message, event.kind, **event.extra))
                        return
                    elif not isinstance(event, Started):
                        raise TypeError(f"unexpected event {event!r}")
                    event = await events.next(ping_sec)
                    while event is _PING:
                        yield SSE_PING
                        event = await events.next(ping_sec)
                    if event is None:
                        return
            finally:
                scheduler.cancel(task)

        return StreamingResponse(lines(), media_type="text/event-stream")

    return app
