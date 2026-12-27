"""Structured output: `response_format` as a token mask, through xgrammar.

How llama.cpp (commit 3a4d30417d94) treats a `response_format`, and what is copied here:

  * Which schema applies (`tools/server/server-common.cpp:1608-1637`): `json_object` uses
    `response_format.schema`, else any object; `json_schema` uses `response_format.json_schema.schema`
    (or `response_format.schema`); an empty schema means `{"type": "object"}`; another type than `text` is
    an error. With tools in the request it is an error (`tools/server/server-common.cpp:1710-1718`).
  * The grammar covers the whole output, and the thinking part of it accepts anything
    (`common/chat-auto-parser-generator.cpp:133-139` and `151-170`): reasoning up to the end tag, then
    `space`, then the JSON value with `space` on both sides. The grammar first takes the tokens that the
    prompt already wrote (`common/sampling.cpp:306-320`), so with thinking off it starts at the answer.
    `space` is `| " " | "\\n"{1,2} [ \\t]{0,20}` (`common/json-schema-to-grammar.cpp:232`).
  * A token that ends the output is allowed only where the grammar can end
    (`src/llama-grammar.cpp:1687-1708`); a token whose text is empty or starts with a NUL byte is never
    allowed (`src/llama-grammar.cpp:1709-1710`).
  * The sampler picks a token first and asks the grammar about this one token; only after a "no" the mask
    of all tokens is built (`common/sampling.cpp:666-693`). `GrammarSession.try_accept` and
    `GrammarSession.allowed` are these two steps.

Different from llama.cpp:
  * The JSON grammar is xgrammar's (strict mode: the properties in the order of the schema, no other
    property), not llama.cpp's own conversion of the schema. White space between JSON elements is limited
    to 22 characters, the length that llama.cpp's `space` rule allows.
  * llama.cpp also accepts the answer inside a "```json" fence (`chat-auto-parser-generator.cpp:136`).
    Here the JSON value must come directly.
  * In the answer no special token is allowed, except a token that ends the output where the JSON value is
    complete. (xgrammar and llama.cpp both accept the NAME of a special token as text inside a JSON string.)
"""
from __future__ import annotations

import json
import os
import threading
from typing import Any

import numpy as np
try:
    import xgrammar as xgr
except ImportError:
    xgr = None  # optional on air-gapped x86_64 servers without torch; free-text & thinking work without it

from .tokenizer import Tokenizer

MAX_WHITESPACE = 22
_SPACE_EBNF = r'''root ::= "" | " " | ("\n" | "\n\n") [ \t]{0,20}'''
_COMPACT_SPACE_EBNF = r'''root ::= "" | " "'''


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


class GrammarError(ValueError):
    """The `response_format` of a request cannot be used."""


def response_schema(response_format: Any) -> dict | None:
    """The JSON schema that a `response_format` asks for; None when the answer is free text.
    Port of `tools/server/server-common.cpp:1608-1637`."""
    if response_format is None:
        return None
    if not isinstance(response_format, dict):
        raise GrammarError("response_format must be an object")
    kind = response_format.get("type", "")
    if not isinstance(kind, str):
        raise GrammarError("response_format type must be a string")
    if kind == "json_object":
        schema = response_format.get("schema", {})
    elif kind == "json_schema":
        if "json_schema" in response_format:
            wrapper = response_format["json_schema"]
            schema = wrapper.get("schema", {}) if isinstance(wrapper, dict) else {}
        else:
            schema = response_format.get("schema", {})
    elif kind in ("", "text"):
        return None
    else:
        raise GrammarError('response_format type must be one of "text", "json_object" or "json_schema", '
                           f"but got: {kind}")
    if not isinstance(schema, dict):
        raise GrammarError("the schema of response_format must be an object")
    return schema if schema else {"type": "object"}


class Grammars:
    """Compiles schemas for one tokenizer and keeps the results. Safe to call from several threads."""

    def __init__(self, tokenizer: Tokenizer, max_threads: int = 4, cache_size: int = 64, *,
                 compact_json: bool | None = None):
        self.tokenizer = tokenizer
        self.n_vocab = tokenizer.n_vocab
        self.n_base = tokenizer.n_base
        self.eog = sorted(tokenizer.eog_ids)
        self.compact_json = _env_bool("Q4_COMPACT_JSON", False) if compact_json is None else bool(compact_json)
        vocab = tokenizer.vocab_bytes()
        if xgr is not None:
            info = xgr.TokenizerInfo(vocab, vocab_type=xgr.VocabType.RAW, stop_token_ids=self.eog)
            self._compiler = xgr.GrammarCompiler(info, max_threads=max_threads)
            self._space = xgr.Grammar.from_ebnf(_SPACE_EBNF)
            self._compact_space = xgr.Grammar.from_ebnf(_COMPACT_SPACE_EBNF)
            n_words = int(xgr.get_bitmask_shape(1, self.n_vocab)[-1])
        else:
            self._compiler = None
            self._space = None
            self._compact_space = None
            n_words = (self.n_vocab + 31) // 32
        self._cache: dict[str, Any] = {}
        self._cache_size = cache_size
        self._lock = threading.Lock()
        # While the model thinks, every token is allowed but: the tokens that end the output, and tokens
        # whose bytes are empty or start with NUL.
        self.thinking_mask = np.array([bool(piece) and piece[0] != 0 for piece in vocab], dtype=bool)
        self.thinking_mask[self.eog] = False
        self.thinking_mask.setflags(write=False)
        # Precomputed uint32 mask for fast deterministic single-token detection in answer mode:
        # base tokens [0, n_base) + eog_ids allowed, other special slots and padding bits zeroed.
        mask_bits = np.zeros(n_words * 32, dtype=bool)
        mask_bits[:self.n_base] = True
        mask_bits[self.eog] = True
        self._answer_mask_u32 = np.packbits(mask_bits, bitorder="little").view(np.uint32).copy()
        self._answer_mask_u32.setflags(write=False)

    def compile(self, schema: dict) -> Any:
        """The compiled grammar `space space <JSON value of the schema> space` (or compact variant)."""
        if xgr is None or self._compiler is None:
            raise GrammarError("xgrammar is not installed; constrained response_format schemas require xgrammar")
        key = json.dumps(schema, ensure_ascii=False)        # the order of the properties is part of the key
        with self._lock:
            found = self._cache.get(key)
            if found is not None:
                return found
            try:
                if self.compact_json:
                    value = xgr.Grammar.from_json_schema(key, strict_mode=True, max_whitespace_cnt=1)
                    grammar = xgr.Grammar.concat(self._compact_space, value, self._compact_space)
                else:
                    value = xgr.Grammar.from_json_schema(key, strict_mode=True, max_whitespace_cnt=MAX_WHITESPACE)
                    grammar = xgr.Grammar.concat(self._space, self._space, value, self._space)
                compiled = self._compiler.compile_grammar(grammar)
            except Exception as err:                         # xgrammar raises RuntimeError for a bad schema
                raise GrammarError(f"the JSON schema cannot be used: {err}") from err
            if len(self._cache) >= self._cache_size:
                self._cache.pop(next(iter(self._cache)))
            self._cache[key] = compiled
            return compiled

    def session(self, schema: dict, prefill: list[int]) -> "GrammarSession":
        """A session for one request. `prefill`: the think tokens that the prompt already wrote."""
        session = GrammarSession(self, self.compile(schema))
        for token in prefill:
            if not session.try_accept(token):
                raise GrammarError("the grammar does not accept the prompt's think prefill")
        return session


class GrammarSession:
    """The grammar state of one request. It has two parts: the thinking block, which accepts anything, and
    the answer, which follows the JSON grammar. The first token of the output decides: `<think>` opens the
    thinking block, and `</think>` ends it."""

    def __init__(self, grammars: Grammars, compiled: Any):
        self._g = grammars
        self._matcher = xgr.GrammarMatcher(compiled)
        self._bitmask = np.zeros(xgr.get_bitmask_shape(1, grammars.n_vocab), dtype=np.int32)
        self._n = 0
        self.thinking = False

    def try_accept(self, token: int) -> bool:
        """Advance with `token` when the grammar allows it here. Returns False, with no change, when not."""
        g = self._g
        tok = g.tokenizer
        first = self._n == 0
        if self.thinking:
            if token == tok.think_close:
                self.thinking = False
            elif not g.thinking_mask[token]:
                return False
        elif first and token == tok.think_open:
            self.thinking = True
        elif token >= g.n_base and token not in tok.eog_ids:
            return False
        elif not self._matcher.accept_token(token):
            return False
        self._n += 1
        return True

    def allowed(self) -> np.ndarray:
        """bool array [n_vocab]: the tokens that the grammar allows next. The caller must not write into it."""
        g = self._g
        if self.thinking:
            return g.thinking_mask
        self._matcher.fill_next_token_bitmask(self._bitmask)
        bits = np.unpackbits(self._bitmask.view(np.uint8), bitorder="little")[:g.n_vocab].astype(bool)
        ends = bits[g.eog]
        bits[g.n_base:] = False
        bits[g.eog] = ends
        return bits

    def _single_allowed(self) -> int | None:
        """Return the unique allowed token id if exactly 1 answer token is valid, else None."""
        self._matcher.fill_next_token_bitmask(self._bitmask)
        words = self._bitmask.ravel().view(np.uint32) & self._g._answer_mask_u32
        nz = np.flatnonzero(words)
        if len(nz) != 1:
            return None
        idx = int(nz[0])
        w = int(words[idx])
        if w & (w - 1):
            return None
        return idx * 32 + (w.bit_length() - 1)

    def forced_tokens(self, limit: int) -> list[int]:
        """Up to `limit` deterministic tokens forced by the grammar right now (non-EOG, bit-exact)."""
        if self.thinking or limit <= 0 or self.finished or not hasattr(self._matcher, "rollback"):
            return []
        eog = self._g.tokenizer.eog_ids
        out: list[int] = []
        for _ in range(limit):
            tok = self._single_allowed()
            if tok is None or tok in eog or not self._matcher.accept_token(tok):
                break
            out.append(tok)
        if out:
            self._matcher.rollback(len(out))
        return out

    @property
    def finished(self) -> bool:
        """True after a token that ends the output was accepted."""
        return self._matcher.is_terminated()
