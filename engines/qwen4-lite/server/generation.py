"""The generation state of one request: sampler, grammar, thinking budget, output parser and limits.

`Generation.next_token` does for one token what llama.cpp (commit 3a4d30417d94) does between two decode
calls. The scheduler calls it once for each output token, with the logits for that token. It makes no
difference whether the logits come from a single step or from a verified draft block: every state here moves
one token at a time, so both ways give the same tokens.

Order inside one call:
  1. `common_sampler_sample` (`common/sampling.cpp:614-696`): the thinking budget limits the logits first
     (line 652), then the sampler chain picks a token (658); the grammar is asked about this one token
     (666-677); after a "no" the pick is made again with the grammar's mask applied before the chain (679-693).
  2. `common_sampler_accept` (`common/sampling.cpp:484-516`): the budget takes the token (494-495), then the
     grammar (509-511), then the chain (513).
  3. `process_token` (`tools/server/server-context.cpp:2134-2261`): the text goes out; then the stop rules,
     in this order, the last one that holds wins: the context is full when the slot's tokens plus one reach
     `n_ctx` (2185-2192); the token limit `max_tokens` is reached (2195-2200); the token ends the output
     (2251-2256).

Before the first token (`common/sampling.cpp:290-335`): the grammar and the budget take the think prefill of
the prompt, and the chain takes the prompt tokens for the penalties
(`tools/server/server-context.cpp:489-511`).

A token that ends the output is counted (`usage.completion_tokens`) and gives no text. It is never put into
the engine. `max_tokens` 0 still gives one token: llama.cpp checks the limit only after a token
(`tools/server/server-context.cpp:2195`).
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .budget import ReasoningBudget
from .chatformat import Prompt
from .grammar import GrammarSession
from .parser import OutputParser
from .sampler import Sampler, SamplerParams, SamplingError
from .tokenizer import Tokenizer


def make_budget(tokenizer: Tokenizer, budget_tokens: int, message: str, prefill: list[int]) -> ReasoningBudget | None:
    """The thinking budget of a request, or None when `budget_tokens` is negative (no limit).

    As llama.cpp sets it up: it starts at the think start tag and ends at the end tag; when the budget is
    used up, the tokens of `message` and then the end tag are forced
    (`tools/server/server-schema.cpp:355-400`, the text is tokenized with special tokens parsed). It exists
    only for a budget of 0 or more, and it takes the prefill tokens first (`common/sampling.cpp:322-335`).
    """
    if budget_tokens < 0:
        return None
    forced = (tokenizer.tokenize_segment(message, allow_special=True) if message else []) + [tokenizer.think_close]
    budget = ReasoningBudget([[tokenizer.think_open]], [[tokenizer.think_close]], forced, budget_tokens,
                             piece=tokenizer.plain_piece)
    for token in prefill:
        budget.accept(token)
    return budget


class Generation:
    """Everything that decides the next token of one request, and what its text becomes.

    prompt          the rendered prompt (its prefill starts the grammar, the budget and the parser)
    params          the sampling values
    n_ctx           tokens that the slot can hold
    max_tokens      most tokens to generate; -1: until the context is full
    grammar         the grammar session of a `response_format`, already past the prefill, or None
    budget_tokens   most tokens in a thinking block; -1: no limit
    budget_message  text that is forced before the end tag when the budget is used up
    tools           the `tools` of the request, or None when tool calls are not parsed
    """

    def __init__(self, tokenizer: Tokenizer, prompt: Prompt, params: SamplerParams, *, n_ctx: int,
                 max_tokens: int = -1, grammar: GrammarSession | None = None, budget_tokens: int = -1,
                 budget_message: str = "", tools: list[Any] | None = None):
        self._eog = tokenizer.eog_ids
        self.n_ctx = n_ctx
        self.max_tokens = max_tokens
        self.sampler = Sampler(params, tokenizer.n_vocab)
        for token in prompt.tokens[-max(params.repeat_last_n, 0):] if params.repeat_last_n > 0 else []:
            self.sampler.accept(token)
        self._banned: tuple[int, ...] = () if tools else (tokenizer.tool_call_open,)
        self.grammar = grammar
        self.budget = make_budget(tokenizer, budget_tokens, budget_message, prompt.prefill)
        self.parser = OutputParser(tokenizer, tools, answer_is_json=grammar is not None,
                                   allow_tool_calls=bool(tools))
        self.parser.start(prompt.prefill)
        self.tokens: list[int] = []
        """The tokens sampled so far, the one that ended the output included."""
        self.stop: str | None = None
        """None while the output goes on; "eos": the model ended it; "limit": `max_tokens` or the context."""

    @property
    def n_decoded(self) -> int:
        """How many tokens were sampled."""
        return len(self.tokens)

    @property
    def finish_reason(self) -> str:
        """The OpenAI finish reason (`tools/server/server-task.cpp:407-416`): "length" unless the model
        ended the output; then "tool_calls" when it called a tool, else "stop"."""
        if self.stop != "eos":
            return "length"
        return "tool_calls" if self.parser.tool_calls else "stop"

    def forced_tokens(self, limit: int) -> list[int]:
        """Up to `limit` deterministic grammar-forced tokens for jump-forward drafting (empty if unavailable)."""
        if self.grammar is None or self.stop is not None or limit <= 0:
            return []
        if self.budget is not None and self.budget.forced_token() is not None:
            return []
        return self.grammar.forced_tokens(limit)

    def next_token(self, logits: np.ndarray, n_held: int) -> tuple[int, list[dict]]:
        """Pick the next token from `logits` and advance every state with it.

        n_held  tokens that the slot holds when this token is picked (the token itself is not one of them)

        Returns (token, pieces): the pieces are the stream deltas that this token completes (see
        `OutputParser`). Afterwards `stop` says whether the output has ended.
        """
        if self.stop is not None:
            raise RuntimeError("the output has already ended")
        forced = self.budget.forced_token() if self.budget is not None else None
        token, rest = self.sampler.sample(logits, only=forced, banned=self._banned)
        if self.grammar is not None and not self.grammar.try_accept(token):
            token, _ = self.sampler.sample(logits, only=forced, allowed=self.grammar.allowed(),
                                           banned=self._banned, reuse=rest)
            if not self.grammar.try_accept(token):
                raise SamplingError(f"the grammar allows token {token} and then does not accept it")
        if self.budget is not None:
            self.budget.accept(token)
        self.sampler.accept(token)
        self.tokens.append(token)

        ends = token in self._eog
        pieces = [] if ends else self.parser.feed(token)
        if n_held + 1 >= self.n_ctx:
            self.stop = "limit"
        if 0 <= self.max_tokens <= len(self.tokens):
            self.stop = "limit"
        if ends:
            self.stop = "eos"
        if self.stop is not None:
            pieces = pieces + self.parser.finish()
        return token, pieces
