"""A fake engine for tests and for trying the server without the model.

It holds no model. The logits of a slot are pseudo-random numbers that depend on the whole token history of
the slot and on nothing else, so the same history always gives the same logits: in a batch or alone, through
`step`, `eval` or `peek`. Pure Python and numpy.
"""
from __future__ import annotations

import threading
import time
from typing import Callable, Mapping, Sequence

import numpy as np

from .engine import MAX_DRAFT, EngineError, SnapshotIndex, TreeSnapshots

_MASK64 = (1 << 64) - 1
_MUL = 6364136223846793005
_ADD = 1442695040888963407

Script = Callable[[Sequence[int]], Mapping[int, float] | None]
"""A function from the token history of a slot to extra logits (token -> number that is added)."""


def _mix(state: int, token: int) -> int:
    """The history hash after one more token."""
    state = (state ^ (token + 0x9E3779B97F4A7C15)) & _MASK64
    state = (state * _MUL + _ADD) & _MASK64
    return state ^ (state >> 29)


class TurnScript:
    """A script that makes the fake engine write planned tokens in the newest assistant turn.

    turn_start  the token that opens a turn (`<|im_start|>`); the newest one in the history counts
    skip        how many tokens after it belong to the prompt (the role header and the think prefill)
    plan        the tokens to write after those, in order
    then        token -> bias that applies after the plan (for example the end token)
    """

    def __init__(self, turn_start: int, skip: int, plan: Sequence[int], then: Mapping[int, float] | None = None,
                 bias: float = 80.0):
        self.turn_start, self.skip, self.plan, self.then, self.bias = turn_start, skip, list(plan), then, bias

    def position(self, history: Sequence[int]) -> int:
        """How many tokens the newest turn holds after its `skip` prompt tokens (negative: still in them)."""
        for i in range(len(history) - 1, -1, -1):
            if history[i] == self.turn_start:
                return len(history) - i - 1 - self.skip
        return -1

    def __call__(self, history: Sequence[int]) -> Mapping[int, float] | None:
        pos = self.position(history)
        if 0 <= pos < len(self.plan):
            return {self.plan[pos]: self.bias}
        if pos >= len(self.plan):
            return self.then
        return None


class Closers(TurnScript):
    """A script that pushes the output toward its end: the bias of the `closers` tokens grows with each
    token of the newest turn. With a grammar this closes strings, lists and objects and then ends the output."""

    def __init__(self, turn_start: int, skip: int, closers: Sequence[int], rate: float = 0.5, start: int = 0):
        super().__init__(turn_start, skip, [])
        self.closers, self.rate, self.start = list(closers), rate, start

    def __call__(self, history: Sequence[int]) -> Mapping[int, float] | None:
        pos = self.position(history) - self.start
        if pos <= 0:
            return None
        return {t: self.rate * pos for t in self.closers}


class FakeEngine:
    """Deterministic stand-in for a model engine (see `server.engine.Engine`).

    n_vocab, n_ctx, n_slots   the sizes
    seed                      changes the logits
    allowed                   token ids that get normal logits; every other token is 40 lower. None: all.
    script                    extra logits from the history (see `Script`)
    draft_len                 `draft` proposes this many tokens at most (0: no draft)
    draft_agree               each proposed token is the greedy next token with this probability; else it
                              is another token. The choice depends on the history only.
    draft_empty               `draft` returns nothing with this probability
    max_marks                 snapshots kept for each slot (without `snapshot_mem`)
    snapshot_mem              > 0: the snapshot tree of the engine (`server.engine.TreeSnapshots`) with this budget in
                              bytes, in place of `max_marks` snapshots per slot; `restore` can then go to the snapshot
                              of another prompt
    snapshot_exact            the tree treats two snapshots of the same tokens as equal (`SnapshotTree.exact`)
    snapshot_light, snapshot_token_bytes
                              the bytes that the tree counts for a snapshot: `snapshot_light` for its state and
                              `snapshot_token_bytes` for each token of its rows (default: the real model's 65.9 MB
                              and 21,120 bytes, divided by 1,000)
    delay_step, delay_eval_token, delay_peek, delay_draft
                              seconds that a call sleeps (for scheduler tests); `delay_eval_token` is for
                              each token of an `eval` call
    """

    def __init__(self, n_vocab: int, n_ctx: int = 16384, n_slots: int = 5, *, seed: int = 0,
                 allowed: Sequence[int] | None = None, script: Script | None = None,
                 draft_len: int = 0, draft_agree: float = 0.8, draft_empty: float = 0.0, max_marks: int = 4,
                 snapshot_mem: int = 0, snapshot_exact: bool = True, snapshot_light: int = 65_900,
                 snapshot_token_bytes: int = 21,
                 delay_step: float = 0.0, delay_eval_token: float = 0.0, delay_peek: float = 0.0,
                 delay_draft: float = 0.0):
        if draft_len > MAX_DRAFT:
            raise ValueError(f"draft_len can be {MAX_DRAFT} at most")
        self.n_vocab, self.n_ctx, self.n_slots = n_vocab, n_ctx, n_slots
        rng = np.random.default_rng(seed)
        self._noise_a = (rng.standard_normal(n_vocab) * 3.0).astype(np.float32)
        self._noise_b = (rng.standard_normal(n_vocab) * 1.5).astype(np.float32)
        self._bias: np.ndarray | None = None
        if allowed is not None:
            self._bias = np.full(n_vocab, -40.0, dtype=np.float32)
            self._bias[np.asarray(list(allowed), dtype=np.int64)] = 0.0
        self.script = script
        self.draft_len, self.draft_agree, self.draft_empty = draft_len, draft_agree, draft_empty
        self.delay_step, self.delay_eval_token = delay_step, delay_eval_token
        self.delay_peek, self.delay_draft = delay_peek, delay_draft

        self._tokens: list[list[int]] = [[] for _ in range(n_slots)]
        self._hash: list[int] = [seed & _MASK64] * n_slots
        self._seed_hash = seed & _MASK64
        self._logits: list[np.ndarray | None] = [None] * n_slots
        self._marks = [SnapshotIndex(max_marks) for _ in range(n_slots)]
        self.snapshot_light, self.snapshot_token_bytes = snapshot_light, snapshot_token_bytes
        self.tree: TreeSnapshots | None = None
        if snapshot_mem > 0:
            self.tree = TreeSnapshots(n_slots, snapshot_mem, self._tree_sizes, self._tree_save, self._tree_load,
                                      self._tree_reset, exact=snapshot_exact)
        self._pending: list[tuple[list[int], list[int], np.ndarray] | None] = [None] * n_slots

        self.calls: list[tuple] = []
        """A log of every call, for tests: ("step", ((slot, token), ...)), ("eval", slot, n),
        ("rewind", slot, n_keep, result), ("restore", slot, n_max, result), ("mark", slot, position),
        ("draft", slot, anchor, n),
        ("peek", slot, n), ("commit", slot, k)."""
        self._thread: int | None = None
        self.closed = False

    # ---- helpers -----------------------------------------------------------------------------------------

    def _enter(self) -> None:
        """Every call must come from one thread."""
        ident = threading.get_ident()
        if self._thread is None:
            self._thread = ident
        elif self._thread != ident:
            raise EngineError("the engine was called from a second thread")
        if self.closed:
            raise EngineError("the engine is closed")

    def _check_slot(self, slot: int) -> None:
        if not 0 <= slot < self.n_slots:
            raise EngineError(f"no slot {slot}")

    def _check_tokens(self, tokens: Sequence[int]) -> None:
        for t in tokens:
            if not 0 <= t < self.n_vocab:
                raise EngineError(f"token {t} is out of range")

    def _make_logits(self, state: int, history: Sequence[int]) -> np.ndarray:
        """The logits for a history with hash `state`."""
        out = np.roll(self._noise_a, state % self.n_vocab) + np.roll(self._noise_b, (state >> 20) % self.n_vocab)
        if self._bias is not None:
            out += self._bias
        if self.script is not None:
            extra = self.script(history)
            if extra:
                for token, value in extra.items():
                    out[token] += np.float32(value)
        return out

    # ---- the Engine interface ----------------------------------------------------------------------------

    def tokens(self, slot: int) -> list[int]:
        self._enter()
        self._check_slot(slot)
        return list(self._tokens[slot])

    def rewind(self, slot: int, n_keep: int) -> int:
        self._enter()
        self._check_slot(slot)
        self._pending[slot] = None
        held = self._tokens[slot]
        if n_keep >= len(held):
            self.calls.append(("rewind", slot, n_keep, len(held)))
            return len(held)
        if self.tree is not None:
            position = self.tree.restore(slot, held, list(held), max(n_keep, 0), max(n_keep, 0))
            self.calls.append(("rewind", slot, n_keep, position))
            return position
        position, payload = self._marks[slot].restore(max(n_keep, 0))
        del held[position:]
        self._hash[slot] = payload if payload is not None else self._seed_hash
        self._logits[slot] = None
        self.calls.append(("rewind", slot, n_keep, position))
        return position

    def eval(self, slot: int, tokens: Sequence[int]) -> None:
        self._enter()
        self._check_slot(slot)
        tokens = list(tokens)
        if not tokens:
            raise EngineError("eval needs at least one token")
        self._check_tokens(tokens)
        held = self._tokens[slot]
        if len(held) + len(tokens) > self.n_ctx:
            raise EngineError(f"slot {slot}: {len(held)} + {len(tokens)} tokens do not fit in {self.n_ctx}")
        self._pending[slot] = None
        if self.delay_eval_token:
            time.sleep(self.delay_eval_token * len(tokens))
        state = self._hash[slot]
        for t in tokens:
            state = _mix(state, t)
        held.extend(tokens)
        self._hash[slot] = state
        self._logits[slot] = self._make_logits(state, held)
        self.calls.append(("eval", slot, len(tokens)))

    def mark(self, slot: int) -> bool:
        self._enter()
        self._check_slot(slot)
        position = len(self._tokens[slot])
        if self.tree is not None:
            ok = self.tree.mark(slot, self._tokens[slot]) is not None
        else:
            ok = self._marks[slot].add(position, self._hash[slot])
        self.calls.append(("mark", slot, position))
        return ok

    def pin(self, slot: int) -> None:
        """The snapshot just taken at the slot's position is a prefix that prompts share (`TreeSnapshots.pin`)."""
        if self.tree is not None:
            self.tree.pin(slot, len(self._tokens[slot]))

    def marks(self, slot: int) -> list[int]:
        """Positions of the slot that have a snapshot (for tests)."""
        if self.tree is not None:
            return self.tree.positions(self._tokens[slot])
        return self._marks[slot].positions()

    # ---- the snapshot tree (snapshot_mem > 0) ------------------------------------------------------------

    def restore(self, slot: int, tokens: Sequence[int], n_max: int, live_max: int | None = None) -> int:
        """The slot goes to the longest prefix of `tokens` (at most `n_max` tokens) that it holds or that a
        snapshot holds (`TreeSnapshots.restore`; its own tokens count only up to `live_max`). Returns the position.
        Without the tree: `rewind` to the common prefix."""
        self._enter()
        self._check_slot(slot)
        self._pending[slot] = None
        held = self._tokens[slot]
        if self.tree is None:
            n = 0
            while n < min(len(held), len(tokens)) and held[n] == tokens[n]:
                n += 1
            return self.rewind(slot, min(n, n_max))
        position = self.tree.restore(slot, held, list(tokens), n_max, n_max if live_max is None else live_max)
        self.calls.append(("restore", slot, n_max, position))
        return position

    def snapshot_info(self, slot: int) -> dict:
        """What the last `restore` of the slot did and the tree's size (empty without the tree)."""
        if self.tree is None:
            return {}
        return {**self.tree.last[slot], **self.tree.info()}

    def _tree_sizes(self, slot: int, rows_from: int) -> tuple[int, int]:
        return self.snapshot_light, self.snapshot_token_bytes * (len(self._tokens[slot]) - rows_from)

    def _tree_save(self, slot: int, rows_from: int):
        light, rows = self._tree_sizes(slot, rows_from)
        return self._hash[slot], light, None, rows

    def _tree_load(self, slot: int, node, upload) -> None:
        self._tokens[slot] = [int(t) for t in node.tokens()]
        self._hash[slot] = node.light
        self._logits[slot] = None

    def _tree_reset(self, slot: int) -> None:
        self._tokens[slot] = []
        self._hash[slot] = self._seed_hash
        self._logits[slot] = None

    def drop(self, slot: int) -> None:
        self._check_slot(slot)
        self._tree_reset(slot)
        self._pending[slot] = None
        if self.tree is not None:
            self.tree.reset_slot(slot)
        self.calls.append(("drop", slot))

    def held(self, slot: int) -> list[int]:
        """The tokens of the slot (for tests: any thread may call it, and it is not written to `calls`)."""
        return list(self._tokens[slot])

    def logits(self, slot: int) -> np.ndarray:
        self._enter()
        self._check_slot(slot)
        out = self._logits[slot]
        if out is None:
            raise EngineError(f"slot {slot} has no logits: call eval first")
        return out

    def step(self, batch: list[tuple[int, int]]) -> list[np.ndarray]:
        self._enter()
        slots = [slot for slot, _ in batch]
        if len(set(slots)) != len(slots):
            raise EngineError("a slot is twice in one batch")
        for slot, token in batch:
            self._check_slot(slot)
            self._check_tokens([token])
            if len(self._tokens[slot]) + 1 > self.n_ctx:
                raise EngineError(f"slot {slot} is full")
        if self.delay_step:
            time.sleep(self.delay_step)
        out = []
        for slot, token in batch:
            self._pending[slot] = None
            self._tokens[slot].append(token)
            self._hash[slot] = _mix(self._hash[slot], token)
            self._logits[slot] = self._make_logits(self._hash[slot], self._tokens[slot])
            out.append(self._logits[slot])
        self.calls.append(("step", tuple(batch)))
        return out

    def draft(self, slot: int, anchor_token: int, limit: int = MAX_DRAFT) -> list[int]:
        self._enter()
        self._check_slot(slot)
        if self.draft_len <= 0:
            return []
        if self.delay_draft:
            time.sleep(self.delay_draft)
        history = list(self._tokens[slot]) + [anchor_token]
        state = _mix(self._hash[slot], anchor_token)
        proposals: list[int] = []
        if (state >> 7) % 1000 >= self.draft_empty * 1000:
            for _ in range(min(self.draft_len, max(limit, 0))):
                logits = self._make_logits(state, history)
                best = int(np.argmax(logits))
                if (state >> 13) % 1000 >= self.draft_agree * 1000:
                    logits[best] = -np.inf                  # a wrong guess: the second-best token
                    best = int(np.argmax(logits))
                proposals.append(best)
                history.append(best)
                state = _mix(state, best)
        self.calls.append(("draft", slot, anchor_token, len(proposals)))
        return proposals

    def peek(self, slot: int, tokens: Sequence[int]) -> np.ndarray:
        self._enter()
        self._check_slot(slot)
        tokens = list(tokens)
        if not tokens:
            raise EngineError("peek needs at least one token")
        self._check_tokens(tokens)
        if len(self._tokens[slot]) + len(tokens) > self.n_ctx:
            raise EngineError(f"slot {slot}: the block does not fit")
        if self.delay_peek:
            time.sleep(self.delay_peek)
        history = list(self._tokens[slot])
        state = self._hash[slot]
        hashes: list[int] = []
        rows = np.empty((len(tokens), self.n_vocab), dtype=np.float32)
        for i, t in enumerate(tokens):
            state = _mix(state, t)
            history.append(t)
            hashes.append(state)
            rows[i] = self._make_logits(state, history)
        self._pending[slot] = (tokens, hashes, rows)
        self.calls.append(("peek", slot, len(tokens)))
        return rows

    def commit(self, slot: int, k: int) -> None:
        self._enter()
        self._check_slot(slot)
        pending = self._pending[slot]
        if pending is None:
            raise EngineError(f"slot {slot} has no pending block")
        tokens, hashes, rows = pending
        if not 0 <= k <= len(tokens):
            raise EngineError(f"commit of {k} tokens of a block of {len(tokens)}")
        self._pending[slot] = None
        if k:
            self._tokens[slot].extend(tokens[:k])
            self._hash[slot] = hashes[k - 1]
            self._logits[slot] = rows[k - 1]
        self.calls.append(("commit", slot, k))

    def close(self) -> None:
        self.closed = True
