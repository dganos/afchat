"""The sampler chain of llama.cpp, for the request fields that the application sends.

Source: llama.cpp commit 3a4d30417d94. Order of the chain (`common/common.h:273-283`, built in
`common/sampling.cpp:352-415`): penalties, top-k, top-p, min-p, temperature, then the final pick
(`greedy` when the temperature is 0, else `dist`). The other samplers of the default chain (DRY, top-n-sigma,
typical-p, XTC) are off with their default values and the application does not send their fields.

Arithmetic follows the source: logits and probabilities are float32, sums run from the first candidate to
the last, and the final pick uses a double running sum. `expf` and `logf` come from numpy here, so the last
bit of a probability can differ from a llama.cpp binary.

Two points are fixed here where the source leaves them open or differs:
  * Candidates with equal logits: llama.cpp sorts with `std::partial_sort` (`src/llama-sampler.cpp:194-216`),
    which gives no order for equal logits. Here the lower token id comes first.
  * One random number for each output token. When the grammar rejects the first pick, llama.cpp runs the
    chain again and draws a second number (`common/sampling.cpp:679-693`). Here the second run uses the
    position of the first number inside the rejected token's probability interval (`reuse`). That position
    is uniform in [0, 1), so the distribution of the output is the same.
"""
from __future__ import annotations

import math
import os
from collections import deque
from dataclasses import dataclass

import numpy as np

from .engine import LazyLogits
from .mt19937 import Mt19937

LLAMA_DEFAULT_SEED = 0xFFFFFFFF
_FLT_MAX = np.finfo(np.float32).max
_NEG_INF = np.float32(-np.inf)
_BELOW_ONE = math.nextafter(1.0, 0.0)


class SamplingError(RuntimeError):
    """No token can be picked (every candidate is ruled out)."""


@dataclass(frozen=True)
class SamplerParams:
    """Sampling values of one request. The defaults are llama.cpp's (`common/common.h:237-254`)."""

    temperature: float = 0.80
    top_k: int = 40
    top_p: float = 0.95
    min_p: float = 0.05
    repeat_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    repeat_last_n: int = 64
    seed: int | None = None
    """None, -1 or 0xFFFFFFFF: a random seed (`src/llama-sampler.cpp:341-352`)."""


class Candidates:
    """The candidate list that the chain works on (`llama_token_data_array` in llama.cpp).

    ids      token ids (int64)
    logits   their logits (float32), same order
    sorted   True when the list is in descending order of the logits (llama.cpp's `sorted` flag)
    by_id    True while the list is still in ascending order of the token ids
    """

    def __init__(self, ids: np.ndarray, logits: np.ndarray, is_sorted: bool = False, by_id: bool = True):
        self.ids = ids
        self.logits = logits
        self.sorted = is_sorted
        self.by_id = by_id

    def __len__(self) -> int:
        return len(self.ids)

    @classmethod
    def from_logits(cls, logits: np.ndarray) -> "Candidates":
        """Every token, in id order (what `set_logits` builds before the chain runs)."""
        return cls(np.arange(len(logits), dtype=np.int64), np.array(logits, dtype=np.float32, copy=True))


def _pool(logits: np.ndarray, n: int) -> np.ndarray | None:
    """Positions, in ascending order, of a small part of a long list that holds its `n` highest logits:
    every logit within some distance of the highest one. None when the whole list must be searched.
    This only saves time: the vocabulary has 248,320 tokens and the chain keeps a few of them."""
    if len(logits) <= 4096:
        return None
    top = logits.max()
    if not np.isfinite(top):
        return None
    for width in (2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0):
        near = logits >= top - np.float32(width)
        count = int(np.count_nonzero(near))
        if count >= n:
            return np.flatnonzero(near) if count < len(logits) else None
    return None


def _top_positions(c: Candidates, n: int) -> np.ndarray:
    """Positions of the `n` highest logits, highest first. Equal logits: lower token id first."""
    size = len(c)
    n = min(n, size)
    if n < size:
        pool = _pool(c.logits, n)
        logits = c.logits if pool is None else c.logits[pool]
        ids = c.ids if pool is None else c.ids[pool]
        keep = np.arange(len(logits))
        if n < len(logits):
            top = np.argpartition(logits, len(logits) - n)[len(logits) - n:]
            threshold = logits[top].min()
            above = np.flatnonzero(logits > threshold)
            equal = np.flatnonzero(logits == threshold)
            if not c.by_id:
                equal = equal[np.argsort(ids[equal], kind="stable")]
            keep = np.concatenate([above, equal[: n - len(above)]])
        if pool is not None:
            keep = pool[keep]
    else:
        keep = np.arange(size)
    return keep[np.lexsort((c.ids[keep], -c.logits[keep]))]


def _keep_top(c: Candidates, n: int) -> None:
    """Keep the `n` candidates with the highest logits, highest first.

    Port of `llama_token_data_array_partial_sort_inplace` (`src/llama-sampler.cpp:194-216`): comparator
    `a.logit > b.logit`, then `size = npartial` and `sorted = true`.
    """
    pos = _top_positions(c, n)
    c.ids, c.logits = c.ids[pos], c.logits[pos]
    c.sorted, c.by_id = True, False


def _softmax(c: Candidates) -> np.ndarray:
    """float32 probabilities in the current order. Port of `llama_sampler_softmax_impl` without the sort
    (`src/llama-sampler.cpp:294-320`): p = expf(logit - max), divided by the float32 sum taken in order."""
    max_l = c.logits[0] if c.sorted else c.logits.max()
    p = np.exp(c.logits - max_l)
    total = np.cumsum(p, dtype=np.float32)[-1]
    return p / total


def apply_penalties(c: Candidates, counts: dict[int, int], repeat: float, freq: float, present: float) -> None:
    """Repeat, frequency and presence penalties over the last accepted tokens.

    Port of `llama_sampler_penalties_apply` (`src/llama-sampler.cpp:2923-2953`). `counts` maps a token to
    how often it is in the penalty window. For such a token: `logit *= repeat` when `logit <= 0`, else
    `logit /= repeat`; then `logit -= count * freq + present`. The stage does nothing when
    `repeat == 1 and freq == 0 and present == 0` (`src/llama-sampler.cpp:2858-2865`). Afterwards the list
    counts as unsorted.
    """
    repeat, freq, present = np.float32(repeat), np.float32(freq), np.float32(present)
    if repeat == 1.0 and freq == 0.0 and present == 0.0:
        return
    if counts and len(c):
        seen = np.fromiter(counts.keys(), dtype=np.int64, count=len(counts))
        if c.by_id and c.ids[0] == 0 and c.ids[-1] == len(c) - 1:
            pos = seen[seen < len(c)]                # the whole vocabulary: a token id is its position
        else:
            pos = np.flatnonzero(np.isin(c.ids, seen))
        count = np.array([counts[int(t)] for t in c.ids[pos]], dtype=np.float32)
        logit = c.logits[pos]
        with np.errstate(divide="ignore", invalid="ignore"):
            logit = np.where(logit <= 0, logit * repeat, logit / repeat).astype(np.float32)
        c.logits[pos] = logit - (count * freq + present)
    c.sorted = False


def apply_top_k(c: Candidates, k: int) -> None:
    """Keep the `k` highest logits. Port of `llama_sampler_top_k_impl` (`src/llama-sampler.cpp:322-339`):
    nothing for `k <= 0`; `k = min(k, size)`; a list that is not sorted is sorted first."""
    if k <= 0:
        return
    k = min(k, len(c))
    if not c.sorted:
        _keep_top(c, k)
    else:
        c.ids, c.logits = c.ids[:k], c.logits[:k]


def apply_top_p(c: Candidates, p: float) -> None:
    """Keep the smallest head of the sorted list whose probabilities sum to at least `p`.

    Port of `llama_sampler_top_p_apply` (`src/llama-sampler.cpp:1556-1609`): nothing for `p >= 1`; softmax in
    the current order; sort in descending order; float32 running sum; the first position where the sum is
    `>= p` is the last one kept. When no position reaches `p`, everything stays. The result is sorted.
    llama.cpp sorts only the 256 highest logits first when the list is long; the result is the same.
    """
    p = np.float32(p)
    if p >= 1.0 or len(c) == 0:
        return
    probs = _softmax(c)
    size = len(c)
    if c.sorted:
        order = None
        hits = np.flatnonzero(np.cumsum(probs, dtype=np.float32) >= p)
    else:
        first = min(256, size) if size > 1024 else size
        order = _top_positions(c, first)
        hits = np.flatnonzero(np.cumsum(probs[order], dtype=np.float32) >= p)
        if len(hits) == 0 and first < size:
            order = _top_positions(c, size)
            hits = np.flatnonzero(np.cumsum(probs[order], dtype=np.float32) >= p)
    last = int(hits[0]) + 1 if len(hits) else size
    if order is not None:
        c.ids, c.logits = c.ids[order], c.logits[order]
        c.sorted, c.by_id = True, False
    c.ids, c.logits = c.ids[:last], c.logits[:last]


def apply_min_p(c: Candidates, p: float) -> None:
    """Drop candidates whose probability is below `p` times the highest probability.

    Port of `llama_sampler_min_p_apply` (`src/llama-sampler.cpp:1756-1808`): nothing for `p <= 0`. A list
    that is not sorted keeps its order: every logit `>= max_logit + logf(p)` stays. A sorted list is cut at
    the first logit below `logits[0] + logf(p)`; the first candidate always stays.
    """
    p = np.float32(p)
    if p <= 0.0 or len(c) == 0:
        return
    log_p = np.log(p)
    if not c.sorted:
        max_logit = max(np.float32(-_FLT_MAX), c.logits.max())
        keep = c.logits >= np.float32(max_logit + log_p)
        if keep.any():
            c.ids, c.logits = c.ids[keep], c.logits[keep]
            return
        _keep_top(c, len(c))
    below = np.flatnonzero(c.logits[1:] < np.float32(c.logits[0] + log_p))
    size = int(below[0]) + 1 if len(below) else len(c)
    c.ids, c.logits = c.ids[:size], c.logits[:size]


def apply_temperature(c: Candidates, temp: float) -> None:
    """Divide the logits by the temperature. Port of `llama_sampler_temp_impl` (`src/llama-sampler.cpp:266-292`,
    called from `llama_sampler_temp_ext_apply`, `src/llama-sampler.cpp:2206-2208`): for `temp <= 0` the first
    highest logit stays and every other logit becomes -inf."""
    if len(c) == 0:
        return
    temp = np.float32(temp)
    if temp <= 0.0:
        best = int(np.argmax(c.logits))
        kept = c.logits[best]
        c.logits = np.full(len(c), _NEG_INF, dtype=np.float32)
        c.logits[best] = kept
        return
    c.logits = (c.logits / temp).astype(np.float32)


def pick_greedy(c: Candidates) -> int:
    """Position of the first highest logit. Port of `llama_sampler_greedy_apply` (`src/llama-sampler.cpp:1054-1061`)."""
    return int(np.argmax(c.logits))


def pick_dist(c: Candidates, u: float) -> tuple[int, float]:
    """Pick a position with the random number `u` in [0, 1). Returns (position, rest).

    Port of `llama_sampler_dist_apply` (`src/llama-sampler.cpp:1157-1230`): p = expf(logit - max) in float32;
    `sum_cum` is their double sum; the first position whose double running sum is `>= sum_cum * u` is picked.
    With one candidate, that candidate is picked (llama.cpp still draws a number there, lines 1170-1175).

    `rest` is where `sum_cum * u` lies inside the picked candidate's interval, as a number in [0, 1).
    """
    size = len(c)
    if size == 0:
        raise SamplingError("no candidate is left")
    if size == 1:
        return 0, u
    max_l = c.logits[0] if c.sorted else c.logits.max()
    run = np.cumsum(np.exp(c.logits - max_l).astype(np.float64))
    target = float(run[-1]) * u
    pos = int(np.searchsorted(run, target, side="left"))
    if pos >= size:
        pos = size - 1
    before = float(run[pos - 1]) if pos > 0 else 0.0
    width = float(run[pos]) - before
    rest = (target - before) / width if width > 0.0 else 0.0
    return pos, min(max(rest, 0.0), _BELOW_ONE)


class Sampler:
    """The chain for one request: it holds the penalty window and the random generator."""

    def __init__(self, params: SamplerParams, n_vocab: int):
        self.params = params
        self.n_vocab = n_vocab
        self.greedy = bool(np.float32(params.temperature) <= 0.0)
        """True: the final pick is `greedy` and no random number is drawn. llama.cpp does this for a
        temperature of exactly 0 (`common/sampling.cpp:410-414`). A request cannot give a lower one: it is
        moved to 0 (`tools/server/server-schema.cpp:118-120`)."""
        self.penalties = max(params.repeat_last_n, 0) != 0 and not (
            np.float32(params.repeat_penalty) == 1.0 and np.float32(params.frequency_penalty) == 0.0
            and np.float32(params.presence_penalty) == 0.0)
        """True when the penalty stage can change a logit (`apply_penalties` does nothing otherwise)."""
        seed = params.seed
        if seed is None or (seed & 0xFFFFFFFF) == LLAMA_DEFAULT_SEED:
            seed = int.from_bytes(os.urandom(4), "little")
        self.seed = seed & 0xFFFFFFFF
        self.rng = Mt19937(self.seed)
        self._window: deque[int] = deque()
        self._counts: dict[int, int] = {}
        self._ids = np.arange(n_vocab, dtype=np.int64)
        self._ids.setflags(write=False)

    def accept(self, token: int) -> None:
        """Add a token to the penalty window (the last `repeat_last_n` accepted tokens).

        Port of `llama_sampler_penalties_accept` (`src/llama-sampler.cpp:2892-2921`). llama.cpp accepts the
        prompt tokens too, before generation starts (`tools/server/server-context.cpp:489-511`), and every
        generated token (`common/sampling.cpp:513`).
        """
        last_n = max(self.params.repeat_last_n, 0)
        if last_n == 0:
            return
        self._counts[token] = self._counts.get(token, 0) + 1
        if len(self._window) >= last_n:
            old = self._window.popleft()
            left = self._counts[old] - 1
            if left == 0:
                del self._counts[old]
            else:
                self._counts[old] = left
        self._window.append(token)

    def _start(self, logits: np.ndarray, allowed: np.ndarray | None, banned: tuple[int, ...] = ()) -> Candidates:
        """Every token in id order, after the grammar mask, banned ids and the penalties."""
        if allowed is None:
            values = np.array(logits, dtype=np.float32, copy=True)
        else:
            values = np.where(allowed, logits, _NEG_INF).astype(np.float32, copy=False)
        if banned:
            values[list(banned)] = _NEG_INF
        c = Candidates(self._ids, values)
        p = self.params
        if max(p.repeat_last_n, 0) != 0:
            apply_penalties(c, self._counts, p.repeat_penalty, p.frequency_penalty, p.presence_penalty)
        return c

    def candidates(self, logits: np.ndarray, allowed: np.ndarray | None = None) -> Candidates:
        """The candidate list after every stage before the final pick.

        `allowed`: bool array [n_vocab]; the logit of a token that is not allowed becomes -inf before the
        chain runs (what a grammar does in llama.cpp, `common/sampling.cpp:685-689`).
        """
        return self._chain(self._start(logits, allowed))

    def _chain(self, c: Candidates) -> Candidates:
        """The stages after the penalties: top-k, top-p, min-p, temperature."""
        p = self.params
        apply_top_k(c, p.top_k)
        apply_top_p(c, p.top_p)
        apply_min_p(c, p.min_p)
        apply_temperature(c, p.temperature)
        return c

    def sample(self, logits: np.ndarray, *, only: int | None = None, allowed: np.ndarray | None = None,
               banned: tuple[int, ...] = (), reuse: float | None = None) -> tuple[int, float]:
        """Pick one token. Returns (token, rest).

        only     every other token is ruled out (the thinking budget forces this token,
                 `common/reasoning-budget.cpp:171-191`). The token is the result; with a temperature above 0
                 one random number is still used, as in llama.cpp where one candidate with a finite logit
                 is left for `dist`.
        allowed  bool array [n_vocab] of the tokens that a grammar allows.
        banned   token ids whose logit becomes -inf before sampling (ignored when `only` is set); with
                 `LazyLogits` on the greedy fast path, logits are only fetched if `argmax` is in `banned`.
        reuse    use this number in place of a new random number (see the module text). Pass the `rest` of
                 the first call when the pick of that call was rejected.

        `logits` may be `LazyLogits`: with a temperature of 0, no grammar mask, no penalty and an unbanned
        argmax, the pick is its `argmax` (the highest logit, the lowest id among equal ones: what
        `pick_greedy` gives) and the logits are not fetched; a forced token needs no logits either; otherwise
        they are fetched. Not the same only when the logits hold a NaN or are all -inf (then this pick raises
        SamplingError, the argmax does not).
        """
        if only is not None:
            if allowed is not None and not allowed[only]:
                raise SamplingError(f"the forced token {only} is not allowed here")
            if self.greedy:
                return only, 0.0
            return only, (self.rng.uniform() if reuse is None else reuse)
        if isinstance(logits, LazyLogits):
            if self.greedy and allowed is None and not self.penalties and (not banned or logits.argmax not in banned):
                return logits.argmax, 0.0
            logits = logits.values()
        c = self._start(logits, allowed, banned)
        if self.greedy:
            # With a temperature of 0 the pick is the highest logit after the penalties: top-k, top-p and
            # min-p all keep the first of the sorted list, and that is this token. So those stages are
            # skipped here. `candidates` still runs them; a test compares both ways.
            best = pick_greedy(c)
            if not c.logits[best] > _NEG_INF:
                raise SamplingError("every candidate is ruled out")
            return best, 0.0
        if (allowed is not None or banned) and not c.logits.max() > _NEG_INF:
            raise SamplingError("every candidate is ruled out")
        c = self._chain(c)
        if len(c) == 0 or not np.isfinite(c.logits).any():
            raise SamplingError("every candidate is ruled out")
        u = self.rng.uniform() if reuse is None else reuse
        pos, rest = pick_dist(c, u)
        return int(c.ids[pos]), rest
