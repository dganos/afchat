"""Counters and times of one request, and the `timings` object that the response carries.

Port of `server_slot_stats` of llama.cpp (commit 3a4d30417d94): the struct in
`tools/server/server-common.h:452-536` and its JSON in `tools/server/server-common.cpp:149-170`.
"""
from __future__ import annotations

import time


def now_us() -> int:
    """A clock in microseconds (only differences are used)."""
    return time.perf_counter_ns() // 1000


class SlotStats:
    """What llama.cpp counts for one request.

    n_prompt_cached     prompt tokens that were already in the slot (`timings.cache_n`)
    n_prompt_processed  prompt tokens that were evaluated (`timings.prompt_n`)
    n_gen               tokens sampled (`timings.predicted_n`), the token that ends the output included
    n_draft_tokens      tokens that the draft proposed (`timings.draft_n`)
    n_draft_accepted    proposed tokens that the model's own pick confirmed (`timings.draft_n_accepted`)
    n_steps             engine steps of the generation (a single step or a verified block; not in `timings`)
    n_blocks            of these, verified blocks (with proposals)
    tried, right        per draft position i: proposals compared with the pick there, and the right ones

    Times: `t_start` when the slot starts on the prompt; `t_prompt_last` when the first token is sampled, so
    the prompt time holds the evaluation and the first pick; `t_gen_last` at every sampled token.
    """

    def __init__(self) -> None:
        self.n_prompt_cached = 0
        self.n_prompt_processed = 0
        self.n_gen = 0
        self.n_draft_tokens = 0
        self.n_draft_accepted = 0
        self.n_steps = 0
        self.n_blocks = 0
        self.tried: list[int] = []
        self.right: list[int] = []
        self.t_start = 0
        self.t_prompt_last = 0
        self.t_gen_last = 0

    def start(self) -> None:
        self.t_start = now_us()

    def token(self) -> None:
        """Count one sampled token and take the times, as `tools/server/server-context.cpp:4870-4881`."""
        now = now_us()
        self.n_gen += 1
        if self.n_gen == 1:
            self.t_prompt_last = now
        self.t_gen_last = now

    def elapsed_ms(self) -> int:
        """Whole milliseconds since the start (`prompt_progress.time_ms`)."""
        return (now_us() - self.t_start) // 1000

    def prompt_ms(self) -> float:
        return 0.0 if self.t_prompt_last == 0 else (self.t_prompt_last - self.t_start) / 1000.0

    def gen_ms(self) -> float:
        # At least 1 microsecond: the first token can fall into the same microsecond as t_prompt_last.
        return 0.0 if self.t_gen_last == 0 else max(1, self.t_gen_last - self.t_prompt_last) / 1000.0

    def gen_steps(self) -> int:
        """Decode steps of the generation: the first token comes from the logits of the prompt."""
        return self.n_gen - 1 if self.n_gen > 0 else 0

    def block(self, n_proposed: int, n_right: int, n_checked: int) -> None:
        """Count one verified block: `n_proposed` proposals, the first `n_checked` of them compared with the
        pick (the output can end inside the block), the first `n_right` of these right."""
        self.n_steps += 1
        self.n_blocks += 1
        while len(self.tried) < n_proposed:
            self.tried.append(0)
            self.right.append(0)
        for i in range(n_checked):
            self.tried[i] += 1
            if i < n_right:
                self.right[i] += 1

    def draft_text(self) -> str:
        """The draft counters as one line for the log."""
        gen = self.n_gen - 1 if self.n_gen > 0 else 0          # the first token comes from the prompt
        per_step = gen / self.n_steps if self.n_steps > 0 else 0.0
        by_pos = " ".join(f"{r}/{t}" for t, r in zip(self.tried, self.right)) or "-"
        return (f"steps {self.n_steps} ({self.n_blocks} with drafts), {per_step:.2f} tokens/step, "
                f"drafts {self.n_draft_tokens}, accepted {self.n_draft_accepted}, right/tried by position {by_pos}")

    def to_json(self) -> dict:
        """The `timings` object. The draft fields exist only when a draft proposed something."""
        prompt_ms, gen_ms, steps = self.prompt_ms(), self.gen_ms(), self.gen_steps()
        out = {
            "cache_n": self.n_prompt_cached,
            "prompt_n": self.n_prompt_processed,
            "prompt_ms": prompt_ms,
            "prompt_per_token_ms": prompt_ms / self.n_prompt_processed if self.n_prompt_processed > 0 else 0.0,
            "prompt_per_second": 1e3 / prompt_ms * self.n_prompt_processed if prompt_ms > 0.0 else 0.0,
            "predicted_n": self.n_gen,
            "predicted_ms": gen_ms,
            "predicted_per_token_ms": gen_ms / steps if steps > 0 else 0.0,
            "predicted_per_second": 1e3 / gen_ms * steps if gen_ms > 0.0 else 0.0,
        }
        if self.n_draft_tokens > 0:
            out["draft_n"] = self.n_draft_tokens
            out["draft_n_accepted"] = self.n_draft_accepted
        return out
