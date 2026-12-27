"""The thinking budget: a port of llama.cpp's reasoning-budget sampler.

Source: llama.cpp commit 3a4d30417d94, `common/reasoning-budget.cpp` and `common/reasoning-budget.h`.

The state machine counts the tokens of a thinking block. When the budget is used up it forces a fixed token
sequence (the tokens of a message, then the end tag), one token for each step.

  IDLE          waiting for a start sequence
  COUNTING      counting down, watching for an end sequence
  WAITING_UTF8  the budget is used up; tokens pass until one ends on a complete UTF-8 character
  FORCING       `forced_token()` names the only token that may come next
  DONE          nothing is limited; a new start sequence arms the budget again
"""
from __future__ import annotations

import enum
from typing import Callable, Sequence


class BudgetState(enum.IntEnum):
    """Same order as `common_reasoning_budget_state` (`common/reasoning-budget.h:10-16`)."""

    IDLE = 0
    COUNTING = 1
    FORCING = 2
    WAITING_UTF8 = 3
    DONE = 4


def utf8_is_complete(piece: bytes) -> bool:
    """True when `piece` does not end inside a UTF-8 character.

    Port of `common_utf8_is_complete` (`common/unicode.cpp:77-89`). It looks at the last 4 bytes at most: the
    last byte that is not a continuation byte must have all its continuation bytes after it. A piece that
    holds only continuation bytes counts as not complete.
    """
    if not piece:
        return True
    for i in range(1, min(4, len(piece)) + 1):
        c = piece[-i]
        if (c & 0xC0) != 0x80:
            expected = 4 if c >= 0xF0 else 3 if c >= 0xE0 else 2 if c >= 0xC0 else 1
            return i >= expected
    return False


class TokenMatcher:
    """Finds token sequences in a token stream. Port of `token_matcher` (`common/reasoning-budget.cpp:14-54`),
    which uses an Aho-Corasick automaton (`common/trie.cpp:111-157`)."""

    def __init__(self, seqs: Sequence[Sequence[int]]):
        self.seqs: list[list[int]] = []
        for seq in seqs:                                   # collect(): no empty sequence, no duplicate
            seq = list(seq)
            if seq and seq not in self.seqs:
                self.seqs.append(seq)
        # The trie. Node 0 is the root.
        self._children: list[dict[int, int]] = [{}]
        self._pattern: list[int] = [-1]
        for index, seq in enumerate(self.seqs):
            node = 0
            for token in seq:
                nxt = self._children[node].get(token)
                if nxt is None:
                    nxt = len(self._children)
                    self._children.append({})
                    self._pattern.append(-1)
                    self._children[node][token] = nxt
                node = nxt
            if self._pattern[node] < 0:
                self._pattern[node] = index
        # Failure links and, for each node, the longest sequence that ends there.
        n = len(self._children)
        self._fail = [0] * n
        order: list[int] = []
        queue = [0]
        while queue:
            u = queue.pop(0)
            order.append(u)
            for token, v in self._children[u].items():
                if u != 0:
                    f = self._fail[u]
                    while f and token not in self._children[f]:
                        f = self._fail[f]
                    w = self._children[f].get(token)
                    self._fail[v] = w if (w is not None and w != v) else 0
                queue.append(v)
        self._match = [-1] * n
        for u in order:
            if self._pattern[u] >= 0:
                self._match[u] = self._pattern[u]
            elif u != 0:
                self._match[u] = self._match[self._fail[u]]
        self.state = 0

    def advance(self, token: int) -> int:
        """Feed one token. Returns the index into `seqs` of the longest sequence that ends at this token,
        or -1. After a match the matcher starts again from the beginning."""
        state = self.state
        while state and token not in self._children[state]:
            state = self._fail[state]
        self.state = self._children[state].get(token, 0)
        found = self._match[self.state]
        if found >= 0:
            self.state = 0
        return found

    def reset(self) -> None:
        """Forget the tokens seen so far."""
        self.state = 0


class ReasoningBudget:
    """Port of the reasoning-budget sampler.

    start_seqs    token sequences, any of which starts counting
    end_seqs      token sequences, any of which ends the thinking block
    forced        the tokens that are forced when the budget is used up
    budget        the largest number of tokens in the thinking block
    piece         function token id -> the token's bytes as llama.cpp renders them without special tokens
                  (`common_token_to_piece(vocab, token, false)`: empty for a control token). None: every
                  token counts as complete (llama.cpp with `vocab == nullptr`).
    initial       the first state; COUNTING with `budget <= 0` becomes FORCING
                  (`common/reasoning-budget.cpp:245-248`)
    """

    def __init__(self, start_seqs: Sequence[Sequence[int]], end_seqs: Sequence[Sequence[int]],
                 forced: Sequence[int], budget: int, piece: Callable[[int], bytes] | None = None,
                 initial: BudgetState = BudgetState.IDLE):
        if initial == BudgetState.COUNTING and budget <= 0:
            initial = BudgetState.FORCING
        self.start_matcher = TokenMatcher(start_seqs)
        self.end_matcher = TokenMatcher(end_seqs)
        self.forced = list(forced)
        self.budget = budget
        self.remaining = budget
        self.state = initial
        self.force_pos = 0
        self.end_match = -1
        self._piece = piece

    def accept(self, token: int) -> None:
        """Advance with one token of the output. Port of `common_reasoning_budget_accept`
        (`common/reasoning-budget.cpp:78-169`)."""
        if self.state == BudgetState.IDLE:                                    # lines 82-96
            if self.start_matcher.advance(token) >= 0:
                self.state = BudgetState.COUNTING
                self.remaining = self.budget
                if self.remaining <= 0:
                    self.state = BudgetState.FORCING
                    self.force_pos = 0
        elif self.state in (BudgetState.COUNTING, BudgetState.WAITING_UTF8):  # lines 97-137
            match = self.end_matcher.advance(token)
            if match >= 0:
                self.state = BudgetState.DONE
                self.end_match = match
                return
            complete = True if self._piece is None else utf8_is_complete(self._piece(token))
            if self.state == BudgetState.WAITING_UTF8:
                if complete:
                    self.state = BudgetState.FORCING
                    self.force_pos = 0
                    self.end_matcher.reset()
            else:
                self.remaining -= 1
                if self.remaining <= 0:
                    if complete:
                        self.state = BudgetState.FORCING
                        self.force_pos = 0
                        self.end_matcher.reset()
                    else:
                        self.state = BudgetState.WAITING_UTF8
                        self.end_matcher.reset()
        elif self.state == BudgetState.FORCING:                               # lines 138-150
            match = self.end_matcher.advance(token)
            self.force_pos += 1
            # An end tag that is already there (a prompt that ends in "<think></think>") also ends forcing.
            if match >= 0 or self.force_pos >= len(self.forced):
                self.state = BudgetState.DONE
                self.end_match = match
        elif self.state == BudgetState.DONE:                                  # lines 151-167
            if self.start_matcher.advance(token) >= 0:
                self.state = BudgetState.COUNTING
                self.remaining = self.budget
                self.end_matcher.reset()
                self.end_match = -1
                if self.remaining <= 0:
                    self.state = BudgetState.FORCING
                    self.force_pos = 0

    def forced_token(self) -> int | None:
        """The only token that may come next, or None when nothing is forced.

        Port of `common_reasoning_budget_apply` (`common/reasoning-budget.cpp:171-191`), which sets every
        other logit to -inf while the state is FORCING and a forced token is left.
        """
        if self.state != BudgetState.FORCING or self.force_pos >= len(self.forced):
            return None
        return self.forced[self.force_pos]

    def end_match_tokens(self) -> list[int] | None:
        """The end sequence that moved the state to DONE, or None
        (`common_reasoning_budget_get_end_match`, `common/reasoning-budget.cpp:283-294`)."""
        if self.end_match < 0:
            return None
        return list(self.end_matcher.seqs[self.end_match])

    def force(self) -> bool:
        """Move from COUNTING to FORCING now. Returns False in every other state
        (`common_reasoning_budget_force`, `common/reasoning-budget.cpp:296-315`)."""
        if self.state != BudgetState.COUNTING:
            return False
        self.state = BudgetState.FORCING
        self.force_pos = 0
        self.end_matcher.reset()
        return True

    def reset(self) -> None:
        """Back to IDLE with the full budget (`common_reasoning_budget_reset`,
        `common/reasoning-budget.cpp:193-201`)."""
        self.state = BudgetState.IDLE
        self.remaining = self.budget
        self.start_matcher.reset()
        self.end_matcher.reset()
        self.force_pos = 0
        self.end_match = -1
