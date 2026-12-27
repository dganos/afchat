"""The interface between the HTTP server and a model engine.

The server calls an engine from ONE thread only (the scheduler thread). An engine holds `n_slots` independent
token sequences ("slots"). The interface fits an engine that evaluates several slots in one batched pass and
that can verify a block of proposed tokens without changing the slot (draft-and-verify).

Optional, for prefix reuse across prompts (`Scheduler(reuse=True)`): `restore(slot, tokens, n_max, live_max)` puts the
slot at the longest prefix of `tokens` (at most `n_max` long) that the slot holds (at most `live_max` of its tokens)
or that any snapshot of the engine holds, and returns its length; `snapshot_info(slot)` says what it did. Both engines
of this package do it with `TreeSnapshots` (below) when they are made with a snapshot budget.
"""
from __future__ import annotations

import itertools
from typing import Protocol, Sequence, runtime_checkable

import numpy as np

MAX_DRAFT = 7
"""The largest number of tokens that `Engine.draft` may propose."""


class LazyLogits:
    """The logits of one position that stay where the engine computed them until they are needed.

    `argmax` is the id of the highest logit (equal logits: the lowest id; a NaN is never chosen unless all are NaN),
    known without the logits. `values()` fetches the float32 array [n_vocab] once. The engine says how long the
    fetch stays possible (the GPU engine: until its next call that runs a step). `np.asarray` gives `values()`.
    """

    __slots__ = ("argmax", "_fetch", "_values")

    def __init__(self, argmax: int, fetch):
        self.argmax = int(argmax)
        self._fetch = fetch
        self._values: np.ndarray | None = None

    @property
    def fetched(self) -> bool:
        """True when `values()` has run."""
        return self._values is not None

    def values(self) -> np.ndarray:
        if self._values is None:
            self._values = self._fetch()
            self._fetch = None
        return self._values

    def __array__(self, dtype=None, copy=None):
        out = self.values()
        return out if dtype is None else out.astype(dtype)


def as_array(logits) -> np.ndarray:
    """The float32 array of `logits` (an array, or `LazyLogits`, which is fetched)."""
    return logits.values() if isinstance(logits, LazyLogits) else logits


class EngineError(RuntimeError):
    """An engine call failed. The slot that the call named may hold fewer tokens than the caller expects."""


@runtime_checkable
class Engine(Protocol):
    """What the server needs from a model engine.

    Sizes:
      n_vocab  number of token ids; every logits array has this length
      n_ctx    largest number of tokens that one slot can hold
      n_slots  number of slots; slot ids are 0 .. n_slots - 1
    """

    n_vocab: int
    n_ctx: int
    n_slots: int

    def tokens(self, slot: int) -> list[int]:
        """The tokens that the slot holds, oldest first (a copy)."""
        ...

    def rewind(self, slot: int, n_keep: int) -> int:
        """Go back so that the slot holds at most its first `n_keep` tokens. Returns the new token count.

        The model has recurrent state that cannot be rolled back token by token. The engine returns to the
        newest snapshot (see `mark`) at or before `n_keep`, or to the empty slot (0). When `n_keep` is at
        least the current token count, nothing changes and the current count is returned. Snapshots after
        the returned position are dropped. A pending block of `peek` is dropped.
        """
        ...

    def eval(self, slot: int, tokens: Sequence[int]) -> None:
        """Append `tokens` (at least one) to the slot. Afterwards `logits(slot)` is for the next token.

        The server calls this in bounded chunks, so it can report progress and serve other slots in between.
        An engine may also have `eval_more(slot, tokens, next_token)` (optional, not part of this protocol): the
        same for a chunk that is not the last of a prompt (`next_token` is the first token of the next chunk);
        `logits(slot)` is then not valid. The scheduler uses it when it is there (`server.q4_engine.Q4Engine`).
        """
        ...

    def mark(self, slot: int) -> None:
        """Ask the engine to keep a snapshot at the current position of the slot.

        The engine may keep only a limited number of snapshots for each slot and may drop older ones.
        """
        ...

    def logits(self, slot: int) -> np.ndarray:
        """float32 array [n_vocab]: the logits for the next token of the slot.

        Valid after `eval`, `step` or `commit(k >= 1)` on this slot, until the next call that changes it.
        The caller must not write into the array. An engine may give `LazyLogits` in place of an array (here, in
        `step` and in the rows of `peek`); they must then be used before the next call of the engine.
        """
        ...

    def step(self, batch: list[tuple[int, int]]) -> list[np.ndarray]:
        """Append one token to each listed slot in ONE batched pass.

        `batch` holds (slot, token) pairs, each slot at most once. Returns the next-token logits of each
        pair, in the order of `batch`.
        """
        ...

    def draft(self, slot: int, anchor_token: int, limit: int = MAX_DRAFT) -> list[int]:
        """Propose up to `limit` (at most `MAX_DRAFT`) tokens that may follow `anchor_token`.

        `anchor_token` is the token that the server sampled last; it is not yet in the slot. The result may
        be empty: the server then uses `step`. The call does not change the tokens of the slot.
        """
        ...

    def peek(self, slot: int, tokens: Sequence[int]) -> np.ndarray:
        """float32 array [n, n_vocab]: row i holds the logits after tokens[0 .. i], evaluated as one block
        on top of what the slot holds, WITHOUT changing the slot. The block stays pending until `commit`;
        `eval`, `step`, `rewind` or a new `peek` drop it.
        """
        ...

    def commit(self, slot: int, k: int) -> None:
        """Accept the first `k` tokens (0 <= k <= n) of the pending block: the slot continues as if only
        these tokens had been appended. For k >= 1, `logits(slot)` is then row k - 1 of the `peek` result.
        """
        ...

    def close(self) -> None:
        """Free what the engine holds. No call may follow."""
        ...


class SnapshotIndex:
    """Bookkeeping of the snapshots of one slot: which positions have one, and which to drop.

    Both engines of this package use it, so the server sees the same `rewind` results with the fake engine
    and with the real one. `payload` is whatever the engine needs to restore the position.

    When more than `limit` snapshots exist, the one with the second-lowest position is dropped: the lowest
    position (usually the end of the system message, shared by every request of a slot) and the newest ones
    (the place where a conversation continues) stay.
    """

    def __init__(self, limit: int):
        if limit < 1:
            raise ValueError("the snapshot limit must be at least 1")
        self.limit = limit
        self._items: list[tuple[int, object]] = []      # (position, payload), ordered by position

    def positions(self) -> list[int]:
        """Positions that have a snapshot, lowest first."""
        return [pos for pos, _ in self._items]

    def payloads(self) -> list[object]:
        """The payloads of the kept snapshots, in the order of `positions`."""
        return [payload for _, payload in self._items]

    def add(self, position: int, payload: object) -> bool:
        """Keep a snapshot at `position`. Returns False when the position already has one (nothing changes)."""
        if position <= 0 or any(pos == position for pos, _ in self._items):
            return False
        self._items.append((position, payload))
        self._items.sort(key=lambda item: item[0])
        while len(self._items) > self.limit:
            del self._items[1 if len(self._items) > 1 else 0]
        return True

    def has(self, position: int) -> bool:
        """True when `position` has a snapshot."""
        return any(pos == position for pos, _ in self._items)

    def restore(self, n_keep: int) -> tuple[int, object | None]:
        """(position, payload) of the newest snapshot at or before `n_keep`, or (0, None).

        Snapshots after the returned position are dropped: they belong to the tokens that go away.
        """
        best: tuple[int, object | None] = (0, None)
        for pos, payload in self._items:
            if pos <= n_keep:
                best = (pos, payload)
        self._items = [item for item in self._items if item[0] <= best[0]]
        return best

    def clear(self) -> None:
        """Drop every snapshot."""
        self._items = []


# ---- the snapshot tree: prefix reuse across prompts that share a part and then differ ------------------------

class SnapNode:
    """One snapshot of the tree: the state after the first `pos` tokens of some sequence.

    The tokens are `parent`'s tokens followed by `segment`. `light` is what the engine needs to restore the
    position (None: dropped; the node then only carries `rows`). `rows` is the part of the state that grows with
    the tokens and that `light` leaves out (the GPU engine: the cache rows of the tokens [parent.pos, pos)); a
    restore puts back the rows of every node of the chain that the device does not hold.
    """

    __slots__ = ("id", "pos", "parent", "segment", "light", "light_bytes", "rows", "rows_bytes", "children",
                 "last_used", "restores", "keep")

    def __init__(self, node_id: int, pos: int, parent: "SnapNode | None", segment: np.ndarray):
        self.id, self.pos, self.parent, self.segment = node_id, pos, parent, segment
        self.light: object | None = None
        self.light_bytes = 0
        self.rows: object | None = None
        self.rows_bytes = 0
        self.children: list[SnapNode] = []
        self.last_used = 0
        self.restores = 0   # restores that went to this node or passed it as a fork
        self.keep = False   # the caller named it a prefix that prompts share (`TreeSnapshots.pin`)

    def chain(self) -> list["SnapNode"]:
        """This node and its ancestors, the root excluded, deepest first."""
        out, node = [], self
        while node is not None and node.parent is not None:
            out.append(node)
            node = node.parent
        return out

    def tokens(self) -> np.ndarray:
        """The token ids of the node's prefix (int32)."""
        parts = [node.segment for node in reversed(self.chain())]
        return np.concatenate(parts).astype(np.int32) if parts else np.zeros(0, dtype=np.int32)


class SnapshotTree:
    """The snapshots of an engine, shared by its slots: a tree of token prefixes with a memory budget.

    A node is added at the current position of a slot, below the node that the slot came from. Its `rows` cover
    the tokens from that node to its own position, so the rows of a shared prefix are stored once.

    `budget` bytes: when the payloads of all nodes need more, light payloads are dropped, least recently used
    first (a new snapshot, a restore, and for a restore also each fork on its chain count as a use; equal: the
    lower position first); a node without a light
    payload and without children goes away with its rows. After `trim` the payloads never need more than the
    budget.

    exact  True: two snapshots of the same tokens have the same bits (the server reads prompts in the same blocks
           whatever it reuses), so a second snapshot at the place of a node only fills that node. False: such a
           snapshot becomes a second node (the paths may differ in their bits).
    """

    def __init__(self, budget: int, *, exact: bool = True):
        if budget < 0:
            raise ValueError("the snapshot budget must be at least 0")
        self.budget = int(budget)
        self.exact = exact
        self.root = SnapNode(0, 0, None, np.zeros(0, dtype=np.int32))
        self._ids = itertools.count(1)
        self._clock = itertools.count(1)
        self.nodes: dict[int, SnapNode] = {}
        self.bytes = 0
        self.peak = 0
        self.counts = {"saved": 0, "restored": 0, "dropped": 0, "removed": 0, "filled": 0, "refused": 0}

    # ---- queries ---------------------------------------------------------------------------------------

    def restorable(self) -> list[SnapNode]:
        """Nodes with a light payload."""
        return [node for node in self.nodes.values() if node.light is not None]

    def _walk(self, tokens: Sequence[int], n_max: int):
        """Every node whose tokens are a prefix of tokens[:n_max]."""
        arr = np.asarray(tokens, dtype=np.int32)
        n_max = min(int(n_max), len(arr))
        stack = [self.root]
        while stack:
            node = stack.pop()
            for child in node.children:
                if child.pos <= n_max and np.array_equal(arr[node.pos:child.pos], child.segment):
                    yield child
                    stack.append(child)

    def find(self, tokens: Sequence[int], n_max: int) -> SnapNode | None:
        """The deepest node with a light payload whose tokens are tokens[:pos] with pos <= n_max (equal depth:
        the most recently used). None: no such node."""
        best: SnapNode | None = None
        for node in self._walk(tokens, n_max):
            if node.light is not None and (best is None or (node.pos, node.last_used) > (best.pos, best.last_used)):
                best = node
        return best

    def path(self, tokens: Sequence[int], n_max: int) -> list[SnapNode]:
        """Every node (also without a light payload) whose tokens are a prefix of tokens[:n_max], by position."""
        return sorted(self._walk(tokens, n_max), key=lambda node: node.pos)

    # ---- changes ---------------------------------------------------------------------------------------

    def touch(self, node: SnapNode) -> None:
        node.last_used = next(self._clock)

    def child_like(self, parent: SnapNode, segment: np.ndarray) -> SnapNode | None:
        """The child of `parent` with exactly these tokens after it (exact trees only)."""
        if not self.exact:
            return None
        for child in parent.children:
            if child.pos == parent.pos + len(segment) and np.array_equal(child.segment, segment):
                return child
        return None

    def _grew(self, n: int) -> None:
        self.bytes += n
        self.peak = max(self.peak, self.bytes)

    def add(self, parent: SnapNode, segment: np.ndarray, light: object, light_bytes: int, rows: object,
            rows_bytes: int) -> SnapNode:
        """A new node below `parent` (call `trim` afterwards)."""
        node = SnapNode(next(self._ids), parent.pos + len(segment), parent, np.asarray(segment, dtype=np.int32))
        node.light, node.light_bytes, node.rows, node.rows_bytes = light, int(light_bytes), rows, int(rows_bytes)
        parent.children.append(node)
        self.nodes[node.id] = node
        self._grew(node.light_bytes + node.rows_bytes)
        self.counts["saved"] += 1
        self.touch(node)
        return node

    def fill(self, node: SnapNode, light: object, light_bytes: int) -> None:
        """A light payload for a node that had lost its own (exact trees: the same bits)."""
        if node.light is None:
            node.light, node.light_bytes = light, int(light_bytes)
            self._grew(node.light_bytes)
            self.counts["filled"] += 1
        self.touch(node)

    def drop_light(self, node: SnapNode) -> None:
        if node.light is not None:
            self.bytes -= node.light_bytes
            recycle = getattr(self, "recycle", None)       # the engine may use the buffer again (its pages exist)
            if recycle is not None:
                recycle(node.light)
            node.light, node.light_bytes = None, 0
            self.counts["dropped"] += 1

    def prune(self, node: SnapNode, keep: SnapNode | None = None) -> list[SnapNode]:
        """Remove `node` and its ancestors as long as they have neither a light payload nor children (`keep`
        stays). Returns the removed nodes."""
        removed = []
        while node.parent is not None and node.light is None and not node.children and node is not keep:
            parent = node.parent
            parent.children.remove(node)
            del self.nodes[node.id]
            self.bytes -= node.rows_bytes
            if node.rows is not None:
                recycle_rows = getattr(self, "recycle_rows", None)
                if recycle_rows is not None:
                    recycle_rows(node.rows)
            node.rows, node.rows_bytes = None, 0
            self.counts["removed"] += 1
            removed.append(node)
            node = parent
        return removed

    def trim(self, room: int = 0, keep: SnapNode | None = None) -> list[SnapNode]:
        """Drop light payloads, least recently used first, until the payloads and `room` more bytes fit the budget
        (`keep` is not removed, though its light payload may go). Returns the nodes that went away."""
        removed: list[SnapNode] = []
        if self.bytes + room <= self.budget:
            return removed
        # Pinned nodes (`node.keep`, the end of the system turns) get their own reserved tier so frequent
        # `restores >= 2` nodes from other kinds of prompt cannot push them out of protection. Both tiers
        # account for `light_bytes` plus the uncounted `rows_bytes` along each node's chain, matching `self.bytes`.
        nodes = sorted(self.restorable(), key=lambda n: (n.last_used, n.pos))
        pinned, shared = set(), set()
        seen_rows: set[int] = set()

        def _chain_cost(node: SnapNode) -> int:
            cost = node.light_bytes
            cur: SnapNode | None = node
            while cur is not None and cur.parent is not None:
                if cur.id not in seen_rows:
                    cost += cur.rows_bytes
                cur = cur.parent
            return cost

        def _mark_rows(node: SnapNode) -> None:
            cur: SnapNode | None = node
            while cur is not None and cur.parent is not None:
                seen_rows.add(cur.id)
                cur = cur.parent

        tier_cap = self.budget // 2
        held = 0
        for node in reversed(nodes):
            if node.keep:
                cost = _chain_cost(node)
                if held + cost <= tier_cap:
                    pinned.add(node.id)
                    held += cost
                    _mark_rows(node)
        for node in reversed(nodes):
            if node.id not in pinned and node.restores >= 2:
                cost = _chain_cost(node)
                if held + cost <= tier_cap:
                    shared.add(node.id)
                    held += cost
                    _mark_rows(node)
        for node in sorted(nodes, key=lambda n: (2 if n.id in pinned else 1 if n.id in shared else 0,
                                                n.last_used, n.pos)):
            if self.bytes + room <= self.budget:
                break
            self.drop_light(node)
            removed.extend(self.prune(node, keep))
        return removed


class TreeSnapshots:
    """The snapshot tree of an engine with the bookkeeping of each slot. The engine gives four functions:

    sizes(slot, rows_from)       -> (light_bytes, rows_bytes) of `save`
    save(slot, rows_from)        -> (light, light_bytes, rows, rows_bytes): a snapshot of the slot now, with the
                                    rows of the tokens [rows_from, now)
    load(slot, node, upload)     the slot becomes node's prefix: put back the rows of the nodes `upload` (deepest
                                 first), then node's light payload
    reset(slot)                  the empty slot

    Each slot has `cur` (the node of its last restore or snapshot: its tokens are a prefix of the slot's; None
    when that node went away: the next snapshot then holds the rows from position 0) and `live` (the ids of the
    nodes whose rows the device holds for this slot: the chain of the last restore and the snapshots since).
    """

    def __init__(self, n_slots: int, budget: int, sizes, save, load, reset, *, exact: bool = True,
                 ring_window: int = 0):
        self.tree = SnapshotTree(budget, exact=exact)
        self._sizes, self._save, self._load, self._reset = sizes, save, load, reset
        self.ring_window = max(0, int(ring_window))
        self.cur: list[SnapNode | None] = [self.tree.root] * n_slots
        self.live: list[set[int]] = [set() for _ in range(n_slots)]
        self.last: list[dict] = [{} for _ in range(n_slots)]
        """Per slot, what the last `restore` did: source ("live", "snapshot", "empty"), pos, rows_uploaded
        (bytes), light_bytes."""

    def positions(self, held: Sequence[int]) -> list[int]:
        """Positions of restorable snapshots on these tokens."""
        return [node.pos for node in self.tree.path(held, len(held)) if node.light is not None]

    def _forget(self, removed: list[SnapNode]) -> None:
        ids = {node.id for node in removed}
        if not ids:
            return
        for slot, cur in enumerate(self.cur):
            if cur is not None and cur.id in ids:
                self.cur[slot] = None
            self.live[slot] -= ids

    def mark(self, slot: int, held: Sequence[int]) -> SnapNode | None:
        """A snapshot at the slot's current position (len(held)). Returns its node (None: it did not fit)."""
        pos = len(held)
        if pos == 0:
            return None
        tree = self.tree
        parent = self.cur[slot] if self.cur[slot] is not None else tree.root
        if parent.pos == pos and parent.parent is not None:
            node = parent                                  # restored here, or marked twice
        else:
            node = tree.child_like(parent, np.asarray(held[parent.pos:pos], dtype=np.int32))
        if node is not None:                               # a node of these tokens exists (exact tree)
            if node.light is None:
                light_bytes, _ = self._sizes(slot, pos)
                if light_bytes > tree.budget:
                    tree.counts["refused"] += 1
                    return None
                self._forget(tree.trim(light_bytes, keep=node))
                light, light_bytes, _, _ = self._save(slot, pos)
                tree.fill(node, light, light_bytes)
            else:
                tree.touch(node)
        else:
            light_bytes, rows_bytes = self._sizes(slot, parent.pos)
            if light_bytes + rows_bytes > tree.budget:
                tree.counts["refused"] += 1
                return None
            self._forget(tree.trim(light_bytes + rows_bytes, keep=parent))
            light, light_bytes, rows, rows_bytes = self._save(slot, parent.pos)
            node = tree.add(parent, np.asarray(held[parent.pos:pos], dtype=np.int32), light, light_bytes, rows,
                            rows_bytes)
        self.cur[slot] = node
        self.live[slot].add(node.id)
        return node

    def pin(self, slot: int, pos: int) -> None:
        """The snapshot at the slot's current position `pos` (if it has one) is a prefix that prompts share: `trim`
        keeps it after the others (see there)."""
        node = self.cur[slot]
        if node is not None and node.parent is not None and node.pos == pos and node.light is not None:
            node.keep = True

    def restore(self, slot: int, held: Sequence[int], tokens: Sequence[int], n_max: int, live_max: int) -> int:
        """The slot goes to the longest prefix of `tokens` that it can reach, at most `n_max` tokens: its own
        tokens when they are such a prefix and at most `live_max` long, or a snapshot, or the empty slot. Returns
        the position."""
        n_held = len(held)
        n_max = max(0, min(int(n_max), len(tokens)))
        live_ok = n_held <= min(n_max, live_max) and list(held) == list(tokens[:n_held])
        node = self.tree.find(tokens, n_max)
        if live_ok and (node is None or node.pos <= n_held):
            self.last[slot] = {"source": "live", "pos": n_held, "rows_uploaded": 0, "light_bytes": 0}
            if node is not None and node.pos == n_held:
                self.tree.touch(node)
            return n_held
        if node is None:
            self._reset(slot)
            self.reset_slot(slot)
            self.last[slot] = {"source": "empty", "pos": 0, "rows_uploaded": 0, "light_bytes": 0}
            return 0
        chain = node.chain()
        evicted_hi = max(0, n_held - self.ring_window) if self.ring_window > 0 else 0
        need_lo = max(0, node.pos - self.ring_window) if self.ring_window > 0 else 0
        upload = [
            n for n in chain
            if (n.id not in self.live[slot])
            or (evicted_hi > 0 and n.pos > need_lo and n.parent.pos < evicted_hi)
        ]
        self._load(slot, node, upload)
        for above in reversed(chain[1:]):                   # the forks on the way count as used: other kinds of
            if len(above.children) > 1 or above.keep:      # prompt leave the chain there (the end of the system
                self.tree.touch(above)                     # prompt)
                above.restores += 1
        self.tree.touch(node)
        node.restores += 1
        self.tree.counts["restored"] += 1
        self.cur[slot] = node
        self.live[slot] = {n.id for n in chain}
        self.last[slot] = {"source": "snapshot", "pos": node.pos,
                           "rows_uploaded": sum(n.rows_bytes for n in upload), "light_bytes": node.light_bytes}
        return node.pos

    def reset_slot(self, slot: int) -> None:
        """The slot is empty now."""
        self.cur[slot] = self.tree.root
        self.live[slot] = set()

    def info(self) -> dict:
        """The tree's size and counters (for the log and tests)."""
        tree = self.tree
        return {"nodes": len(tree.nodes), "restorable": len(tree.restorable()), "bytes": tree.bytes,
                "peak": tree.peak, "budget": tree.budget, **tree.counts}
