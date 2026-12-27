"""The random numbers of llama.cpp's final sampling stage.

llama.cpp draws with `std::mt19937` seeded with the request seed (`src/llama-sampler.cpp:1406-1422`) and
turns it into a number in [0, 1) with `std::uniform_real_distribution<double>` (`src/llama-sampler.cpp:1168`).

Python's `random.Random` is the same generator (MT19937) with another seeding rule. This module loads the
state that `std::mt19937(seed)` starts with into a `random.Random`, so the 32-bit outputs are equal.

The step from 32-bit outputs to a double is not fixed by the C++ standard. `uniform` uses the formula of
libstdc++ `std::generate_canonical<double, 53>` (GCC up to 15): two outputs x1, x2 give
(x1 + x2 * 2^32) / 2^64, computed in double arithmetic. A llama.cpp binary built with another standard
library can give other numbers for the same seed.
"""
from __future__ import annotations

import math
import random

_N = 624
_TWO32 = 4294967296.0
_TWO64 = 18446744073709551616.0


def initial_state(seed: int) -> list[int]:
    """The 624 state words of `std::mt19937(seed)`: x[0] = seed, x[i] = 1812433253 * (x[i-1] ^ (x[i-1] >> 30)) + i."""
    state = [seed & 0xFFFFFFFF]
    for i in range(1, _N):
        prev = state[-1]
        state.append((1812433253 * (prev ^ (prev >> 30)) + i) & 0xFFFFFFFF)
    return state


class Mt19937:
    """`std::mt19937` with the libstdc++ conversion to a double in [0, 1)."""

    def __init__(self, seed: int):
        self._rng = random.Random()
        # State version 3: the 624 words and the index. Index 624 makes the next call compute a new block.
        self._rng.setstate((3, tuple(initial_state(seed)) + (_N,), None))
        self.draws = 0
        """How many numbers `uniform` has returned (the tests use it)."""

    def next_u32(self) -> int:
        """The next 32-bit output."""
        return self._rng.getrandbits(32)

    def uniform(self) -> float:
        """A double in [0, 1), from two 32-bit outputs."""
        self.draws += 1
        total = float(self.next_u32())
        total += float(self.next_u32()) * _TWO32
        value = total / _TWO64
        if value >= 1.0:
            value = math.nextafter(1.0, 0.0)
        return value
