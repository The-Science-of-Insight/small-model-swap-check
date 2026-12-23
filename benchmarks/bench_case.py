"""Benchmark case for swap_check: make(n, rng) returns a zero-argument call to time."""
import numpy as np

import small_model_swap_check as tool

SIZES = {"small": 200, "large": 5000}


def make(n, rng):
    hosted = (rng.random(n) < 0.85).astype(int)
    small = np.where(rng.random(n) < 0.9, hosted, 1 - hosted)
    groups = rng.integers(0, max(2, n // 20), n)
    return lambda: tool.check(small, hosted, groups=groups, boot=500)
