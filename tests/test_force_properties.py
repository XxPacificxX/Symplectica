"""Property checks using randomized, deterministic finite Newtonian systems."""

from __future__ import annotations

import unittest

import numpy as np

from nbody.validation import reference_acceleration

try:
    from hypothesis import given, settings
    from hypothesis import strategies as st
except ModuleNotFoundError as error:
    raise unittest.SkipTest("Hypothesis development extra unavailable") from error


class ForceProperties(unittest.TestCase):
    @settings(max_examples=30, deadline=None, derandomize=True)
    @given(st.integers(0, 2**32 - 1), st.integers(2, 20))
    def test_translation_permutation_and_total_force(self, seed, n):
        rng = np.random.default_rng(seed)
        pos, masses = rng.normal(size=(n, 3)), rng.uniform(0.1, 2, n)
        order = rng.permutation(n)
        acc = reference_acceleration(pos, masses, 1.0, 0.15)
        shifted = reference_acceleration(pos[order] + [3, -2, 1], masses[order], 1.0, 0.15)
        np.testing.assert_allclose(shifted, acc[order], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(masses @ acc, np.zeros(3), atol=1e-12)
