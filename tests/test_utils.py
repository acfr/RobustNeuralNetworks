# This file is a part of the RobustNeuralNetworks package. License is MIT: https://github.com/acfr/RobustNeuralNetworks/blob/main/LICENSE

"""Tests for the Cayley transform in `robustnn.utils`, shared by the Sandwich layers and
the orthogonal layers.

TODO(torch): these check the JAX `cayley` only.

Designed and reviewed by the Authors, written with Claude Code.
"""

import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402

from robustnn.utils import cayley, cayley_b  # noqa: E402

from helpers import allclose  # noqa: E402

# Size of the stacked matrix `W = [U; V]`: `U` is `(N, N)` and `V` is `(M, N)`
N, M = 3, 5


def random_stacked():
    """Random stacked matrix `W = [U; V]`, shape `(N + M, N)`."""
    return jax.random.normal(jax.random.key(0), (N + M, N))


@pytest.mark.parametrize("wide", [False, True], ids=["tall", "wide"])
def test_cayley_orthonormal(jax_backend, wide):
    """`cayley` has orthonormal columns for a tall `W`, and orthonormal rows for a
    wide one."""
    W = random_stacked()
    if wide:
        Q = cayley(W.T)
        assert allclose(Q @ Q.T, jnp.eye(N))
    else:
        Q = cayley(W)
        assert allclose(Q.T @ Q, jnp.eye(N))


def test_cayley_b(jax_backend):
    """`cayley_b` is the `B` block of `cayley`."""
    W = random_stacked()
    B_T = cayley(W, return_split=True)[1]
    assert allclose(cayley_b(W), B_T)
