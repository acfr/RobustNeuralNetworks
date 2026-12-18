# This file is a part of the RobustNeuralNetworks package. License is MIT: https://github.com/acfr/RobustNeuralNetworks/blob/main/LICENSE

"""Tests for the properties every REN gets from `RENBase`: contraction, and the
equilibrium layer and its gradients.

TODO(torch): the RENs are not yet implemented in PyTorch, so these tests are JAX-only.

Designed and reviewed by the Authors, written with Claude Code.
"""

import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from flax import linen as nn  # noqa: E402
from flax.linen import initializers as init  # noqa: E402

from robustnn import ren_base_jax, ren_jax as ren  # noqa: E402
from robustnn.ren_base_jax import tril_equlibrium_layer  # noqa: E402

from helpers import (  # noqa: E402
    TOL,
    init_model,
    random_qsr,
    ren_contraction_metric,
    weighted_norm2,
)

# Problem size for REN tests (nu, nx, nv, ny)
NU, NX, NV, NY = 3, 4, 8, 2

# All three RENs, with the extra arguments each one needs
REN_MODELS = [
    (ren.ContractingREN, {}),
    (ren.LipschitzREN, {"gamma": 2.0}),
    (ren.GeneralREN, dict(zip("QSR", random_qsr(NU, NY)))),
]
REN_IDS = ["contracting", "lipschitz", "general"]
BIASES = dict(x_bias_init=init.normal(), v_bias_init=init.normal(),
              y_bias_init=init.normal())


@pytest.mark.parametrize("model_cls, kwargs", REN_MODELS, ids=REN_IDS)
@pytest.mark.parametrize("abar", [1.0, 0.9])
@pytest.mark.parametrize("init_method", ["random", "long_memory"])
@pytest.mark.parametrize("do_polar_param", [True, False])
def test_contraction(jax_backend, model_cls, kwargs, abar, init_method, do_polar_param):
    """Over one step from any two states with the same input, each REN contracts in
    its metric at rate `abar`. The "random" init checks the feedback through the
    equilibrium layer. The "long_memory" init has no feedback (`B1 = C1 = 0`) but makes
    the bound nearly tight (contraction rate close to `abar`)."""
    model = model_cls(
        NU, NX, NV, NY, abar=abar, init_method=init_method,
        do_polar_param=do_polar_param, **BIASES, **kwargs
    )
    params, x0, u = init_model(model, horizon=20)
    xa = 10 * x0
    xb = jax.random.normal(jax.random.key(2), x0.shape)

    xa1, _ = model.apply(params, xa, u[0])
    xb1, _ = model.apply(params, xb, u[0])

    P = ren_contraction_metric(model, params)
    lhs = weighted_norm2(xa1 - xb1, P)
    rhs = abar**2 * weighted_norm2(xa - xb, P)
    assert jnp.all(lhs <= rhs * (1 + TOL))


def reference_equilibrium_layer(activation, D11, b):
    """Forward substitution with no custom VJP or jit, so autodiff unrolls the solver."""
    w = jnp.zeros_like(b)
    for i in range(D11.shape[0]):
        w = w.at[..., i].set(activation(w[..., :i] @ D11.T[:i, i] + b[..., i]))
    return w


def rel_err(a, b):
    """Max error relative to the scale of `a` (at least 1)."""
    return jnp.max(jnp.abs(a - b)) / jnp.maximum(jnp.max(jnp.abs(a)), 1.0)


@pytest.mark.parametrize("q", [1, 7])
@pytest.mark.parametrize("batch_shape", [(), (3, 4)])
@pytest.mark.parametrize("activation", [nn.relu, nn.tanh], ids=["relu", "tanh"])
def test_equilibrium_layer_vjp(jax_backend, q, batch_shape, activation):
    """The equilibrium layer solves `w = activation(D11 w + b)`, and its gradients
    match autodiff through the reference solver (in float64, for tight tolerances).
    Only the strict lower triangle of `D11` gets a gradient."""
    with jax.enable_x64(True):
        k1, k2, k3 = jax.random.split(jax.random.key(q), 3)
        D11 = jnp.tril(jax.random.normal(k1, (q, q)), k=-1)
        b = jax.random.normal(k2, batch_shape + (q,))
        g = jax.random.normal(k3, batch_shape + (q,))

        def loss(layer, D11, b):
            return jnp.sum(g * layer(activation, D11, b))

        w = tril_equlibrium_layer(activation, D11, b)
        dD11, db = jax.grad(loss, (1, 2))(tril_equlibrium_layer, D11, b)
        rD11, rb = jax.grad(loss, (1, 2))(reference_equilibrium_layer, D11, b)

        assert rel_err(w, activation(w @ D11.T + b)) < 1e-14
        assert rel_err(dD11, rD11) < 1e-12
        assert rel_err(db, rb) < 1e-12
        assert jnp.all(jnp.triu(dD11) == 0)


def test_ren_gradients_vjp(jax_backend, monkeypatch):
    """Gradients through a whole REN rollout with the equilibrium layer match autodiff
    through the reference solver (float64), including through the direct-to-explicit
    map."""
    with jax.enable_x64(True):
        model = ren.ContractingREN(
            NU, NX, NV, NY, activation=nn.tanh, param_dtype=jnp.float64
        )
        params, x0, u = init_model(model)

        def loss(params, x0, u):
            xT, y = model.simulate_sequence(params, x0, u)
            return jnp.sum(xT**2) + jnp.sum(y**2)

        # Jitted for speed. Each call jits a new lambda: jitting the same function
        # twice reuses its first trace, which would hide the monkeypatched layer
        grad_func = jax.grad(loss, argnums=(0, 1, 2))
        jit_grads = lambda: jax.jit(lambda *a: grad_func(*a))(params, x0, u)

        # Patch the layer where `RENBase` looks it up, not where it is defined
        layer = jit_grads()
        monkeypatch.setattr(
            ren_base_jax, "tril_equlibrium_layer", reference_equilibrium_layer
        )
        reference = jit_grads()

        errors = jax.tree.leaves(jax.tree.map(rel_err, layer, reference))
        assert max(errors) < 1e-10
