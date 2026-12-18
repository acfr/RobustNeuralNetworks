# This file is a part of the RobustNeuralNetworks package. License is MIT: https://github.com/acfr/RobustNeuralNetworks/blob/main/LICENSE

"""Tests for the contracting R2DN.

TODO(torch): R2DN is not yet implemented in PyTorch, so the shared tests are
skipped for the torch backend and the JAX-only tests are not collected for it.
"""

import numpy as np
import pytest

import golden
from backends import check_contract, check_golden, make_inputs

NETWORK = "r2dn"


def _config(hidden, init_method="long_memory"):
    return {"input_size": 5, "state_size": 3, "features": 4, "output_size": 2,
            "hidden": hidden, "init_method": init_method}


@pytest.mark.parametrize("batches", [1, 4])
@pytest.mark.parametrize("hidden", [[2], [2, 2], [4, 3, 2]])
@pytest.mark.parametrize("init_method", ["random", "long_memory"])
def test_contracting_r2dn(backend, batches, hidden, init_method):
    config = _config(hidden, init_method)
    inputs = make_inputs(NETWORK, config, batches)
    net = backend.build(NETWORK, config, inputs)
    check_contract(net, inputs, {"next_state": (batches, 3), "y": (batches, 2)})


def test_r2dn_simulate_and_contraction(jax_backend):
    import jax
    import jax.numpy as jnp
    from helpers import compute_p_contractingr2dn

    nu, nx, ny, horizon = 5, 3, 2, 3
    config = _config([2, 2])
    inputs = make_inputs(NETWORK, config, 4)
    net = jax_backend.build(NETWORK, config, inputs)
    model, params = net.model, net.params
    x1, u = jnp.asarray(inputs["state"]), jnp.asarray(inputs["u"])

    seq = jax.random.normal(jax.random.key(0), (horizon, 4, nu))
    xT, ys = jax.jit(model.simulate_sequence)(params, x1, seq)
    assert ys.shape == (horizon, 4, ny) and xT.shape == x1.shape

    x0 = 10 * jax.random.normal(jax.random.key(1), x1.shape)
    xn0, _ = model.apply(params, x0, u)
    xn1, _ = model.apply(params, x1, u)
    P = compute_p_contractingr2dn(model, params)

    def norm2(x):
        return jnp.sum((x @ P.T) * x, axis=-1)
    assert bool(jnp.all(norm2(xn0 - xn1) - norm2(x0 - x1) <= 1e-4))


# Problem size for the JAX-only property checks (nu, nx, nv, ny) and LBDN hidden layers
NU, NX, NV, NY = 3, 4, 8, 2
HIDDEN = (8, 8)


def _random_r2dn(**kw):
    """A JAX `ContractingR2DN` with random biases."""
    from flax.linen import initializers as init
    from robustnn.r2dn_jax import ContractingR2DN

    biases = {k: init.normal() for k in
              ("x_bias_init", "v_bias_init", "y_bias_init", "network_bias_init")}
    return ContractingR2DN(NU, NX, NV, NY, HIDDEN, **biases, **kw)


@pytest.mark.parametrize("init_method", ["random", "long_memory"])
@pytest.mark.parametrize("do_polar_param", [True, False])
def test_r2dn_contraction(jax_backend, init_method, do_polar_param):
    """Over one step from any two states with the same input, an R2DN contracts in its
    metric. The "random" init checks the feedback through the LBDN. The "long_memory"
    init has no feedback (`B1 = C1 = 0`) but makes the bound nearly tight."""
    # TODO(torch): needs the contraction metric of the PyTorch parameterisation.
    import jax
    import jax.numpy as jnp
    from helpers import TOL, compute_p_contractingr2dn, init_model, weighted_norm2

    model = _random_r2dn(init_method=init_method, do_polar_param=do_polar_param)
    params, x0, u = init_model(model)
    xa = 10 * x0
    xb = jax.random.normal(jax.random.key(2), x0.shape)

    xa1, _ = model.apply(params, xa, u[0])
    xb1, _ = model.apply(params, xb, u[0])

    P = compute_p_contractingr2dn(model, params)
    lhs = weighted_norm2(xa1 - xb1, P)
    rhs = weighted_norm2(xa - xb, P)
    assert jnp.all(lhs <= rhs * (1 + TOL))


def test_r2dn_rollout(jax_backend):
    """Simulating a sequence matches a manual loop over the explicit model."""
    # TODO(torch): `simulate_sequence` has no PyTorch counterpart yet.
    from helpers import allclose, init_model

    model = _random_r2dn(init_method="random")
    params, x0, u = init_model(model)
    e = model.direct_to_explicit(params)
    xT, y = model.simulate_sequence(params, x0, u)

    x = x0
    for t in range(u.shape[0]):
        x, yt = model.explicit_call(params, x, u[t], e)
        assert allclose(y[t], yt)
    assert allclose(xT, x)


def test_r2dn_init_output_zero(backend):
    """With `init_output_zero`, the output is zero at initialisation."""
    config = {**_config([4, 4]), "init_output_zero": True}
    inputs = make_inputs(NETWORK, config, 4)
    net = backend.build(NETWORK, config, inputs)
    np.testing.assert_allclose(net.forward(inputs)["y"], 0.0, atol=1e-6)


def test_r2dn_identity_output(backend):
    """With `identity_output`, the output is the state, `y_t = x_t`."""
    config = {**_config([4, 4]), "output_size": 3, "identity_output": True}
    inputs = make_inputs(NETWORK, config, 4)
    net = backend.build(NETWORK, config, inputs)
    np.testing.assert_allclose(net.forward(inputs)["y"], inputs["state"], atol=1e-5)


def test_r2dn_init_long_memory(jax_backend):
    """With the "long_memory" init, the eigenvalues of `A` lie in `[0.95, 1]`."""
    # TODO(torch): needs `direct_to_explicit` in PyTorch.
    from helpers import TOL, init_model

    model = _random_r2dn(init_method="long_memory")
    params, _, _ = init_model(model)
    A = model.direct_to_explicit(params).A
    r = np.abs(np.linalg.eigvals(np.asarray(A)))
    assert np.all(r >= 0.95 - TOL) and np.all(r <= 1 + TOL)


@pytest.mark.parametrize("case", golden.cases(NETWORK), ids=golden.case_id)
@pytest.mark.parametrize("explicit", [False, True], ids=["forward", "explicit"])
def test_r2dn_matches_golden(backend, case, explicit):
    check_golden(backend, NETWORK, case, explicit)
