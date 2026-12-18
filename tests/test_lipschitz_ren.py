# This file is a part of the RobustNeuralNetworks package. License is MIT: https://github.com/acfr/RobustNeuralNetworks/blob/main/LICENSE

"""Tests for `LipschitzREN`.

TODO(torch): LipschitzREN is not yet implemented in PyTorch, so the shared tests
are skipped for the torch backend and the JAX-only tests are not collected for it.
"""

import numpy as np
import pytest

import golden
from backends import check_contract, check_golden, make_inputs

NETWORK = "lipschitz_ren"


# (nu, ny, d22_zero) for the JAX-only property checks. `nu < ny` without `d22_zero`
# fails to build on the current code, so it comes with the new REN in 7.2. See
# https://github.com/nic-barbara/robustnn-dev/issues/4
SIZES = [(3, 2, False), (3, 2, True), (2, 3, True)]


@pytest.mark.parametrize("gamma", [0.5, 1.0, 5.0])
@pytest.mark.parametrize("activation", ["relu", "tanh", "identity"])
def test_lipschitz_ren(backend, gamma, activation):
    nu, nx, nv, ny = 4, 3, 5, 2
    config = {"input_size": nu, "state_size": nx, "features": nv, "output_size": ny,
              "gamma": gamma, "activation": activation}
    inputs = make_inputs(NETWORK, config, 4)
    net = backend.build(NETWORK, config, inputs)
    check_contract(net, inputs, {"next_state": (4, nx), "y": (4, ny)})

    # Same initial state => one-step output gain is bounded by gamma.
    assert net.gains(200).max() <= gamma + 1e-3


def test_lipschitz_ren_identity_output_unsupported(backend):
    config = {"input_size": 3, "state_size": 3, "features": 4, "output_size": 3,
              "identity_output": True}
    with pytest.raises(NotImplementedError):
        backend.build(NETWORK, config, make_inputs(NETWORK, config, 2))


@pytest.mark.parametrize("nu, ny, d22_zero", SIZES)
def test_lipschitz_ren_sequence_bound(jax_backend, nu, ny, d22_zero):
    """A `LipschitzREN`'s sequence Jacobian has norm at most `gamma`. Catches gross
    errors (e.g. a wrong scaling), not mild violations."""
    # TODO(torch): needs `simulate_sequence` in PyTorch.
    import jax.numpy as jnp
    from flax.linen import initializers as init
    from helpers import TOL, init_model, sequence_jacobians
    from robustnn.ren_jax import LipschitzREN

    gamma = 2.0
    model = LipschitzREN(nu, 4, 8, ny, gamma=gamma, d22_zero=d22_zero,
                         x_bias_init=init.normal(), v_bias_init=init.normal(),
                         y_bias_init=init.normal())
    params, x0, u = init_model(model, horizon=20)
    J = sequence_jacobians(model, params, x0, u)
    assert jnp.max(jnp.linalg.svd(J, compute_uv=False)[:, 0]) <= gamma * (1 + TOL)


@pytest.mark.parametrize("nu, ny, d22_zero", SIZES)
def test_lipschitz_ren_matches_general(jax_backend, nu, ny, d22_zero):
    """A `LipschitzREN` has the same explicit params as a `GeneralREN` with
    `Q = -I / gamma`, `S = 0`, `R = gamma I`."""
    # TODO(torch): needs `direct_to_explicit` for both RENs in PyTorch.
    import jax
    import jax.numpy as jnp
    from helpers import allclose, init_model
    from robustnn.ren_jax import GeneralREN, LipschitzREN

    gamma = 2.0
    model = LipschitzREN(nu, 4, 8, ny, gamma=gamma, d22_zero=d22_zero)
    qsr_model = GeneralREN(
        nu, 4, 8, ny, Q=-jnp.identity(ny) / gamma, S=jnp.zeros((nu, ny)),
        R=gamma * jnp.identity(nu), d22_zero=d22_zero
    )

    # Random X3, Y3, Z3, so that D22 is not close to 0
    params, _, _ = init_model(model)
    keys = jax.random.split(jax.random.key(5), 3)
    for key, name in zip(keys, ["X3", "Y3", "Z3"]):
        params["params"][name] = jax.random.normal(key, params["params"][name].shape)

    e = model.direct_to_explicit(params)
    e_qsr = qsr_model.direct_to_explicit(params)
    for name in e.__dataclass_fields__:
        assert allclose(getattr(e, name), getattr(e_qsr, name)), name


def test_lipschitz_ren_init_output_zero(backend):
    """With `init_output_zero`, the output is zero at initialisation."""
    config = {"input_size": 3, "state_size": 3, "features": 4, "output_size": 2,
              "gamma": 2.0, "init_output_zero": True}
    inputs = make_inputs(NETWORK, config, 4)
    net = backend.build(NETWORK, config, inputs)
    np.testing.assert_allclose(net.forward(inputs)["y"], 0.0, atol=1e-6)


@pytest.mark.parametrize("case", golden.cases(NETWORK), ids=golden.case_id)
@pytest.mark.parametrize("explicit", [False, True], ids=["forward", "explicit"])
def test_lipschitz_ren_matches_golden(backend, case, explicit):
    check_golden(backend, NETWORK, case, explicit)
