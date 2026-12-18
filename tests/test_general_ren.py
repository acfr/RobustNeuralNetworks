# This file is a part of the RobustNeuralNetworks package. License is MIT: https://github.com/acfr/RobustNeuralNetworks/blob/main/LICENSE

"""Tests for `GeneralREN`.

TODO(torch): GeneralREN is not yet implemented in PyTorch, so the shared tests
are skipped for the torch backend and the JAX-only tests are not collected for it.
"""

import numpy as np
import pytest

import golden
from backends import build_jax_model, check_contract, check_golden, make_inputs, make_qsr

NETWORK = "general_ren"


def _config(nu, nx, nv, ny, **kw):
    Q, S, R = make_qsr(nu, ny)
    return {"input_size": nu, "state_size": nx, "features": nv, "output_size": ny,
            "Q": Q, "S": S, "R": R, **kw}


@pytest.mark.parametrize("activation", ["relu", "tanh", "identity"])
@pytest.mark.parametrize("sizes", [(5, 3, 4, 2), (2, 2, 3, 2)])
def test_general_ren(backend, activation, sizes):
    nu, nx, nv, ny = sizes
    config = _config(nu, nx, nv, ny, activation=activation, init_method="long_memory")
    inputs = make_inputs(NETWORK, config, 4)
    net = backend.build(NETWORK, config, inputs)
    check_contract(net, inputs, {"next_state": (4, nx), "y": (4, ny)})


def test_general_ren_valid_qsr(jax_backend):
    # TODO(torch): `check_valid_qsr` has no PyTorch counterpart yet.
    config = _config(5, 3, 4, 2)
    build_jax_model(NETWORK, config).check_valid_qsr()


def test_general_ren_invalid_qsr(jax_backend):
    nu, nx, nv, ny = 3, 3, 4, 2
    Q, S, R = make_qsr(nu, ny)
    bad = [
        dict(Q=np.eye(ny + 1), S=S, R=R),                  # wrong Q size
        dict(Q=Q, S=np.ones((ny, nu)), R=R),               # wrong S size
        dict(Q=Q, S=S, R=np.eye(nu + 1)),                  # wrong R size
        dict(Q=np.eye(ny), S=S, R=R),                      # Q not neg. definite
        dict(Q=Q, S=S, R=-np.eye(nu)),                     # Schur complement not PD
    ]
    for kw in bad:
        config = {"input_size": nu, "state_size": nx, "features": nv,
                  "output_size": ny, **kw}
        with pytest.raises(ValueError):
            build_jax_model(NETWORK, config).check_valid_qsr()


# (nu, ny, d22_zero) for the JAX-only property checks. `nu < ny` without `d22_zero`
# fails to build on the current code, so it comes with the new REN in 7.2. See
# https://github.com/nic-barbara/robustnn-dev/issues/4
SIZES = [(3, 2, False), (3, 2, True), (2, 3, True)]


@pytest.mark.parametrize("nu, ny, d22_zero", SIZES)
def test_general_ren_sequence_iqc(jax_backend, nu, ny, d22_zero):
    """A `GeneralREN`'s sequence Jacobian gives a PSD IQC supply matrix. Catches gross
    errors, not mild violations."""
    # TODO(torch): needs `simulate_sequence` in PyTorch.
    import jax.numpy as jnp
    from flax.linen import initializers as init
    from helpers import TOL, init_model, random_qsr, sequence_jacobians, supply_matrix
    from robustnn.ren_jax import GeneralREN

    Q, S, R = random_qsr(nu, ny)
    model = GeneralREN(nu, 4, 8, ny, Q=Q, S=S, R=R, d22_zero=d22_zero,
                       x_bias_init=init.normal(), v_bias_init=init.normal(),
                       y_bias_init=init.normal())
    model.check_valid_qsr()
    params, x0, u = init_model(model, horizon=20)
    J = sequence_jacobians(model, params, x0, u)

    eigs = jnp.linalg.eigvalsh(supply_matrix(J, Q, S, R))
    assert jnp.all(eigs[:, 0] >= -TOL * jnp.abs(eigs).max())


def test_general_ren_init_output_zero(backend):
    """With `init_output_zero` and `d22_zero=True`, the output is zero at
    initialisation."""
    config = _config(3, 3, 4, 2, init_output_zero=True, d22_zero=True)
    inputs = make_inputs(NETWORK, config, 4)
    net = backend.build(NETWORK, config, inputs)
    np.testing.assert_allclose(net.forward(inputs)["y"], 0.0, atol=1e-6)


def test_general_ren_init_output_zero_needs_d22_zero(backend):
    """`init_output_zero` raises an error with `S != 0` and no `d22_zero`, since `D22`
    then has the direct term `(-Q)^{-1} S^T`."""
    config = _config(3, 3, 4, 2, init_output_zero=True)
    with pytest.raises(ValueError, match="zero output"):
        backend.build(NETWORK, config, make_inputs(NETWORK, config, 2))


@pytest.mark.parametrize("case", golden.cases(NETWORK), ids=golden.case_id)
@pytest.mark.parametrize("explicit", [False, True], ids=["forward", "explicit"])
def test_general_ren_matches_golden(backend, case, explicit):
    check_golden(backend, NETWORK, case, explicit)
