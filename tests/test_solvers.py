# This file is a part of the RobustNeuralNetworks package. License is MIT: https://github.com/acfr/RobustNeuralNetworks/blob/main/LICENSE

"""Tests for the fixed-point solvers.

* `robustnn.solvers`: the operator-splitting solvers for the equilibrium layer
  `w = activation(w @ D11.T + b)` (Forward-Backward, Peaceman-Rachford,
  Douglas-Rachford), and the Davis-Yin solver behind the MonLipNet/BiLipNet
  inverse (tested through both backends' inverse).
* The equilibrium layers built on them: `tril_equlibrium_layer` and
  `full_equilibrium_layer` (with implicit-function-theorem gradients) in
  `robustnn.ren_base_jax`, and their PyTorch ports in `robustnn.ren_torch`.

Every activation that is monotone with slope in [0, 1] is documented as
supported, so all of them are checked against the fixed-point equation.
"""

import numpy as np
import pytest

from backends import make_inputs

SOLVERS = ["ForwardBackwardSplit", "PeacemanRachfordSplit", "DouglasRachfordSplit"]
ACTIVATIONS = ["relu", "tanh", "identity"]


def _problem(n=6, batch=4, seed=0, lower=False, norm=0.5):
    """A well-posed equilibrium problem: `D11` with spectral norm `norm` < 1
    (strictly lower-triangular if `lower`) and a batch of biases `b`."""
    rng = np.random.default_rng(seed)
    D = rng.standard_normal((n, n)).astype(np.float32)
    if lower:
        D = np.tril(D, -1)
    D = (norm * D / np.linalg.norm(D, 2)).astype(np.float32)
    b = rng.standard_normal((batch, n)).astype(np.float32)
    return D, b


def _jax_act(name):
    import flax.linen as nn

    return {"relu": nn.relu, "tanh": nn.tanh, "identity": lambda x: x}[name]


def _np_act(name):
    return {"relu": lambda v: np.maximum(0, v), "tanh": np.tanh,
            "identity": lambda v: v}[name]


def _solver(name):
    from robustnn import solvers

    return getattr(solvers, name)


def _residual(w, activation, D, b):
    """Max violation of the fixed-point equation `w = activation(w @ D.T + b)`."""
    w = np.asarray(w)
    return np.abs(w - _np_act(activation)(w @ D.T + b)).max()


# ---------------------------------------------------------------------------
# Equilibrium-layer splitting solvers (JAX)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("activation", ACTIVATIONS)
@pytest.mark.parametrize("solver", SOLVERS)
def test_solver_finds_equilibrium(jax_backend, solver, activation):
    D, b = _problem()
    w = _solver(solver)(_jax_act(activation), D, b)
    assert w.shape == b.shape
    assert _residual(w, activation, D, b) < 1e-5


@pytest.mark.parametrize("solver", SOLVERS)
def test_solver_identity_activation_is_linear_solve(jax_backend, solver):
    # With the identity, w = w @ D.T + b is linear: w = b @ inv(I - D.T).
    D, b = _problem()
    w = _solver(solver)(_jax_act("identity"), D, b)
    expected = np.linalg.solve(np.eye(len(D)) - D, b.T).T
    np.testing.assert_allclose(w, expected, atol=1e-5)


@pytest.mark.parametrize("activation", ["relu", "identity"])
@pytest.mark.parametrize("solver", SOLVERS)
def test_solver_matches_triangular_solve(jax_backend, solver, activation):
    from robustnn.ren_base_jax import tril_equlibrium_layer

    D, b = _problem(lower=True)
    act = _jax_act(activation)
    np.testing.assert_allclose(_solver(solver)(act, D, b),
                               tril_equlibrium_layer(act, D, b), atol=1e-5)


@pytest.mark.parametrize("solver", SOLVERS)
def test_solver_jit(jax_backend, solver):
    import jax

    D, b = _problem()
    act, solve = _jax_act("relu"), _solver(solver)
    jitted = jax.jit(lambda D, b: solve(act, D, b))
    np.testing.assert_allclose(jitted(D, b), solve(act, D, b), atol=1e-6)


@pytest.mark.parametrize("solver", SOLVERS)
def test_solver_iteration_controls(jax_backend, solver):
    D, b = _problem()
    act, solve = _jax_act("relu"), _solver(solver)

    # `max_iter=0` returns the initial guess (zeros).
    np.testing.assert_array_equal(solve(act, D, b, max_iter=0), 0.0)
    # A huge `tol` stops after the first iteration.
    np.testing.assert_array_equal(solve(act, D, b, tol=1e9), solve(act, D, b, max_iter=1))
    # More iterations get closer to the equilibrium.
    assert (_residual(solve(act, D, b, max_iter=2), "relu", D, b)
            > _residual(solve(act, D, b), "relu", D, b))


@pytest.mark.parametrize("solver", SOLVERS)
def test_solver_step_size(jax_backend, solver):
    D, b = _problem()
    for alpha in (0.3, 0.6, 0.9):
        w = _solver(solver)(_jax_act("relu"), D, b, alpha=alpha, max_iter=1000)
        assert _residual(w, "relu", D, b) < 1e-5, alpha


@pytest.mark.parametrize("solver", SOLVERS)
def test_solver_unbatched_bias(jax_backend, solver):
    D, b = _problem()
    act, solve = _jax_act("relu"), _solver(solver)
    batched = solve(act, D, b)
    for i in range(len(b)):
        w = solve(act, D, b[i])
        assert w.shape == b[i].shape
        np.testing.assert_allclose(w, batched[i], atol=1e-5)


# ---------------------------------------------------------------------------
# REN equilibrium layers (JAX)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("activation", ACTIVATIONS)
def test_tril_equilibrium_layer_is_exact(jax_backend, activation):
    from robustnn.ren_base_jax import tril_equlibrium_layer

    D, b = _problem(lower=True)
    w = tril_equlibrium_layer(_jax_act(activation), D, b)
    assert _residual(w, activation, D, b) < 1e-6


@pytest.mark.parametrize("activation", ACTIVATIONS)
def test_full_equilibrium_layer_finds_equilibrium(jax_backend, activation):
    from robustnn.ren_base_jax import full_equilibrium_layer

    D, b = _problem()
    w = full_equilibrium_layer(_jax_act(activation), D, b)
    assert _residual(w, activation, D, b) < 1e-5


def _grads(layer, D, b, seed=1):
    """Gradients of a squared-error loss through `layer` w.r.t. (D11, b)."""
    import jax
    import jax.numpy as jnp

    target = np.random.default_rng(seed).standard_normal(b.shape).astype(np.float32)

    def loss(D, b):
        return jnp.sum((layer(D, b) - target) ** 2)

    return [np.asarray(g) for g in jax.grad(loss, argnums=(0, 1))(D, b)]


def test_full_equilibrium_layer_gradient_matches_triangular(jax_backend):
    # For a lower-triangular D11 the triangular solve is exact and differentiated
    # directly, so the implicit (IFT) gradients of the full layer must match it on
    # the entries the triangular solve uses.
    from robustnn.ren_base_jax import full_equilibrium_layer, tril_equlibrium_layer

    D, b = _problem(lower=True)
    act = _jax_act("relu")
    gD_full, gb_full = _grads(lambda D, b: full_equilibrium_layer(act, D, b), D, b)
    gD_tril, gb_tril = _grads(lambda D, b: tril_equlibrium_layer(act, D, b), D, b)
    lower = np.tril(np.ones_like(D, dtype=bool), -1)
    np.testing.assert_allclose(gb_full, gb_tril, atol=1e-5)
    np.testing.assert_allclose(gD_full[lower], gD_tril[lower], atol=1e-5)


def test_full_equilibrium_layer_gradient_matches_unrolled(jax_backend):
    # For a contracting D11, differentiating through many plain fixed-point
    # iterations converges to the implicit gradient.
    import jax
    from robustnn.ren_base_jax import full_equilibrium_layer

    D, b = _problem()
    act = _jax_act("relu")

    def unrolled(D, b):
        return jax.lax.fori_loop(0, 300, lambda _, w: act(w @ D.T + b), 0.0 * b)

    gD_full, gb_full = _grads(lambda D, b: full_equilibrium_layer(act, D, b), D, b)
    gD_unr, gb_unr = _grads(unrolled, D, b)
    np.testing.assert_allclose(gb_full, gb_unr, atol=1e-4)
    np.testing.assert_allclose(gD_full, gD_unr, atol=1e-4)


# ---------------------------------------------------------------------------
# PyTorch ports (robustnn.ren_torch)
# ---------------------------------------------------------------------------
def _torch_act(name):
    import torch

    return {"relu": torch.relu, "tanh": torch.tanh, "identity": lambda x: x}[name]


@pytest.mark.parametrize("activation", ACTIVATIONS)
def test_torch_tril_layer_matches_jax(jax_backend, torch_backend, activation):
    import torch
    from robustnn.ren_base_jax import tril_equlibrium_layer
    from robustnn.ren_torch import tril_equilibrium_layer

    D, b = _problem(lower=True)
    w = tril_equilibrium_layer(_torch_act(activation), torch.tensor(D), torch.tensor(b))
    assert _residual(w.numpy(), activation, D, b) < 1e-6
    np.testing.assert_allclose(
        w.numpy(), tril_equlibrium_layer(_jax_act(activation), D, b), atol=1e-6)


def test_torch_tril_layer_gradient_matches_jax(jax_backend, torch_backend):
    import torch
    from robustnn.ren_base_jax import tril_equlibrium_layer
    from robustnn.ren_torch import tril_equilibrium_layer

    D, b = _problem(lower=True)
    target = np.random.default_rng(1).standard_normal(b.shape).astype(np.float32)
    tD = torch.tensor(D, requires_grad=True)
    tb = torch.tensor(b, requires_grad=True)
    w = tril_equilibrium_layer(torch.tanh, tD, tb)
    ((w - torch.tensor(target)) ** 2).sum().backward()

    act = _jax_act("tanh")
    gD, gb = _grads(lambda D, b: tril_equlibrium_layer(act, D, b), D, b)
    lower = np.tril(np.ones_like(D, dtype=bool), -1)
    np.testing.assert_allclose(tb.grad.numpy(), gb, atol=1e-5)
    np.testing.assert_allclose(tD.grad.numpy()[lower], gD[lower], atol=1e-5)


@pytest.mark.parametrize("activation", ACTIVATIONS)
def test_torch_full_layer_finds_equilibrium(torch_backend, activation):
    import torch
    from robustnn.ren_torch import solve_full_layer

    D, b = _problem()
    w = solve_full_layer(_torch_act(activation), torch.tensor(D), torch.tensor(b))
    assert _residual(w.numpy(), activation, D, b) < 1e-5


def test_torch_full_layer_matches_jax_douglas_rachford(jax_backend, torch_backend):
    import torch
    from robustnn.ren_torch import solve_full_layer

    D, b = _problem()
    w = solve_full_layer(torch.relu, torch.tensor(D), torch.tensor(b))
    expected = _solver("DouglasRachfordSplit")(_jax_act("relu"), D, b)
    np.testing.assert_allclose(w.numpy(), expected, atol=1e-5)


# ---------------------------------------------------------------------------
# Davis-Yin splitting: the MonLipNet / BiLipNet inverse (both backends)
# ---------------------------------------------------------------------------
def _monotone_config(network, mu=0.5, nu=4.0):
    config = {"input_size": 3, "units": [4, 4], "mu": mu, "nu": nu, "tau": nu / mu,
              "is_mu_fixed": True, "is_nu_fixed": True}
    return config | {"depth": 2} if network == "bilipnet" else config


def _inverse_error(net, inputs, **solver):
    rec = net.invert(inputs, net.forward(inputs), **solver)["x"]
    return np.abs(rec - inputs["x"]).max()


@pytest.mark.parametrize("network", ["monlipnet", "bilipnet"])
def test_davis_yin_converges_with_iterations(backend, network):
    config = _monotone_config(network)
    inputs = make_inputs(network, config, 6)
    net = backend.build(network, config, inputs)
    errors = [_inverse_error(net, inputs, iterations=k) for k in (5, 50, 500)]
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 1e-4


@pytest.mark.parametrize("Lambda", [0.5, 1.0, 1.5])
@pytest.mark.parametrize("alpha", [0.05, 0.1])
def test_davis_yin_step_sizes(backend, alpha, Lambda):
    # Small steps converge for any relaxation in (0, 2); the smallest step and
    # relaxation are the slowest, hence the generous iteration budget.
    config = _monotone_config("monlipnet")
    inputs = make_inputs("monlipnet", config, 6)
    net = backend.build("monlipnet", config, inputs)
    assert _inverse_error(net, inputs, alpha=alpha, Lambda=Lambda, iterations=3000) < 1e-4


@pytest.mark.parametrize("mu,nu", [(1.0, 2.0), (0.5, 4.0), (0.9, 1.0)])
def test_davis_yin_default_step_size(backend, mu, nu):
    # The default step (alpha=None) adapts to the bounds; Lambda defaults to 1.
    config = _monotone_config("monlipnet", mu, nu)
    inputs = make_inputs("monlipnet", config, 6)
    net = backend.build("monlipnet", config, inputs)
    assert _inverse_error(net, inputs, alpha=None, Lambda=1.0, iterations=1000) < 1e-4


def test_davis_yin_default_step_size_large_distortion(backend):
    # With distortion nu / mu = 100 the inverse problem is badly conditioned and
    # converges slowly, but the default step still converges (no divergence).
    config = _monotone_config("monlipnet", 0.1, 10.0)
    inputs = make_inputs("monlipnet", config, 6)
    net = backend.build("monlipnet", config, inputs)
    errors = [_inverse_error(net, inputs, iterations=k) for k in (200, 1000, 3000)]
    assert np.all(np.isfinite(errors))
    assert errors[0] > errors[1] > errors[2]


def test_davis_yin_step_size_is_inverse_lipschitz_constant(jax_backend):
    from robustnn.solvers import davis_yin_step_size

    config = _monotone_config("monlipnet")
    net = jax_backend.build("monlipnet", config, make_inputs("monlipnet", config, 2))
    e = net.model.direct_to_explicit(net.params)
    L = (e.nu - e.mu) / e.mu * np.linalg.norm(np.asarray(e.S), 2) ** 2
    np.testing.assert_allclose(davis_yin_step_size(e), 1 / L, rtol=1e-5)
