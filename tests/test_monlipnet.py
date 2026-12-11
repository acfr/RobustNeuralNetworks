# This file is a part of the RobustNeuralNetworks package. License is MIT: https://github.com/acfr/RobustNeuralNetworks/blob/main/LICENSE

"""Tests for `MonLipNet` (JAX and PyTorch).

A MonLipNet `f` is `mu`-strongly monotone and `nu`-Lipschitz:

    <f(a) - f(b), a - b> >= mu * |a - b|^2,     |f(a) - f(b)| <= nu * |a - b|,

with distortion `tau = nu / mu`. Any two of (mu, nu, tau) can be fixed; the
others are learned (or derived from the fixed pair).
"""

import numpy as np
import pytest

import golden
from backends import check_contract, check_golden, make_inputs

NETWORK = "monlipnet"

MU, NU, TAU = 0.5, 4.0, 8.0     # consistent: TAU == NU / MU

# Which of (mu, nu, tau) are fixed. Two fixed determine the third; otherwise the
# non-fixed ones are trainable.
FIXINGS = {
    "mu_nu": (True, True, False),
    "mu_tau": (True, False, True),
    "nu_tau": (False, True, True),
    "mu": (True, False, False),
    "nu": (False, True, False),
    "tau": (False, False, True),
    "none": (False, False, False),
}


def _config(units=(4,), size=3, fixed="mu_nu", **kw):
    mu_fixed, nu_fixed, tau_fixed = FIXINGS[fixed]
    return {"input_size": size, "units": list(units), "mu": MU, "nu": NU, "tau": TAU,
            "is_mu_fixed": mu_fixed, "is_nu_fixed": nu_fixed, "is_tau_fixed": tau_fixed,
            **kw}


def _pairs(net, n=200, seed=0):
    """Random input pairs: half far apart, half close together."""
    a = make_inputs(NETWORK, net.config, n, seed)["x"]
    b = make_inputs(NETWORK, net.config, n, seed + 1)["x"]
    b[n // 2:] = a[n // 2:] + 1e-2 * b[n // 2:]
    return a, b


def _monotonicity(net, n=200, seed=0):
    """<f(a) - f(b), a - b> / |a - b|^2 over random input pairs."""
    a, b = _pairs(net, n, seed)
    df = net.forward({"x": a})["y"] - net.forward({"x": b})["y"]
    dx = a - b
    return np.sum(df * dx, axis=1) / np.sum(dx ** 2, axis=1)


def _assert_guarantees(net, rtol=1e-3):
    """Monotone/Lipschitz bounds hold for the bounds the model reports."""
    lo, hi = net.bounds()
    assert 0 < lo < hi
    np.testing.assert_allclose(net.distortion(), hi / lo, rtol=1e-4)
    assert _monotonicity(net).min() >= lo * (1 - rtol)
    gains = net.gains(200)
    assert gains.min() >= lo * (1 - rtol)
    assert gains.max() <= hi * (1 + rtol)


@pytest.mark.parametrize("batches", [1, 5])
@pytest.mark.parametrize("units", [[3], [4, 4], [3, 3, 3]])
@pytest.mark.parametrize("fixed", FIXINGS)
def test_monlipnet_contract_and_bounds(backend, batches, units, fixed):
    size = 3
    config = _config(units, size, fixed)
    inputs = make_inputs(NETWORK, config, batches)
    net = backend.build(NETWORK, config, inputs)
    check_contract(net, inputs, {"y": (batches, size)})

    # Learnable bounds are initialised at the configured values.
    np.testing.assert_allclose(net.bounds(), [MU, NU], rtol=1e-5)
    _assert_guarantees(net)


@pytest.mark.parametrize("units", [[2, 5], [6]])
def test_monlipnet_hidden_width_differs_from_input(backend, units):
    config = _config(units, size=4)
    inputs = make_inputs(NETWORK, config, 5)
    net = backend.build(NETWORK, config, inputs)
    check_contract(net, inputs, {"y": (5, 4)})
    _assert_guarantees(net)


@pytest.mark.parametrize("activation", ["relu", "tanh", "sigmoid", "identity"])
def test_monlipnet_activations(backend, activation):
    config = _config((4, 4), act_fn=activation)
    inputs = make_inputs(NETWORK, config, 5)
    net = backend.build(NETWORK, config, inputs)
    check_contract(net, inputs, {"y": (5, 3)})
    _assert_guarantees(net)


@pytest.mark.parametrize("fixed,given", [
    ("mu_nu", {"mu": MU, "nu": NU}),
    ("mu_tau", {"mu": MU, "tau": TAU}),
    ("nu_tau", {"nu": NU, "tau": TAU}),
])
def test_monlipnet_derives_missing_bound(backend, fixed, given):
    mu_fixed, nu_fixed, tau_fixed = FIXINGS[fixed]
    config = {"input_size": 3, "units": [4], "is_mu_fixed": mu_fixed,
              "is_nu_fixed": nu_fixed, "is_tau_fixed": tau_fixed, **given}
    net = backend.build(NETWORK, config, make_inputs(NETWORK, config, 2))
    np.testing.assert_allclose(net.bounds(), [MU, NU], rtol=1e-5)
    np.testing.assert_allclose(net.distortion(), TAU, rtol=1e-5)


@pytest.mark.parametrize("fixed", FIXINGS)
def test_monlipnet_guarantees_hold_after_training(backend, fixed):
    config = _config((4, 4), fixed=fixed)
    inputs = make_inputs(NETWORK, config, 16)
    net = backend.build(NETWORK, config, inputs)
    net.train(inputs, steps=5, lr=0.1)

    # Fixed quantities stay put; two fixed quantities pin down the third.
    lo, hi = net.bounds()
    mu_fixed, nu_fixed, tau_fixed = FIXINGS[fixed]
    if mu_fixed:
        np.testing.assert_allclose(lo, MU, rtol=1e-5)
    if nu_fixed:
        np.testing.assert_allclose(hi, NU, rtol=1e-5)
    if tau_fixed:
        np.testing.assert_allclose(net.distortion(), TAU, rtol=1e-5)
    _assert_guarantees(net)


@pytest.mark.parametrize("fixed", ["mu", "nu", "tau", "none"])
def test_monlipnet_learnable_bounds_are_trained(backend, fixed):
    config = _config((4, 4), fixed=fixed)
    inputs = make_inputs(NETWORK, config, 16)
    net = backend.build(NETWORK, config, inputs)
    before = np.array(net.bounds())
    net.train(inputs, steps=5, lr=0.1)
    after = np.array(net.bounds())

    mu_fixed, nu_fixed, _ = FIXINGS[fixed]
    learnable = [not mu_fixed, not nu_fixed]
    assert np.all(np.abs(after - before)[learnable] > 1e-6)


@pytest.mark.parametrize("case", golden.cases(NETWORK), ids=golden.case_id)
def test_monlipnet_guarantees_hold_for_arbitrary_params(backend, case):
    # The golden parameters are randomly perturbed, i.e. arbitrary direct params.
    net = backend.build(NETWORK, case["config"], case["inputs"], case["params"])
    _assert_guarantees(net)


@pytest.mark.parametrize("units", [[3], [4, 4], [3, 3, 3]])
@pytest.mark.parametrize("fixed", ["mu_nu", "mu_tau", "nu_tau"])
def test_monlipnet_inverse_round_trip(backend, units, fixed):
    config = _config(units, fixed=fixed)
    inputs = make_inputs(NETWORK, config, 6)
    net = backend.build(NETWORK, config, inputs)
    rec = net.invert(inputs, net.forward(inputs))
    np.testing.assert_allclose(rec["x"], inputs["x"], atol=1e-3)


@pytest.mark.parametrize("case", golden.cases(NETWORK), ids=golden.case_id)
def test_monlipnet_inverse_round_trip_arbitrary_params(backend, case):
    net = backend.build(NETWORK, case["config"], case["inputs"], case["params"])
    rec = net.invert(case["inputs"], net.forward(case["inputs"]), iterations=1000)
    np.testing.assert_allclose(rec["x"], case["inputs"]["x"], atol=1e-3)


def test_monlipnet_eval_mode_caches_weights(torch_backend):
    # PyTorch caches the Cayley weights in eval mode; the cache must match the
    # training-mode weights and be refreshed after the parameters change.
    config = _config((4, 4))
    inputs = make_inputs(NETWORK, config, 5)
    net = torch_backend.build(NETWORK, config, inputs)
    y_train = net.forward(inputs)["y"]
    net.model.eval()
    np.testing.assert_allclose(net.forward(inputs)["y"], y_train, atol=1e-6)

    net.train(inputs, steps=2, lr=0.1)    # back in training mode, params change
    y_new = net.forward(inputs)["y"]
    assert not np.allclose(y_new, y_train)
    net.model.eval()
    np.testing.assert_allclose(net.forward(inputs)["y"], y_new, atol=1e-6)


def test_monlipnet_fixing_all_raises(jax_backend):
    config = {"input_size": 2, "units": [2], "is_mu_fixed": True,
              "is_nu_fixed": True, "is_tau_fixed": True}
    with pytest.raises(ValueError):
        jax_backend.build(NETWORK, config, make_inputs(NETWORK, config, 1))


@pytest.mark.parametrize("kw", [dict(mu=1.0), dict(), dict(nu=2.0)])
def test_monlipnet_needs_two_bounds(torch_backend, kw):
    # JAX raises when all of mu/nu/tau are fixed (above); PyTorch instead
    # requires two of them to be specified at construction.
    config = {"input_size": 2, "units": [2], **kw}
    with pytest.raises(ValueError):
        torch_backend.build(NETWORK, config, make_inputs(NETWORK, config, 1))


@pytest.mark.parametrize("case", golden.cases(NETWORK), ids=golden.case_id)
@pytest.mark.parametrize("explicit", [False, True], ids=["forward", "explicit"])
def test_monlipnet_matches_golden(backend, case, explicit):
    check_golden(backend, NETWORK, case, explicit)
