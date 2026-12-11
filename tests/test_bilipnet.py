# This file is a part of the RobustNeuralNetworks package. License is MIT: https://github.com/acfr/RobustNeuralNetworks/blob/main/LICENSE

"""Tests for `BiLipNet` (JAX and PyTorch).

A BiLipNet `g` alternates `depth + 1` orthogonal layers with `depth` MonLipNet
layers and is bi-Lipschitz:

    mu * |a - b| <= |g(a) - g(b)| <= nu * |a - b|,

with distortion `tau = nu / mu`. The bounds are split geometrically across the
monotone layers (`mu ** (1 / depth)` each).
"""

import numpy as np
import pytest

import golden
from backends import assert_close, check_contract, check_golden, make_inputs

NETWORK = "bilipnet"

MU, NU, TAU = 0.5, 4.0, 8.0     # consistent: TAU == NU / MU

FIXINGS = {
    "mu_nu": (True, True, False),
    "mu_tau": (True, False, True),
    "nu_tau": (False, True, True),
    "mu": (True, False, False),
    "nu": (False, True, False),
    "tau": (False, False, True),
    "none": (False, False, False),
}


def _config(depth=2, units=(4, 4), size=3, mu=MU, nu=NU, fixed="mu_nu", **kw):
    mu_fixed, nu_fixed, tau_fixed = FIXINGS[fixed]
    return {"input_size": size, "units": list(units), "mu": mu, "nu": nu,
            "tau": nu / mu, "is_mu_fixed": mu_fixed, "is_nu_fixed": nu_fixed,
            "is_tau_fixed": tau_fixed, "depth": depth, **kw}


def _assert_guarantees(net, rtol=1e-3):
    """Bi-Lipschitz bounds hold for the bounds the model reports."""
    lo, hi = net.bounds()
    assert 0 < lo < hi
    np.testing.assert_allclose(net.distortion(), hi / lo, rtol=1e-4)
    gains = net.gains(200)
    assert gains.min() >= lo * (1 - rtol)
    assert gains.max() <= hi * (1 + rtol)


@pytest.mark.parametrize("batches", [1, 5])
@pytest.mark.parametrize("depth", [1, 2, 3])
def test_bilipnet_contract_and_bounds(backend, batches, depth):
    size, mu, nu = 3, 0.5, 4.0
    config = _config(depth=depth, size=size, mu=mu, nu=nu)
    inputs = make_inputs(NETWORK, config, batches)
    net = backend.build(NETWORK, config, inputs)
    check_contract(net, inputs, {"y": (batches, size)})

    assert_close(net.bounds(), [mu, nu])
    gains = net.gains(200)
    assert gains.min() >= mu - 1e-3
    assert gains.max() <= nu + 1e-3


@pytest.mark.parametrize("fixed", FIXINGS)
@pytest.mark.parametrize("depth", [1, 3])
def test_bilipnet_fixing_modes(backend, fixed, depth):
    config = _config(depth=depth, fixed=fixed)
    inputs = make_inputs(NETWORK, config, 5)
    net = backend.build(NETWORK, config, inputs)
    check_contract(net, inputs, {"y": (5, 3)})

    # Learnable bounds are initialised so the whole network has the configured bounds.
    np.testing.assert_allclose(net.bounds(), [MU, NU], rtol=1e-5)
    _assert_guarantees(net)


@pytest.mark.parametrize("activation", ["relu", "tanh", "sigmoid", "identity"])
def test_bilipnet_activations(backend, activation):
    config = _config(act_fn=activation)
    inputs = make_inputs(NETWORK, config, 5)
    net = backend.build(NETWORK, config, inputs)
    check_contract(net, inputs, {"y": (5, 3)})
    _assert_guarantees(net)


@pytest.mark.parametrize("size,units", [(2, (6,)), (5, (2, 3))])
def test_bilipnet_feature_sizes(backend, size, units):
    config = _config(size=size, units=units)
    inputs = make_inputs(NETWORK, config, 4)
    net = backend.build(NETWORK, config, inputs)
    check_contract(net, inputs, {"y": (4, size)})
    _assert_guarantees(net)


@pytest.mark.parametrize("fixed", FIXINGS)
def test_bilipnet_guarantees_hold_after_training(backend, fixed):
    config = _config(fixed=fixed)
    inputs = make_inputs(NETWORK, config, 16)
    net = backend.build(NETWORK, config, inputs)
    net.train(inputs, steps=5, lr=0.1)

    lo, hi = net.bounds()
    mu_fixed, nu_fixed, tau_fixed = FIXINGS[fixed]
    if mu_fixed:
        np.testing.assert_allclose(lo, MU, rtol=1e-5)
    if nu_fixed:
        np.testing.assert_allclose(hi, NU, rtol=1e-5)
    if tau_fixed:
        np.testing.assert_allclose(net.distortion(), TAU, rtol=1e-5)
    _assert_guarantees(net)


@pytest.mark.parametrize("case", golden.cases(NETWORK), ids=golden.case_id)
def test_bilipnet_guarantees_hold_for_arbitrary_params(backend, case):
    # The golden parameters are randomly perturbed, i.e. arbitrary direct params.
    net = backend.build(NETWORK, case["config"], case["inputs"], case["params"])
    _assert_guarantees(net)


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize("units", [(4,), (4, 4)])
def test_bilipnet_inverse_round_trip(backend, depth, units):
    config = _config(depth=depth, units=units, act_fn="relu")
    inputs = make_inputs(NETWORK, config, 6)
    net = backend.build(NETWORK, config, inputs)
    rec = net.invert(inputs, net.forward(inputs))
    np.testing.assert_allclose(rec["x"], inputs["x"], atol=1e-3)


@pytest.mark.parametrize("case", golden.cases(NETWORK), ids=golden.case_id)
def test_bilipnet_inverse_round_trip_arbitrary_params(backend, case):
    net = backend.build(NETWORK, case["config"], case["inputs"], case["params"])
    rec = net.invert(case["inputs"], net.forward(case["inputs"]), iterations=1000)
    np.testing.assert_allclose(rec["x"], case["inputs"]["x"], atol=1e-3)


def test_bilipnet_no_bias(jax_backend):
    # TODO(torch): BiLipNet has no `use_bias` option in PyTorch.
    config = _config(use_bias=False)
    inputs = make_inputs(NETWORK, config, 5)
    net = jax_backend.build(NETWORK, config, inputs)
    check_contract(net, inputs, {"y": (5, 3)})
    _assert_guarantees(net)

    # None of the orthogonal layers has a bias.
    orth = {k: v for k, v in net.params["params"].items() if k.startswith("uni")}
    assert len(orth) == config["depth"] + 1
    assert all("b" not in p for p in orth.values())


def test_bilipnet_eval_mode_caches_weights(torch_backend):
    # PyTorch caches the Cayley weights in eval mode; the cache must match the
    # training-mode weights and be refreshed after the parameters change.
    config = _config()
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


def test_bilipnet_fixing_all_raises(jax_backend):
    config = {"input_size": 2, "units": [2], "is_mu_fixed": True,
              "is_nu_fixed": True, "is_tau_fixed": True}
    with pytest.raises(ValueError):
        jax_backend.build(NETWORK, config, make_inputs(NETWORK, config, 1))


def test_bilipnet_needs_two_bounds(torch_backend):
    # JAX raises when all of mu/nu/tau are fixed (above); PyTorch instead
    # requires two of them to be specified at construction.
    config = {"input_size": 2, "units": [2], "mu": 1.0}
    with pytest.raises(ValueError):
        torch_backend.build(NETWORK, config, make_inputs(NETWORK, config, 1))


@pytest.mark.parametrize("case", golden.cases(NETWORK), ids=golden.case_id)
@pytest.mark.parametrize("explicit", [False, True], ids=["forward", "explicit"])
def test_bilipnet_matches_golden(backend, case, explicit):
    check_golden(backend, NETWORK, case, explicit)
