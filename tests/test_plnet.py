# This file is a part of the RobustNeuralNetworks package. License is MIT: https://github.com/acfr/RobustNeuralNetworks/blob/main/LICENSE

"""Tests for `PLNet` (JAX and PyTorch).

A PLNet is the quadratic potential of a bi-Lipschitz network `g` (bounds `mu`,
`nu`) on `n` features:

    f(x) = 0.5 * mean((g(x) - g(x*))**2) + c,

with `g(x*)` dropped when no optimal point `x*` is given (the minimiser is then
`g^-1(0)`). Writing `d = |x - x*|`, it satisfies quadratic growth and the
Polyak-Lojasiewicz (PL) inequality:

    mu^2 d^2 / (2n) <= f(x) - c <= nu^2 d^2 / (2n),
    (2 mu^2 / n) (f(x) - c) <= |grad f(x)|^2 <= (2 nu^2 / n) (f(x) - c).
"""

import numpy as np
import pytest

import golden
from backends import check_contract, check_golden, make_inputs

NETWORK = "plnet"

MU, NU = 0.5, 4.0
BILIP = {"input_size": 3, "units": [4], "mu": MU, "nu": NU, "tau": NU / MU,
         "is_mu_fixed": True, "is_nu_fixed": True, "depth": 2}
N = BILIP["input_size"]
X_OPT = [[1.0, -0.5, 0.3]]


def _golden_case(name):
    return next(c for c in golden.cases(NETWORK) if c["name"] == name)


def _assert_quadratic_growth(y, x, x_opt, c=0.0, rtol=1e-3):
    d2 = np.sum((x - np.asarray(x_opt)) ** 2, axis=1)
    assert np.all(y - c >= MU ** 2 * d2 / (2 * N) * (1 - rtol) - 1e-6)
    assert np.all(y - c <= NU ** 2 * d2 / (2 * N) * (1 + rtol) + 1e-6)


@pytest.mark.parametrize("batches", [1, 6])
def test_plnet_contract_and_nonnegative(backend, batches):
    config = {"BiLipBlock": BILIP}
    inputs = make_inputs(NETWORK, config, batches)
    net = backend.build(NETWORK, config, inputs)
    out = check_contract(net, inputs, {"y": (batches,)})
    assert (out["y"] >= 0).all()


@pytest.mark.parametrize("bilip", [
    {"depth": 1, "units": [4]},
    {"depth": 3, "units": [2, 3]},
    {"act_fn": "tanh"},
    {"is_nu_fixed": False, "is_tau_fixed": True},
], ids=["depth1", "depth3", "tanh", "learnable_nu"])
def test_plnet_bilipnet_options(backend, bilip):
    config = {"BiLipBlock": BILIP | bilip, "optimal_point": X_OPT}
    inputs = make_inputs(NETWORK, config, 6)
    net = backend.build(NETWORK, config, inputs)
    out = check_contract(net, inputs, {"y": (6,)})
    assert (out["y"] >= 0).all()
    np.testing.assert_allclose(net.forward({"x": np.float32(X_OPT)})["y"], 0.0, atol=1e-6)


def test_plnet_zero_at_optimal_point(backend):
    x = make_inputs(NETWORK, {"BiLipBlock": BILIP}, 4)["x"]
    config = {"BiLipBlock": BILIP, "optimal_point": x[:1].tolist()}
    net = backend.build(NETWORK, config, {"x": x})
    for path in (net.forward, net.explicit):
        np.testing.assert_allclose(path({"x": x[:1]})["y"], 0.0, atol=1e-6)
        assert (path({"x": x[1:]})["y"] > 0).all()


@pytest.mark.parametrize("shape", [(1, N), (N,)], ids=["row", "flat"])
def test_plnet_optimal_point_shapes(backend, shape):
    x_opt = np.reshape(np.float32(X_OPT), shape)
    config = {"BiLipBlock": BILIP, "optimal_point": x_opt.tolist()}
    inputs = make_inputs(NETWORK, config, 5)
    net = backend.build(NETWORK, config, inputs)
    out = check_contract(net, inputs, {"y": (5,)})
    _assert_quadratic_growth(out["y"], inputs["x"], X_OPT)


@pytest.mark.parametrize("explicit", [False, True], ids=["forward", "explicit"])
def test_plnet_quadratic_growth(backend, explicit):
    config = {"BiLipBlock": BILIP, "optimal_point": X_OPT}
    inputs = make_inputs(NETWORK, config, 200)
    net = backend.build(NETWORK, config, inputs)
    y = (net.explicit if explicit else net.forward)(inputs)["y"]
    _assert_quadratic_growth(y, inputs["x"], X_OPT)


@pytest.mark.parametrize("optimal_point", [None, X_OPT], ids=["no_optimum", "optimum"])
def test_plnet_pl_inequality(backend, optimal_point):
    config = {"BiLipBlock": BILIP, "optimal_point": optimal_point}
    inputs = make_inputs(NETWORK, config, 200)
    net = backend.build(NETWORK, config, inputs)
    y = net.forward(inputs)["y"]
    grad_sq = np.sum(net.input_grad(inputs) ** 2, axis=1)
    assert np.all(grad_sq >= 2 * MU ** 2 / N * y * (1 - 1e-3))
    assert np.all(grad_sq <= 2 * NU ** 2 / N * y * (1 + 1e-3))


def test_plnet_minimiser_without_optimal_point(backend):
    # Without an optimal point, f(x) = 0.5 * mean(g(x)^2) is minimised (f = 0) at g^-1(0).
    case = _golden_case("default")
    net = backend.build(NETWORK, case["config"], case["inputs"], case["params"])
    bilip_config = case["config"]["BiLipBlock"]
    zeros = np.zeros((1, N), np.float32)
    bilip = backend.build("bilipnet", bilip_config, {"x": zeros},
                          case["params"]["BiLipBlock"])
    x_min = bilip.invert({"x": zeros}, {"y": zeros})["x"]

    np.testing.assert_allclose(net.forward({"x": x_min})["y"], 0.0, atol=1e-6)
    assert (net.forward(case["inputs"])["y"] > net.forward({"x": x_min})["y"]).all()


def test_plnet_optimal_point_at_runtime(backend):
    # `direct_to_explicit(x_optimal=...)` moves the minimiser without retraining
    # and overrides the configured optimal point.
    config = {"BiLipBlock": BILIP, "optimal_point": X_OPT}
    inputs = make_inputs(NETWORK, config, 50)
    net = backend.build(NETWORK, config, inputs)
    x_new = np.float32([[-0.2, 0.7, 1.1]])
    np.testing.assert_allclose(net.explicit({"x": x_new}, x_optimal=x_new)["y"], 0.0,
                               atol=1e-6)
    y = net.explicit(inputs, x_optimal=x_new)["y"]
    _assert_quadratic_growth(y, inputs["x"], x_new)


def test_plnet_call_with_x_optimal(jax_backend):
    # TODO(torch): `PLNet.forward` has no `x_optimal` argument in PyTorch (only
    # `direct_to_explicit` does).
    import jax.numpy as jnp

    config = {"BiLipBlock": BILIP}
    inputs = make_inputs(NETWORK, config, 50)
    net = jax_backend.build(NETWORK, config, inputs)
    x_new = jnp.float32([[-0.2, 0.7, 1.1]])
    np.testing.assert_allclose(net.model.apply(net.params, x_new, x_new), 0.0, atol=1e-6)
    y = np.asarray(net.model.apply(net.params, jnp.asarray(inputs["x"]), x_new))
    _assert_quadratic_growth(y, inputs["x"], x_new)


def test_plnet_add_constant_offset(backend):
    # With `add_constant=True` the potential is shifted by the learnable constant `c`.
    case = _golden_case("add_constant")
    net = backend.build(NETWORK, case["config"], case["inputs"], case["params"])
    plain = backend.build(NETWORK, {"BiLipBlock": case["config"]["BiLipBlock"]},
                          case["inputs"], {"BiLipBlock": case["params"]["BiLipBlock"]})
    offset = net.forward(case["inputs"])["y"] - plain.forward(case["inputs"])["y"]
    np.testing.assert_allclose(offset, case["params"]["c"][0], atol=1e-5)


def test_plnet_add_constant(backend):
    config = {"BiLipBlock": BILIP, "add_constant": True}
    inputs = make_inputs(NETWORK, config, 4)
    net = backend.build(NETWORK, config, inputs)
    check_contract(net, inputs, {"y": (4,)})


def test_plnet_constant_c(jax_backend):
    # TODO(torch): PyTorch `PLNet` accepts `c` but ignores it.
    config = {"BiLipBlock": BILIP, "c": 1.5}
    inputs = make_inputs(NETWORK, config, 5)
    net = jax_backend.build(NETWORK, config, inputs)
    plain = jax_backend.build(NETWORK, {"BiLipBlock": BILIP}, inputs)
    for path in ("forward", "explicit"):
        y = getattr(net, path)(inputs)["y"]
        np.testing.assert_allclose(y - getattr(plain, path)(inputs)["y"], 1.5, atol=1e-5)


def test_plnet_bounds(jax_backend):
    # TODO(torch): PyTorch `PLNet` has no public `get_bounds` (only `_get_bounds`).
    config = {"BiLipBlock": BILIP}
    net = jax_backend.build(NETWORK, config, make_inputs(NETWORK, config, 2))
    np.testing.assert_allclose(net.bounds(), [MU, NU], rtol=1e-5)
    np.testing.assert_allclose(net.distortion(), NU / MU, rtol=1e-5)


def test_plnet_guarantees_hold_after_training(backend):
    # After training, x* is still the minimiser, the minimum value is the learned
    # constant c, and quadratic growth around x* still holds.
    config = {"BiLipBlock": BILIP, "optimal_point": X_OPT, "add_constant": True}
    inputs = make_inputs(NETWORK, config, 16)
    net = backend.build(NETWORK, config, inputs)
    net.train(inputs, steps=5, lr=0.1)

    c = net.forward({"x": np.float32(X_OPT)})["y"][0]
    assert abs(c) > 1e-6     # the constant was trained
    test_inputs = make_inputs(NETWORK, config, 200, seed=3)
    _assert_quadratic_growth(net.forward(test_inputs)["y"], test_inputs["x"], X_OPT, c)


@pytest.mark.parametrize("case", golden.cases(NETWORK), ids=golden.case_id)
@pytest.mark.parametrize("explicit", [False, True], ids=["forward", "explicit"])
def test_plnet_matches_golden(backend, case, explicit):
    check_golden(backend, NETWORK, case, explicit)
