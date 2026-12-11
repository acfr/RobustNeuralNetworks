# This file is a part of the RobustNeuralNetworks package. License is MIT: https://github.com/acfr/RobustNeuralNetworks/blob/main/LICENSE

"""Tests for `Unitary` (JAX and PyTorch) and the Cayley transform behind it.

A `Unitary` layer is the affine map `y = x @ R.T + b` with `R` orthogonal
(`R @ R.T = I`), obtained from a free matrix by the Cayley transform, so it is
an isometry: `|f(a) - f(b)| = |a - b|`.
"""

import numpy as np
import pytest

import golden
from backends import ATOL, assert_close, check_contract, check_golden, make_inputs

NETWORK = "unitary"


def _assert_orthogonal(net, size):
    R = net.orthogonal_matrix()
    np.testing.assert_allclose(R @ R.T, np.eye(size), atol=ATOL)
    np.testing.assert_allclose(net.gains(200), 1.0, atol=1e-5)


@pytest.mark.parametrize("batches", [1, 7])
@pytest.mark.parametrize("size", [1, 2, 5])
def test_unitary_contract_and_orthogonal(backend, batches, size):
    config = {"input_size": size, "use_bias": True}
    inputs = make_inputs(NETWORK, config, batches)
    net = backend.build(NETWORK, config, inputs)
    check_contract(net, inputs, {"y": (batches, size)})
    _assert_orthogonal(net, size)


@pytest.mark.parametrize("size", [2, 5])
def test_unitary_no_bias_preserves_norm(backend, size):
    config = {"input_size": size, "use_bias": False}
    inputs = make_inputs(NETWORK, config, 8)
    net = backend.build(NETWORK, config, inputs)
    y = net.forward(inputs)["y"]
    assert_close(np.linalg.norm(y, axis=1), np.linalg.norm(inputs["x"], axis=1))
    np.testing.assert_allclose(net.forward({"x": np.zeros((1, size), np.float32)})["y"], 0.0)


def test_unitary_no_bias_explicit(backend):
    config = {"input_size": 3, "use_bias": False}
    inputs = make_inputs(NETWORK, config, 4)
    net = backend.build(NETWORK, config, inputs)
    check_contract(net, inputs, {"y": (4, 3)})


@pytest.mark.parametrize("case", golden.cases(NETWORK), ids=golden.case_id)
def test_unitary_bias_is_output_at_zero(backend, case):
    net = backend.build(NETWORK, case["config"], case["inputs"], case["params"])
    size = case["config"]["input_size"]
    zero = {"x": np.zeros((1, size), np.float32)}
    for path in (net.forward, net.explicit):
        np.testing.assert_allclose(path(zero)["y"][0], case["params"]["b"], atol=ATOL)


@pytest.mark.parametrize("case", golden.cases(NETWORK), ids=golden.case_id)
def test_unitary_orthogonal_for_arbitrary_params(backend, case):
    # The golden parameters are randomly perturbed, i.e. arbitrary direct params.
    net = backend.build(NETWORK, case["config"], case["inputs"], case["params"])
    _assert_orthogonal(net, case["config"]["input_size"])


@pytest.mark.parametrize("use_bias", [True, False])
def test_unitary_guarantees_hold_after_training(backend, use_bias):
    config = {"input_size": 4, "use_bias": use_bias}
    inputs = make_inputs(NETWORK, config, 16)
    net = backend.build(NETWORK, config, inputs)
    y_before = net.forward(inputs)["y"]
    net.train(inputs, steps=5, lr=0.1)
    assert not np.allclose(net.forward(inputs)["y"], y_before)    # it was trained
    _assert_orthogonal(net, 4)
    rec = net.invert(inputs, net.forward(inputs))
    np.testing.assert_allclose(rec["x"], inputs["x"], atol=1e-4)


@pytest.mark.parametrize("use_bias", [True, False])
@pytest.mark.parametrize("size", [1, 3, 6])
def test_unitary_inverse_round_trip_random_init(backend, size, use_bias):
    config = {"input_size": size, "use_bias": use_bias}
    inputs = make_inputs(NETWORK, config, 5)
    net = backend.build(NETWORK, config, inputs)
    rec = net.invert(inputs, net.forward(inputs))
    np.testing.assert_allclose(rec["x"], inputs["x"], atol=1e-4)


@pytest.mark.parametrize("case", golden.cases(NETWORK), ids=golden.case_id)
def test_unitary_inverse_round_trip(backend, case):
    # The golden parameters have a non-zero bias, which the inverse has to undo.
    inputs = case["inputs"]
    net = backend.build(NETWORK, case["config"], inputs, case["params"])
    rec = net.invert(inputs, net.forward(inputs))
    np.testing.assert_allclose(rec["x"], inputs["x"], atol=1e-4)


def test_unitary_eval_mode_caches_weights(torch_backend):
    # PyTorch caches the Cayley weights in eval mode; the cache must match the
    # training-mode weights and be refreshed after the parameters change.
    config = {"input_size": 4, "use_bias": True}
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


@pytest.mark.parametrize("n_in,n_out", [(3, 5), (5, 3)])
@pytest.mark.parametrize("bias", [True, False])
def test_unitary_rectangular(torch_backend, n_in, n_out, bias):
    # PyTorch `Unitary` also supports n_in != n_out (JAX `Unitary` is square only):
    # a tall map is an isometric embedding, a wide one has orthonormal rows.
    import torch
    from robustnn.orthogonal_torch import Unitary

    layer = Unitary(n_in, n_out, bias=bias)
    x = make_inputs(NETWORK, {"input_size": n_in}, 6)["x"]
    with torch.no_grad():
        y = layer(torch.tensor(x)).numpy()
    e = layer.direct_to_explicit()
    np.testing.assert_allclose(layer.explicit_call(x, e), y, atol=ATOL)
    if n_out >= n_in:
        np.testing.assert_allclose(e.Q.T @ e.Q, np.eye(n_in), atol=ATOL)
        np.testing.assert_allclose(np.linalg.norm(y - e.b, axis=1),
                                   np.linalg.norm(x, axis=1), rtol=1e-5)
        with torch.no_grad():
            rec = layer.inverse(torch.tensor(y)).numpy()
        np.testing.assert_allclose(rec, x, atol=1e-4)
    else:
        np.testing.assert_allclose(e.Q @ e.Q.T, np.eye(n_out), atol=ATOL)


# ---------------------------------------------------------------------------
# The Cayley transform
# ---------------------------------------------------------------------------
SHAPES = [(4, 4), (6, 3), (3, 6)]


def _random_matrix(shape, seed=0):
    return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)


@pytest.mark.parametrize("shape", SHAPES, ids=["square", "tall", "wide"])
def test_cayley_is_orthogonal(jax_backend, shape):
    from robustnn.utils import cayley

    R = np.asarray(cayley(_random_matrix(shape)))
    assert R.shape == shape
    m, n = shape
    if m >= n:      # orthonormal columns
        np.testing.assert_allclose(R.T @ R, np.eye(n), atol=ATOL)
    else:           # orthonormal rows
        np.testing.assert_allclose(R @ R.T, np.eye(m), atol=ATOL)


def test_cayley_split(jax_backend):
    from robustnn.utils import cayley

    W = _random_matrix((7, 3))
    A_T, B_T = cayley(W, return_split=True)
    assert A_T.shape == (3, 3) and B_T.shape == (4, 3)
    np.testing.assert_allclose(np.concatenate([A_T, B_T]), cayley(W), atol=1e-6)


@pytest.mark.parametrize("shape", SHAPES, ids=["square", "tall", "wide"])
def test_cayley_torch_matches_jax(jax_backend, torch_backend, shape):
    import torch
    from robustnn.orthogonal_torch import cayley as cayley_torch
    from robustnn.utils import cayley

    W = _random_matrix(shape)
    np.testing.assert_allclose(cayley_torch(torch.tensor(W)).numpy(), cayley(W), atol=1e-5)


@pytest.mark.parametrize("case", golden.cases(NETWORK), ids=golden.case_id)
@pytest.mark.parametrize("explicit", [False, True], ids=["forward", "explicit"])
def test_unitary_matches_golden(backend, case, explicit):
    check_golden(backend, NETWORK, case, explicit)
