# This file is a part of the RobustNeuralNetworks package. License is MIT: https://github.com/acfr/RobustNeuralNetworks/blob/main/LICENSE

"""Tests for `LBDN`.

TODO(torch): LBDN is not yet implemented in PyTorch, so every test here is
skipped for the torch backend. They will run for it once `backends.py` lists
`lbdn` as supported.
"""

import numpy as np
import pytest

import golden
from backends import assert_close, check_contract, check_golden, make_inputs

NETWORK = "lbdn"


@pytest.mark.parametrize("activation", ["relu", "tanh", "sigmoid", "identity"])
@pytest.mark.parametrize("hidden", [[4], [8, 16]])
@pytest.mark.parametrize("batches", [1, 5])
def test_lbdn_contract_and_lipschitz(backend, activation, hidden, batches):
    nin, nout, gamma = 5, 2, 3.0
    config = {"input_size": nin, "hidden_sizes": hidden, "output_size": nout,
              "gamma": gamma, "activation": activation}
    inputs = make_inputs(NETWORK, config, batches)
    net = backend.build(NETWORK, config, inputs)
    check_contract(net, inputs, {"y": (batches, nout)})
    assert net.gains(200).max() <= gamma + 1e-3


@pytest.mark.parametrize("use_bias", [True, False])
@pytest.mark.parametrize("trainable_lipschitz", [True, False])
def test_lbdn_options(backend, use_bias, trainable_lipschitz):
    config = {"input_size": 3, "hidden_sizes": [6], "output_size": 2, "gamma": 2.0,
              "use_bias": use_bias, "trainable_lipschitz": trainable_lipschitz}
    inputs = make_inputs(NETWORK, config, 4)
    net = backend.build(NETWORK, config, inputs)
    check_contract(net, inputs, {"y": (4, 2)})


def test_lbdn_init_output_zero(backend):
    config = {"input_size": 3, "hidden_sizes": [6], "output_size": 2,
              "init_output_zero": True}
    inputs = make_inputs(NETWORK, config, 4)
    net = backend.build(NETWORK, config, inputs)
    np.testing.assert_allclose(net.forward(inputs)["y"], 0.0, atol=1e-6)


@pytest.mark.parametrize("gamma", [0.5, 1.0, 10.0, 1000.0])
@pytest.mark.parametrize("hidden", [[], [5], [8, 16]])
@pytest.mark.parametrize("nout", [2, 5])
def test_lbdn_init_identity(backend, gamma, hidden, nout):
    # Without noise the linear part is exactly the identity (truncated to `nout`
    # outputs) for `gamma >= 1`. 1-Lipschitz layers cannot cancel `gamma < 1`, so
    # below that it is `gamma` times the identity.
    config = {"input_size": 5, "hidden_sizes": hidden, "output_size": nout, "gamma": gamma,
              "activation": "identity", "init_identity": True, "identity_std": 0.0}
    inputs = make_inputs(NETWORK, config, 4)
    net = backend.build(NETWORK, config, inputs)
    assert_close(net.forward(inputs)["y"], min(gamma, 1.0) * inputs["x"][:, :nout])
    assert net.gains(200).max() <= gamma + 1e-3


@pytest.mark.parametrize("activation", ["relu", "tanh"])
def test_lbdn_init_identity_activation(backend, activation):
    # Every layer starts as `sigma(E^T u)`, so two hidden layers give `sigma(sigma(x))`.
    sigma = {"relu": lambda v: np.maximum(v, 0.0), "tanh": np.tanh}[activation]
    nin, gamma = 5, 10.0
    config = {"input_size": nin, "hidden_sizes": [8, 16], "output_size": nin, "gamma": gamma,
              "activation": activation, "init_identity": True, "identity_std": 0.0}
    inputs = make_inputs(NETWORK, config, 4)
    net = backend.build(NETWORK, config, inputs)
    out = check_contract(net, inputs, {"y": (4, nin)})
    assert_close(out["y"], sigma(sigma(inputs["x"])))
    assert net.gains(200).max() <= gamma + 1e-3


def test_lbdn_init_identity_noise(backend):
    # The default `identity_std` adds a little noise: close to the identity, not exact.
    config = {"input_size": 5, "hidden_sizes": [8, 16], "output_size": 5, "gamma": 10.0,
              "activation": "identity", "init_identity": True}
    inputs = make_inputs(NETWORK, config, 4)
    net = backend.build(NETWORK, config, inputs)
    y, x = net.forward(inputs)["y"], inputs["x"]
    assert 0 < np.linalg.norm(y - x) / np.linalg.norm(x) < 0.1


@pytest.mark.parametrize("case", golden.cases(NETWORK), ids=golden.case_id)
@pytest.mark.parametrize("explicit", [False, True], ids=["forward", "explicit"])
def test_lbdn_matches_golden(backend, case, explicit):
    check_golden(backend, NETWORK, case, explicit)
