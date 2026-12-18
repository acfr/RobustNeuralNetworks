# This file is a part of the RobustNeuralNetworks package. License is MIT: https://github.com/acfr/RobustNeuralNetworks/blob/main/LICENSE 

import jax, jax.numpy as jnp
import optax

from flax import linen as nn

from robustnn.utils import l2_norm
from robustnn import ren_base_jax as ren
from robustnn import r2dn_jax as r2dn


def estimate_lipschitz_lower(    
    policy,
    n_inputs,
    batches=128,
    max_iter=450,
    learning_rate=0.01,
    clip_at=0.01,
    init_var=0.001,
    verbose=True,
    seed=0
):
    """
    Estimate a lower-bound on the Lipschitz constant with gradient descent.
    
    Assumes "policy" is the model with syntax y = policy(u)
    """
    
    # Initialise model inputs
    key = jax.random.key(seed)
    key, rng1, rng2 = jax.random.split(key, 3)
    u1 = init_var * jax.random.normal(rng1, (batches, n_inputs))
    u2 = u1 + 1e-4 * jax.random.normal(rng2, (batches, n_inputs))

    # Set up optimization parameters
    params = (u1, u2)

    # Optimizer
    scheduler = optax.exponential_decay(
        init_value=learning_rate,
        transition_steps=150,
        decay_rate=0.1,
        end_value=0.001*learning_rate,
        staircase=True
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(clip_at),
        optax.inject_hyperparams(optax.adam)(learning_rate=scheduler),
        optax.scale(-1.0) # To maximise the Lipschitz bound
    )
    
    optimizer_state = optimizer.init(params)

    # Loss function
    def lip_loss(params, key):
        u1, u2 = params
        y1 = policy(u1)
        y2 = policy(u2)
        gamma = l2_norm(y2 - y1) / l2_norm(u1 - u2) # Can be numerical issues here!!
        return gamma

    # Gradient of the loss function
    grad_loss = jax.grad(lip_loss)
    jit_lip_loss = jax.jit(lip_loss)
    jit_grad_loss = jax.jit(grad_loss)

    # Use gradient descent to estimate the Lipschitz bound
    lips = []
    for iter in range(max_iter):
        
        key, rng1, rng2 = jax.random.split(key, 3)
        grad_value = jit_grad_loss(params, rng1)
        updates, optimizer_state = optimizer.update(grad_value, optimizer_state)
        params = optax.apply_updates(params, updates)
        
        lips.append(jit_lip_loss(params, rng2))
        if verbose and iter % 20 == 0:
            print("Iter: ", iter, "\t L: ", lips[-1], "\t lr: ", 
                  optimizer_state[1].hyperparams['learning_rate'])
    
    return max(lips)


def compute_p_contractingren(model: ren.RENBase, ps: dict):
    """Compute the P matrix for the Lyapunov function describing
    stability of a contracting REN.

    Args:
        model (ren.RENBase): a REN model.
        ps (dict): the usual flax parameter dictionary.

    Returns:
        P matrix.
    """
    
    p = ps["params"]["p"]
    X = ps["params"]["X"]
    Y1 = ps["params"]["Y1"]
    
    nx = model.state_size
    nv = model.features
    abar = model.abar
    
    H = model._x_to_h_contracting(X, p)
    H11 = H[:nx, :nx]
    H33 = H[(nv+nx):(2*nx+nv), (nv+nx):(2*nx+nv)]
    
    P_imp = H33
    E = (H11 + P_imp / abar**2 + Y1 - Y1.T)/2
    
    return E.T @ jnp.linalg.solve(P_imp, E)


def compute_p_contractingr2dn(model: r2dn.ContractingR2DN, ps: dict):
    """Compute the P matrix for the Lyapunov function describing
    stability of a contracting R2DN.

    Args:
        model (r2dn.ContractingR2DN): an R2DN model.
        ps (dict):the usual flax parameter dictionary.

    Returns:
        P matrix.
    """
    
    p = ps["params"]["p"]
    X = ps["params"]["X"]
    Y = ps["params"]["Y"]
    B1 = ps["params"]["B1"]
    C1 = ps["params"]["C1"]
    
    nx = model.state_size
    H = model._x_to_h_contracting(X, p, B1, C1)
    H11 = H[:nx, :nx]
    H22 = H[nx:, nx:]
    
    E = (H11 + H22 + Y - Y.T) / 2
    P_imp = H22
    
    return E.T @ jnp.linalg.solve(P_imp, E)


# ---------------------------------------------------------------------------
# Property checks ported from `rnn-sandbox` (JAX only).
# ---------------------------------------------------------------------------

# Observed float32 errors on these small tests are a few eps, so 100 eps leaves headroom
# for backend differences while still catching real errors (which are O(1)).
TOL = 100 * jnp.finfo(jnp.float32).eps


def allclose(a, b):
    """`jnp.allclose` with absolute tolerance `TOL` only."""
    return jnp.allclose(a, b, atol=TOL, rtol=0)


def max_jacobian_norm(f, nu, batches=64):
    """Largest spectral norm of the Jacobian of `f` over random inputs (a lower bound
    on its Lipschitz constant, which must not exceed the guaranteed bound)."""
    u = 3 * jax.random.normal(jax.random.key(1), (batches, nu))
    J = jax.vmap(jax.jacobian(f))(u)
    return jnp.max(jnp.linalg.svd(J, compute_uv=False)[:, 0])


def init_model(model, batches=5, horizon=6):
    """Random params, initial states, and input sequence for a recurrent model."""
    k1, k2, k3 = jax.random.split(jax.random.key(0), 3)
    x0 = jax.random.normal(k1, (batches, model.state_size))
    u = jax.random.normal(k2, (horizon, batches, model.input_size))
    params = model.init(k3, x0, u[0])
    return params, x0, u


def weighted_norm2(x, P):
    """`|x|_P^2` over the last axis of `x`."""
    return jnp.sum((x @ P) * x, axis=-1)


def random_qsr(nu, ny):
    """Random IQC matrices with `Q < 0` and `R - S Q^{-1} S^T > 0`. Unlike
    `backends.make_qsr`, the identities keep both well-conditioned, so float32
    rounding can't break the conditions."""
    kX, kY, kS = jax.random.split(jax.random.key(1), 3)
    X = jax.random.normal(kX, (ny, ny))
    Y = jax.random.normal(kY, (nu, nu))
    S = jax.random.normal(kS, (nu, ny))
    Q = -X.T @ X - jnp.identity(ny)
    R = S @ jnp.linalg.solve(Q, S.T) + Y.T @ Y + jnp.identity(nu)
    return Q, S, R


def sequence_jacobians(model, params, x0, u):
    """Jacobians of the map from the input sequence to the output sequence, with a
    fixed initial state, for each batch element. Shape `(batches, T * ny, T * nu)`."""
    def outputs(x0, u):
        _, y = model.simulate_sequence(params, x0, u)
        return y.reshape(-1)

    J = jax.vmap(jax.jacobian(outputs, argnums=1), in_axes=(0, 1))(x0, u)
    return J.reshape(J.shape[:2] + (-1,))


def supply_matrix(J, Q, S, R):
    """IQC supply `J^T Q J + S J + J^T S^T + R` for perturbations `dy = J du` of a
    sequence, with `Q, S, R` repeated over time."""
    I_T = jnp.identity(J.shape[-1] // R.shape[0])
    Q_T, S_T, R_T = jnp.kron(I_T, Q), jnp.kron(I_T, S), jnp.kron(I_T, R)
    SJ = S_T @ J
    return J.transpose(0, 2, 1) @ Q_T @ J + SJ + SJ.transpose(0, 2, 1) + R_T


def ren_h_matrix(model: ren.RENBase, params: dict):
    """The `H` matrix a REN builds in its direct-to-explicit map (including the IQC
    terms of the Lipschitz and (Q,S,R) RENs), captured from `_hmatrix_to_explicit`."""
    captured = {}

    def interceptor(f, args, kwargs, context):
        if context.method_name == "_hmatrix_to_explicit":
            captured["H"] = args[1]
        return f(*args, **kwargs)

    with nn.intercept_methods(interceptor):
        model.direct_to_explicit(params)
    return captured["H"]


def ren_contraction_metric(model: ren.RENBase, params: dict):
    """Contraction metric `E^T P^{-1} E` of any REN (Revay et al., 2023)."""
    nx, nv = model.state_size, model.features
    H = ren_h_matrix(model, params)
    Y1 = params["params"]["Y1"]
    H11 = H[:nx, :nx]
    P = H[(nx + nv):, (nx + nv):]
    E = (H11 + P / model.abar**2 + Y1 - Y1.T) / 2
    return E.T @ jnp.linalg.solve(P, E)
