# This file is a part of the RobustNeuralNetworks package. License is MIT: https://github.com/acfr/RobustNeuralNetworks/blob/main/LICENSE 

'''
Recurrent Equilibrium Networks (RENs).
RENs are recurrent neural networks which are internally stable (contracting) and
satisfy user-defined bounds on their input-output behaviour (characterised by
incremental integral quadratic constraints).

All of the RENs in this file inherit from the `RENBase` class.

RENs originally introduced in: [Recurrent Equilibrium Networks: Flexible Dynamic Models With Guaranteed Stability and Robustness](https://ieeexplore.ieee.org/document/10179161).

Adapted from Julia implentation: https://github.com/acfr/RobustNeuralNetworks.jl

Author: Nic Barbara.
'''


import jax.numpy as jnp
from flax.typing import Array
from robustnn import ren_base_jax as ren

class ContractingREN(ren.RENBase):
    """Construct a Contracting REN.

    Example usage:

        >>> import jax, jax.numpy as jnp
        >>> from robustnn import ren_jax as ren
        
        >>> rng = jax.random.key(0)
        >>> key1, key2 = jax.random.split(rng)

        >>> nu, nx, nv, ny = 1, 2, 4, 1
        >>> model = ren.ContractingREN(nu, nx, nv, ny)
        
        >>> batches = 5
        >>> states = model.initialize_carry(key1, (batches, nu))
        >>> inputs = jnp.ones((batches, nu))
        
        >>> params = model.init(key2, states, inputs)
        >>> jax.tree_util.tree_map(jnp.shape, params)
        {'params': {'B2': (2, 1), 'C2': (1, 2), 'D12': (4, 1), 'D21': (1, 4),
        'D22': (1, 1), 'X': (8, 8), 'X3': (1, 1), 'Y1': (2, 2), 'Y3': (1, 1),
        'Z3': (0, 1), 'bv': (4,), 'bx': (2,), 'by': (1,), 'p': (1,)}}
    
    See docs for `RENBase` for full list of arguments.
    """
    
    def _direct_to_explicit(self) -> ren.ExplicitRENParams:
        ps = self.direct
        H = self._x_to_h_contracting(ps.X, ps.p)
        explicit = self._hmatrix_to_explicit(ps, H, ps.D22)
        return explicit
        
    
class LipschitzREN(ren.RENBase):
    """Construct a Lipschitz-bounded REN.
    
    Attributes:
        gamma: upper bound on the Lipschitz constant (default 1.0).
    
    Example usage:

        >>> import jax, jax.numpy as jnp
        >>> from robustnn import ren_jax as ren
        
        >>> rng = jax.random.key(0)
        >>> key1, key2 = jax.random.split(rng)

        >>> nu, nx, nv, ny = 1, 2, 4, 1
        >>> model = ren.LipschitzREN(nu, nx, nv, ny, gamma=10.0)
        
        >>> batches = 5
        >>> states = model.initialize_carry(key1, (batches, nu))
        >>> inputs = jnp.ones((batches, nu))
        
        >>> params = model.init(key2, states, inputs)
        >>> jax.tree_util.tree_map(jnp.shape, params)
        {'params': {'B2': (2, 1), 'C2': (1, 2), 'D12': (4, 1), 'D21': (1, 4),
        'D22': (1, 1), 'X': (8, 8), 'X3': (1, 1), 'Y1': (2, 2), 'Y3': (1, 1),
        'Z3': (0, 1), 'bv': (4,), 'bx': (2,), 'by': (1,), 'p': (1,)}}
    
    See docs for `RENBase` for full list of arguments.
    """
    gamma: jnp.float32 = 1.0 # type: ignore
    
    def _error_checking(self):
        if self.identity_output:
            raise NotImplementedError(
                "Currently no support for identitiy output with " +
                "Lipschitz-bounded RENs. TODO."
            )
    
    def _direct_to_explicit(self) -> ren.ExplicitRENParams:
        ps = self.direct
        nu = self.input_size
        nx = self.state_size
        ny = self.output_size
        Iu = jnp.identity(nu, self.param_dtype)
        Iy = jnp.identity(ny, self.param_dtype)
        
        # Implicit params
        B2_imp = ps.B2
        D12_imp = ps.D12
        
        # Construct D22 (Eqns 31-33 of Revay et al. (2023))
        if self.d22_zero:
            D22 = ps.D22
        else:
            M = ps.X3.T @ ps.X3 + ps.Y3 - ps.Y3.T + ps.Z3.T @ ps.Z3 + self.eps*Iy
            if ny >= nu:
                N = jnp.vstack((jnp.linalg.solve((Iy + M).T, (Iy - M).T).T,
                                jnp.linalg.solve((Iy + M).T, -2*ps.Z3.T).T))
            else:
                N = jnp.hstack((jnp.linalg.solve((Iy + M), (Iy - M)),
                                jnp.linalg.solve((Iy + M), -2*ps.Z3.T)))
            D22 = self.gamma * N
        
        # Construct H (Eqn. 28 of Revay et al. (2023))
        C2_imp = -D22.T @ ps.C2 / self.gamma
        D21_imp = -(D22.T @ ps.D21) / self.gamma - D12_imp.T
        
        R = self.gamma * (-D22.T @ D22 / (self.gamma**2) + Iu)
        mul_Q = jnp.hstack((ps.C2, ps.D21, jnp.zeros((ny, nx), self.param_dtype)))
        mul_R = jnp.hstack((C2_imp, D21_imp, B2_imp.T))
        Gamma_Q = mul_Q.T @ mul_Q / (-self.gamma)
        Gamma_R = mul_R.T @ jnp.linalg.solve(R, mul_R)
        
        H = self._x_to_h_contracting(ps.X, ps.p) + Gamma_R - Gamma_Q
        explicit = self._hmatrix_to_explicit(ps, H, D22)
        return explicit


class GeneralREN(ren.RENBase):
    """Construct a REN satisfying an incremental IQC defined by Q, S, R.
    
    Example usage:

        >>> import jax, jax.numpy as jnp
        >>> from robustnn import ren_jax as ren
        
        >>> rng = jax.random.key(0)
        >>> rng, keyX, keyY, keyS, key1, key2 = jax.random.split(rng, 6)

        >>> # Set up some IQC paramters for testing
        >>> nu, nx, nv, ny = 1, 2, 4, 1
        >>> X = jax.random.normal(keyX, (ny, ny))
        >>> Y = jax.random.normal(keyY, (nu, nu))
        >>> S = jax.random.normal(keyS, (nu, ny))
        >>> Q = -X.T @ X
        >>> R = S @ jnp.linalg.solve(Q, S.T) + Y.T @ Y
        
        >>> # Construct REN and check for valid IQC params
        >>> model = ren.GeneralREN(nu, nx, nv, ny, Q=Q, S=S, R=R)
        >>> model.check_valid_qsr()
        
        >>> batches = 5
        >>> states = model.initialize_carry(key1, (batches, nu))
        >>> inputs = jnp.ones((batches, nu))
        
        >>> params = model.init(key2, states, inputs)
        >>> jax.tree_util.tree_map(jnp.shape, params)
        {'params': {'B2': (2, 1), 'C2': (1, 2), 'D12': (4, 1), 'D21': (1, 4),
        'D22': (1, 1), 'X': (8, 8), 'X3': (1, 1), 'Y1': (2, 2), 'Y3': (1, 1),
        'Z3': (0, 1), 'bv': (4,), 'bx': (2,), 'by': (1,), 'p': (1,)}}
        
    Attributes:
        Q: IQC output weight.
        S: IQC cross input/output weight.
        R: IQC input weight.
    
    The IQC matrices have the following conditions for a REN with input
    size `nu` and output size `ny`:
    
    - `Q.shape` must be `(ny, ny)`.
    - `S.shape` must be `(nu, ny)`.
    - `R.shape` must be `(nu, nu)`.
    - `Q` must be negative definite.
    - `R - S @ (inv(Q) @ S.T)` must be positive definite.
    
    We expect users to JIT calls to the `.init()` and `.apply()` methods for a
    REN, so we leave error checking as a separate API call. Use 
    `model.check_valid_qsr()` to check for appropriate (Q, S, R) matrices.
    """
    Q: Array = None
    S: Array = None
    R: Array = None
    
    def _error_checking(self):
        if (not self.d22_zero) and self.init_output_zero:
            raise ValueError(
                "Cannot have zero output on init without setting `d22_zero=True`."
            )
        if self.identity_output:
            raise NotImplementedError(
                "Identity output currently not supported for QSR RENs. TODO."
            )
    
    def _get_qsr(self):
        """Return the (Q, S, R) IQC matrices for this REN.
        
        Subclasses may override this to construct (Q, S, R) from other
        parameters (eg: Lipschitz bounds) instead of taking them directly.
        """
        return self.Q, self.S, self.R
        
    def _direct_to_explicit(self) -> ren.ExplicitRENParams:
        ps = self.direct
        Q, S, R = self._get_qsr()
        return self._qsr_to_explicit(ps, Q, S, R)
    
    def _qsr_to_explicit(self, ps, Q, S, R) -> ren.ExplicitRENParams:
        """Convert direct params to explicit form given the (Q, S, R) matrices."""
        nu = self.input_size
        nx = self.state_size
        ny = self.output_size
        Q, S, R = _adjust_iqc_params(Q, S, R, self.eps, self.param_dtype)
        
        # Compute useful decompositions
        R_temp = R - S @ jnp.linalg.solve(Q, S.T)
        LQ = jnp.linalg.cholesky(-Q, upper=True)
        LR = jnp.linalg.cholesky(R_temp, upper=True)
        
        # Implicit params
        B2_imp = ps.B2
        D12_imp = ps.D12
        
        # Construct D22 (Eqns 31-33 of Revay et al. (2023))
        if self.d22_zero:
            D22 = ps.D22
        else:
            I = jnp.identity(ny, self.param_dtype)
            M = ps.X3.T @ ps.X3 + ps.Y3 - ps.Y3.T + ps.Z3.T @ ps.Z3 + self.eps*I
            if ny >= nu:
                N = jnp.vstack((jnp.linalg.solve((I + M).T, (I - M).T).T,
                                jnp.linalg.solve((I + M).T, -2*ps.Z3.T).T))
            else:
                N = jnp.hstack((jnp.linalg.solve((I + M), (I - M)),
                                jnp.linalg.solve((I + M), -2*ps.Z3.T)))
            
            D22 = jnp.linalg.solve(-Q, S.T) + jnp.linalg.solve(LQ, N) @ LR
        
        # Construct H (Eqn. 28 of Revay et al. (2023))
        C2_imp = (D22.T @ Q + S) @ ps.C2
        D21_imp = (D22.T @ Q + S) @ ps.D21 - D12_imp.T
        
        R1 = R + S @ D22 + D22.T @ S.T + D22.T @ Q @ D22
        mul_Q = jnp.hstack((ps.C2, ps.D21, jnp.zeros((ny, nx), self.param_dtype)))
        mul_R = jnp.hstack((C2_imp, D21_imp, B2_imp.T))
        Gamma_Q = mul_Q.T @ Q @ mul_Q
        Gamma_R = mul_R.T @ jnp.linalg.solve(R1, mul_R)
        
        H = self._x_to_h_contracting(ps.X, ps.p) + Gamma_R - Gamma_Q
        explicit = self._hmatrix_to_explicit(ps, H, D22)
        return explicit

    def check_valid_qsr(self):
        """Check that the (Q,S,R) matrices are valid.
        
        Example usage:
            >>> Q, S, R = ... # Define your matrices here.
            
            >>> nu, nx, nv, ny = 1, 3, 4, 2
            >>> ren = GeneralREN(nu, nx, nv, ny, Q=Q, S=S, R=R)
            >>> ren.check_valid_qsr()
            
        This function is NOT run automatically in the `setup()` routine
        to avoid issues with the JAX tracer.
        """
        nu = self.input_size
        ny = self.output_size
        Q, S, R = self._get_qsr()
        _check_valid_qsr(nu, ny, Q, S, R, self.eps, self.param_dtype)

 
class BiLipschitzREN(GeneralREN):
    """Construct a bi-Lipschitz REN.
    
    A bi-Lipschitz REN is a square (``input_size == output_size``) REN whose
    input-output map ``G`` satisfies, for all inputs ``u1, u2``,

        mu * ||u1 - u2|| <= ||G(u1) - G(u2)|| <= nu * ||u1 - u2||,

    where ``mu`` is the lower (inverse-Lipschitz) bound and ``nu`` is the upper
    (Lipschitz) bound. This is just a `GeneralREN` with the incremental IQC
    matrices derived from the bounds:

        Q = -alpha2 * I,   S = I,   R = -alpha1 * I,
        alpha1 = 2*mu*nu / (mu + nu),   alpha2 = 2 / (mu + nu).

    Example usage:

        >>> import jax, jax.numpy as jnp
        >>> from robustnn import ren_jax as ren
        
        >>> rng = jax.random.key(0)
        >>> key1, key2 = jax.random.split(rng)

        >>> nu_io, nx, nv = 2, 3, 4
        >>> model = ren.BiLipschitzREN(nu_io, nx, nv, nu_io, mu=0.5, nu=5.0)
        
        >>> batches = 5
        >>> states = model.initialize_carry(key1, (batches, nu_io))
        >>> inputs = jnp.ones((batches, nu_io))
        >>> params = model.init(key2, states, inputs)
    
    Attributes:
        mu: lower (inverse-Lipschitz) bound, ``0 < mu < nu`` (default 1.0).
        nu: upper (Lipschitz) bound (default 10.0).
    
    See docs for `RENBase` for the full list of arguments.
    """
    mu: jnp.float32 = 1.0   # type: ignore # lower (inverse-Lipschitz) bound
    nu: jnp.float32 = 10.0  # type: ignore # upper (Lipschitz) bound
    
    def _error_checking(self):
        if self.input_size != self.output_size:
            raise ValueError(
                "BiLipschitzREN requires `input_size == output_size`."
            )
        super()._error_checking()
    
    def _get_qsr(self):
        n = self.input_size
        I = jnp.identity(n, self.param_dtype)
        mu = jnp.float32(self.mu)
        nu = jnp.float32(self.nu)
        alpha1 = 2.0 * (mu * nu) / (mu + nu)
        alpha2 = 2.0 / (mu + nu)
        Q = -alpha2 * I
        S = I
        R = -alpha1 * I
        return Q, S, R


def _check_valid_qsr(nu, ny, Q, S, R, eps, dtype):
    Q, S, R = _adjust_iqc_params(Q, S, R, eps, dtype)
    
    if not Q.shape == (ny, ny):
        raise ValueError("`Q` should have size `(output_size, output_size)`.")
    
    if not S.shape == (nu, ny):
        raise ValueError("`S` should have size `(input_size, output_size)`.")
    
    if not R.shape == (nu, nu):
        raise ValueError("`R` should have size `(input_size, input_size)`.")
    
    if not _check_posdef(-Q):
        raise ValueError("`Q` must be negative definite.")
    
    R_temp = R - S @ jnp.linalg.solve(Q, S.T)
    if not _check_posdef(R_temp):
        raise ValueError("`R - S @ (inv(Q) @ S.T)` must be positive definite.")


def _adjust_iqc_params(Q, S, R, eps, dtype):
    """Small delta to help numerical conditioning with cholesky decomposition."""
    Q = Q - eps * jnp.identity(Q.shape[0], dtype)
    R = R + eps * jnp.identity(R.shape[0], dtype)
    return Q, S, R


def _check_posdef(A: Array, eps=jnp.finfo(jnp.float32).eps):
    if not (A.ndim == 2 and A.shape[0] == A.shape[1]):
        return False
    A = A + eps * jnp.identity(A.shape[0], A.dtype)
    if not jnp.allclose(A, A.T):
        return False
    if not jnp.all(jnp.linalg.eigh(A)[0] > 0.0):
        return False
    return True
