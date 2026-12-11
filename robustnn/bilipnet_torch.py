# This file is a part of the RobustNeuralNetworks package. License is MIT: https://github.com/acfr/RobustNeuralNetworks/blob/main/LICENSE 

'''
BilipNet is a neural network architecture that combines Unitary and Monotone Lipschitz layers.
It is a subclass of the torch.nn Module and is designed to be used with PyTorch and numpy.
Adapted from code in 
    "Monotone, Bi-Lipschitz, and Polyak-Łojasiewicz Networks" [https://arxiv.org/html/2402.01344v2]
Author: Dechuan Liu (Aug 2024)
'''

import torch.nn as nn
from typing import Sequence
from robustnn.monlipnet_torch import MonLipNet
import numpy as np
from robustnn.orthogonal_torch import Params, Unitary

class BiLipNet(nn.Module):
    def __init__(self,
                 features: int, 
                 unit_features: Sequence[int],
                 mu: float = None,
                 nu: float = None,
                 tau: float = None,
                 is_mu_fixed: bool = False,
                 is_nu_fixed: bool = False,
                 is_tau_fixed: bool = False,
                 depth: int = 1,
                 act: nn.Module = nn.ReLU(),
                 use_bias: bool = True):
        """BiLipNet as described in the paper (same as the JAX version).

        Args:
            features (int): input and output feature size (the same).
            unit_features (Sequence[int]): hidden unit sizes for each monotone layer.
            mu (float): lower Lipschitz bound (default: None, computed from `nu` and
                `tau`).
            nu (float): upper Lipschitz bound (default: None, computed from `mu` and
                `tau`).
            tau (float): distortion `nu / mu` (default: None, computed from `mu` and
                `nu`). At least two of `mu`, `nu` and `tau` must be given.
            is_mu_fixed (bool): whether mu is fixed during training (default: False).
            is_nu_fixed (bool): whether nu is fixed during training (default: False).
            is_tau_fixed (bool): whether tau is fixed during training (default: False).
            depth (int): number of MonLip layers; there are `depth + 1` unitary layers
                (default: 1).
            act (nn.Module): activation function (default: nn.ReLU()).
            use_bias (bool): whether the unitary layers have a learnable bias
                (default: True).
        """
        super().__init__()
        self.depth = depth

        # set up mu, nu, and tau
        known = (mu is not None, nu is not None, tau is not None)
        if sum(known) < 2:
            raise ValueError("At least two of mu, nu, tau must be specified.")

        # Compute missing parameter using lookup table
        calc_map = {
            (False, True, True): lambda: (nu / tau, nu, tau),
            (True, False, True): lambda: (mu, mu * tau, tau),
            (True, True, False): lambda: (mu, nu, nu / mu),
            (True, True, True): lambda: (mu, nu, tau),
        }
        mu, nu, tau = calc_map[known]()

        # Apply per-layer scaling
        mu = mu ** (1./depth)
        nu = nu ** (1./depth)
        tau = tau ** (1./depth) if is_tau_fixed else nu / mu

        olayer = [Unitary(features, features, bias=use_bias) for _ in range(depth+1)]
        self.orth_layers = nn.Sequential(*olayer)
        mlayer = [MonLipNet(features, unit_features, mu, nu, tau,
                              is_mu_fixed, is_nu_fixed, is_tau_fixed, act) for _ in range(depth)]
        self.mon_layers = nn.Sequential(*mlayer)

    def forward(self, x):
        """Forward pass of the BiLipNet.

        Args:
            x (torch.Tensor): inputs, shape (batch_size, features).

        Returns:
            torch.Tensor: outputs, shape (batch_size, features).
        """
        for k in range(self.depth):
            x = self.orth_layers[k](x)
            x = self.mon_layers[k](x)
        x = self.orth_layers[self.depth](x)
        return x 
    
    def direct_to_explicit(self) -> Params:
        """Convert direct params to explicit params.

        Returns:
            Params: explicit parameters of the MonLip and unitary layers (numpy
                arrays), plus the bounds `lipmin`, `lipmax` and `distortion`.
        """
        monlip_explict_layers = [
            layer.direct_to_explicit() for layer in self.mon_layers
        ]
        unitary_explict_layers = [
            layer.direct_to_explicit() for layer in self.orth_layers
        ]

        lipmin, lipmax, tau = self.get_bounds()
        # get the bilipnet properties
        return Params(monlip_layers=monlip_explict_layers,
                                   unitary_layers=unitary_explict_layers,
                                   lipmin=lipmin,
                                   lipmax=lipmax,
                                   distortion=tau)
    
    def explicit_call(self, x: np.array, explicit: Params, act_mon = lambda x: np.maximum(0, x)) -> np.array:
        """Call method for the BiLipNet layer using explicit parameters.

        Args:
            x (np.array): Input array of shape (batch_size, features).
            explicit (Params): Params object containing explicit parameters.
            act_mon (callable): Activation function for the MonLip layers, as a numpy
                function (default: ReLU).

        Returns:
            np.array: Output array of shape (batch_size, features).
        """
        for k in range(self.depth):
            x = self.orth_layers[k].explicit_call( x, explicit.unitary_layers[k])
            x = self.mon_layers[k].explicit_call( x, explicit.monlip_layers[k], act_mon)
        x = self.orth_layers[self.depth].explicit_call( x, explicit.unitary_layers[self.depth])
        return x
    
    def get_bounds(self):
        """Get the bounds for the BiLipNet layer."""
        lipmin, lipmax, tau = 1., 1., 1.
        for k in range(self.depth):
            mu, nu, ta = self.mon_layers[k].get_bounds()
            lipmin *= mu 
            lipmax *= nu 
            tau *= ta 
        return lipmin, lipmax, tau
    
    def inverse(self, y: np.array,
                alphas: Sequence[float],
                inverse_activation_fns: Sequence[callable],
                iterations: Sequence[int],
                Lambdas: Sequence[float]):
        """Inverse of the BiLipNet.

        Args:
            y (np.array): Output array to be inverted.
            alphas (Sequence[float]): alpha value for each layer's solver.
            inverse_activation_fns (Sequence[callable]): inverse activation function for
                each layer.
            iterations (Sequence[int]): number of iterations for each layer's solver.
            Lambdas (Sequence[float]): step size for each layer's solver.

        Returns:
            np.array: the recovered inputs.
        """
        x = y
        for k in range(self.depth, 0, -1):
            x = self.orth_layers[k].inverse(x)
            
            x = self.mon_layers[k-1].inverse(
                x, 
                alpha=alphas[k-1],
                inverse_activation_fn=inverse_activation_fns[k-1],
                iterations=iterations[k-1],
                Lambda=Lambdas[k-1])
        x = self.orth_layers[0].inverse(x)
        return x