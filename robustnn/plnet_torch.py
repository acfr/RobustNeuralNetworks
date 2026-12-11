# This file is a part of the RobustNeuralNetworks package. License is MIT: https://github.com/acfr/RobustNeuralNetworks/blob/main/LICENSE 

'''
PLNet is a neural network architecture that based on bilipnet.
It takes the quadratic potential of the output of the bilipnet.
This is useful for applications where we want to learn a potential function
that is Lipschitz continuous and has a known/unkown minimum.

Adapted from code in 
    "Monotone, Bi-Lipschitz, and Polyak-Łojasiewicz Networks" [https://arxiv.org/html/2402.01344v2]
Author: Dechuan Liu (Aug 2024)
'''
import torch
import torch.nn as nn
import numpy as np 
from robustnn.bilipnet_torch import BiLipNet
from robustnn.orthogonal_torch import Params

class PLNet(nn.Module):
    def __init__(self, 
                 BiLipBlock: BiLipNet,
                 add_constant: bool = False,
                 optimal_point: torch.Tensor = None,
                 c: float = 0.0):
        """PLNet: the quadratic potential of the output of a BiLipNet.

        PLNet is a neural network architecture based on BiLipNet. It takes the
        quadratic potential of the output of the BiLipNet. This is useful for
        applications where we want to learn a potential function that is Lipschitz
        continuous and has a known/unknown minimum.

        Args:
            BiLipBlock (BiLipNet): the base BiLipNet block (g).
            add_constant (bool): whether to add a learnable constant term to the
                quadratic potential (default: False).
            optimal_point (torch.Tensor): the known minimum of the potential, or None
                if there is no known minimum (default: None).
            c (float): constant added to the potential when `add_constant=False`
                (default: 0.0). With `add_constant=True` the constant is learned
                instead, starting from 0 (as in the JAX version).
        """
        super().__init__()
        self.bln = BiLipBlock
        self.use_bias = add_constant
        if add_constant:
            self.bias = nn.Parameter(torch.zeros(1))
        self.c = c

        self.optimal_point = optimal_point

    def forward(self, x, x_optimal: torch.Tensor = None):
        """Forward pass of the PLNet layer.

        Args:
            x (torch.Tensor): inputs, shape (batch_size, in_features).
            x_optimal (torch.Tensor): the optimal point to use instead of
                `optimal_point`, or None to keep it (default: None).

        Returns:
            torch.Tensor: potential values, shape (batch_size,).
        """
        optimal_point = self.optimal_point if x_optimal is None else x_optimal
        x = self.bln(x)

        if optimal_point is not None:
            x0 = self.bln(optimal_point)
        else:
            x0 = torch.zeros_like(x)
        y = 0.5 * ((x - x0) ** 2).mean(dim=-1)

        return y + (self.bias if self.use_bias else self.c)
    
    def direct_to_explicit(self, x_optimal = None, act_mon = lambda x: np.maximum(0, x)) -> Params:
        """Convert the direct parameters to explicit parameters.

        Args:
            x_optimal (np.array): the optimal point for the quadratic potential, or
                None to keep the current one. Its size should match the input size of
                the model, or be 1.
            act_mon (callable): activation function for the monotone layers, as a
                numpy function (default: ReLU).

        Returns:
            Params: explicit PLNet parameters (numpy arrays).
        """
        # check if we have an optimal point - use the new one from input, if no flow back to the original one
        optimal_point = None
        if self.optimal_point is not None:
            optimal_point = self.optimal_point.numpy(force=True)
        if x_optimal is not None:
            optimal_point = x_optimal
        
        if optimal_point is not None:
            def f_function(x: np.array, explicit: Params) -> np.array:
                # call the bilipnet with the optimal point
                # f = g(x) - g(x_optimal)
                g_x = self.bln.explicit_call(x, explicit, act_mon)
                g_x_optimal = self.bln.explicit_call(optimal_point, explicit, act_mon)
                
                # Calculate the quadratic potential
                return g_x - g_x_optimal
        else:
            def f_function(x: np.array, explicit: Params) -> np.array:
                # call the bilipnet with the optimal point
                # f = g(x)
                return self.bln.explicit_call(x, explicit, act_mon)
        
        # get the bilipnet properties
        lipmin, lipmax, distortion = self.bln.get_bounds()

        # convert the bilipnet to explicit
        explicit_params = Params(
            bilip_layer=self.bln.direct_to_explicit(),
            f_function=f_function,
            c=self.bias.numpy(force=True) if self.use_bias else self.c,
            optimal_point=optimal_point,
            lipmin=lipmin,
            lipmax=lipmax,
            distortion=distortion
        )

        return explicit_params

    def explicit_call(self, x: np.array, explicit: Params) -> np.array:
        """Explicit call for the PLNet layer.

        Args:
            x (np.array): inputs, shape (batch_size, in_features).
            explicit (Params): explicit parameters from `direct_to_explicit`.

        Returns:
            np.array: potential values, shape (batch_size,).
        """
        # Get the bilipnet output
        f = explicit.f_function(x, explicit.bilip_layer)

        # Calculate the quadratic potential
        y = 0.5 * np.mean(np.square(f), axis=-1) + explicit.c

        return y
    
    def get_bounds(self):
        """Get the bounds of the BiLipNet block.

        Returns:
            tuple: (lipmin, lipmax, tau).
        """
        lipmin, lipmax, tau = self.bln.get_bounds()
        return lipmin, lipmax, tau

    # Kept for backwards compatibility.
    _get_bounds = get_bounds
