"""
Basic layers and functions for neural network models.
"""

import torch
import torch.nn as nn
import numpy as np


class RadialBasis(nn.Module):
    """
    Radial basis functions for encoding interatomic distances.

    Uses Gaussian basis functions: φ_k(r) = exp(-(r - μ_k)² / β²)
    """

    def __init__(self, n_rbf: int = 20, cutoff: float = 5.0, trainable: bool = False):
        """
        Args:
            n_rbf: Number of radial basis functions
            cutoff: Cutoff distance
            trainable: Whether basis centers and widths are trainable
        """
        super().__init__()
        self.n_rbf = n_rbf
        self.cutoff = cutoff

        # Initialize Gaussian centers and widths
        centers = torch.linspace(0, cutoff, n_rbf)
        widths = torch.FloatTensor([cutoff / n_rbf] * n_rbf)

        if trainable:
            self.centers = nn.Parameter(centers)
            self.widths = nn.Parameter(widths)
        else:
            self.register_buffer("centers", centers)
            self.register_buffer("widths", widths)

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        """
        Expand distances in radial basis functions.

        Args:
            distances: Tensor of shape (n_edges,) containing distances

        Returns:
            Tensor of shape (n_edges, n_rbf) with basis function values
        """
        # distances: (n_edges,) -> (n_edges, 1)
        # centers: (n_rbf,) -> (1, n_rbf)
        distances = distances.unsqueeze(-1)
        centers = self.centers.unsqueeze(0)
        widths = self.widths.unsqueeze(0)

        # Gaussian RBF: exp(-(r - μ)² / β²)
        rbf = torch.exp(-((distances - centers) / widths) ** 2)
        return rbf


class CosineCutoff(nn.Module):
    """
    Smooth cosine cutoff function.

    f(r) = 0.5 * (cos(π * r / r_cut) + 1) for r < r_cut
    f(r) = 0 for r >= r_cut
    """

    def __init__(self, cutoff: float = 5.0):
        """
        Args:
            cutoff: Cutoff distance
        """
        super().__init__()
        self.cutoff = cutoff

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        """
        Apply cutoff function to distances.

        Args:
            distances: Tensor of shape (n_edges,) containing distances

        Returns:
            Tensor of same shape with cutoff applied
        """
        # Compute cutoff values
        cutoffs = 0.5 * (torch.cos(np.pi * distances / self.cutoff) + 1.0)

        # Zero out values beyond cutoff
        cutoffs = cutoffs * (distances < self.cutoff).float()

        return cutoffs


class Dense(nn.Module):
    """
    Fully connected layer with activation.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        activation: nn.Module = None,
    ):
        """
        Args:
            in_features: Input feature dimension
            out_features: Output feature dimension
            bias: Whether to use bias
            activation: Activation function
        """
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.activation = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply linear transformation and activation."""
        x = self.linear(x)
        if self.activation is not None:
            x = self.activation(x)
        return x


class GatedEquivariantBlock(nn.Module):
    """
    Gated equivariant block for updating vector features.

    This block maintains equivariance by gating vector features
    with scalar features.
    """

    def __init__(
        self,
        n_sin: int,
        n_sout: int,
        n_vin: int,
        n_vout: int,
        n_hidden: int = None,
    ):
        """
        Args:
            n_sin: Input scalar feature dimension
            n_sout: Output scalar feature dimension
            n_vin: Input vector feature dimension
            n_vout: Output vector feature dimension
            n_hidden: Hidden dimension for scalar processing
        """
        super().__init__()
        self.n_sin = n_sin
        self.n_sout = n_sout
        self.n_vin = n_vin
        self.n_vout = n_vout

        if n_hidden is None:
            n_hidden = n_sout

        # Scalar mixing network
        self.scalar_net = nn.Sequential(
            Dense(n_sin, n_hidden, activation=nn.SiLU()),
            Dense(n_hidden, n_sout + n_vout),
        )

        # Vector processing
        if n_vin != n_vout:
            self.vector_mix = nn.Linear(n_vin, n_vout, bias=False)
        else:
            self.vector_mix = None

    def forward(
        self,
        scalar_input: torch.Tensor,
        vector_input: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply gated equivariant transformation.

        Args:
            scalar_input: Scalar features (n_atoms, n_sin)
            vector_input: Vector features (n_atoms, n_vin, 3)

        Returns:
            Tuple of (scalar_output, vector_output)
        """
        # Process scalars
        scalar_out = self.scalar_net(scalar_input)

        # Split into scalar update and gating values
        scalar_update = scalar_out[:, :self.n_sout]
        vector_gate = scalar_out[:, self.n_sout:].unsqueeze(-1)  # (n_atoms, n_vout, 1)

        # Process vectors
        if self.vector_mix is not None:
            # (n_atoms, n_vin, 3) -> (n_atoms, 3, n_vin) -> linear -> (n_atoms, 3, n_vout)
            vector_output = self.vector_mix(vector_input.transpose(-1, -2)).transpose(-1, -2)
        else:
            vector_output = vector_input

        # Gate vector features with scalar features
        vector_output = vector_output * vector_gate  # (n_atoms, n_vout, 3)

        return scalar_update, vector_output


def scatter_sum(
    src: torch.Tensor,
    index: torch.Tensor,
    dim: int = 0,
    dim_size: int = None,
) -> torch.Tensor:
    """
    Sum values from src into output at indices specified by index.

    Args:
        src: Source tensor
        index: Index tensor
        dim: Dimension along which to scatter
        dim_size: Size of output dimension

    Returns:
        Scattered tensor
    """
    if dim_size is None:
        dim_size = int(index.max()) + 1

    # Create output tensor
    shape = list(src.shape)
    shape[dim] = dim_size
    output = torch.zeros(shape, dtype=src.dtype, device=src.device)

    # Expand index to match src dimensions
    index_expanded = index
    for _ in range(src.dim() - index.dim()):
        index_expanded = index_expanded.unsqueeze(-1)
    index_expanded = index_expanded.expand_as(src)

    # Scatter
    output.scatter_add_(dim, index_expanded, src)

    return output
