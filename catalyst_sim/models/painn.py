"""
PaiNN: Polarizable Atom Interaction Neural Network

Implementation based on:
Schütt et al., "Equivariant message passing for the prediction of
tensorial properties and molecular spectra" (2021)
"""

import torch
import torch.nn as nn
from typing import Dict, Optional
from .layers import RadialBasis, CosineCutoff, Dense, scatter_sum


class PaiNNMessage(nn.Module):
    """
    Message passing layer for PaiNN.

    Computes messages between atoms based on scalar and vector features.
    """

    def __init__(self, n_atom_basis: int, n_rbf: int):
        """
        Args:
            n_atom_basis: Number of atom feature channels
            n_rbf: Number of radial basis functions
        """
        super().__init__()
        self.n_atom_basis = n_atom_basis

        # Filter generation network for scalar messages
        self.scalar_message_net = nn.Sequential(
            Dense(n_rbf, n_atom_basis, activation=nn.SiLU()),
            Dense(n_atom_basis, 3 * n_atom_basis),
        )

    def forward(
        self,
        scalar: torch.Tensor,
        vector: torch.Tensor,
        edge_index: torch.Tensor,
        edge_rbf: torch.Tensor,
        edge_vector: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute messages between atoms.

        Args:
            scalar: Scalar features (n_atoms, n_atom_basis)
            vector: Vector features (n_atoms, n_atom_basis, 3)
            edge_index: Edge indices [2, n_edges] (source, target)
            edge_rbf: Radial basis functions (n_edges, n_rbf)
            edge_vector: Normalized edge vectors (n_edges, 3)

        Returns:
            Tuple of (scalar_message, vector_message)
        """
        # Get source and target indices
        idx_i, idx_j = edge_index[0], edge_index[1]

        # Generate filter values
        W = self.scalar_message_net(edge_rbf)  # (n_edges, 3 * n_atom_basis)
        W = W.reshape(-1, self.n_atom_basis, 3)  # (n_edges, n_atom_basis, 3)

        # Split into three components
        W_s = W[:, :, 0]  # Scalar -> scalar
        W_v = W[:, :, 1]  # Vector -> scalar
        W_vs = W[:, :, 2]  # Scalar -> vector

        # Scalar message: φ_j * W_s
        scalar_j = scalar[idx_j]  # (n_edges, n_atom_basis)
        scalar_message = scalar_j * W_s  # (n_edges, n_atom_basis)

        # Vector -> scalar message: (v_j · r_ij) * W_v
        vector_j = vector[idx_j]  # (n_edges, n_atom_basis, 3)
        edge_vector_expanded = edge_vector.unsqueeze(1)  # (n_edges, 1, 3)
        vs_message = (vector_j * edge_vector_expanded).sum(dim=-1) * W_v  # (n_edges, n_atom_basis)
        scalar_message = scalar_message + vs_message

        # Scalar -> vector message: φ_j * W_vs * r_ij
        sv_message = (scalar_j * W_vs).unsqueeze(-1) * edge_vector.unsqueeze(1)  # (n_edges, n_atom_basis, 3)
        vector_message = sv_message + vector_j  # Include identity connection

        # Aggregate messages
        n_atoms = scalar.shape[0]
        scalar_out = scatter_sum(scalar_message, idx_i, dim=0, dim_size=n_atoms)
        vector_out = scatter_sum(vector_message, idx_i, dim=0, dim_size=n_atoms)

        return scalar_out, vector_out


class PaiNNUpdate(nn.Module):
    """
    Update layer for PaiNN.

    Updates scalar and vector features using self-interaction.
    """

    def __init__(self, n_atom_basis: int):
        """
        Args:
            n_atom_basis: Number of atom feature channels
        """
        super().__init__()
        self.n_atom_basis = n_atom_basis

        # Vector -> scalar update
        self.vector_to_scalar_net = nn.Sequential(
            Dense(n_atom_basis, n_atom_basis, activation=nn.SiLU()),
            Dense(n_atom_basis, 3 * n_atom_basis),
        )

        # Scalar update
        self.scalar_update_net = nn.Sequential(
            Dense(2 * n_atom_basis, n_atom_basis, activation=nn.SiLU()),
            Dense(n_atom_basis, 3 * n_atom_basis),
        )

    def forward(
        self,
        scalar: torch.Tensor,
        vector: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Update scalar and vector features.

        Args:
            scalar: Scalar features (n_atoms, n_atom_basis)
            vector: Vector features (n_atoms, n_atom_basis, 3)

        Returns:
            Tuple of (scalar_updated, vector_updated)
        """
        # Vector magnitudes: ||v||²
        v_norm_sq = (vector ** 2).sum(dim=-1)  # (n_atoms, n_atom_basis)

        # Generate gating values from vector magnitudes
        v_gate = self.vector_to_scalar_net(v_norm_sq)  # (n_atoms, 3 * n_atom_basis)
        v_gate = v_gate.reshape(-1, self.n_atom_basis, 3)

        # Split gating values
        a_vv = v_gate[:, :, 0]  # Vector -> vector gate
        a_sv = v_gate[:, :, 1]  # Vector -> scalar contribution
        a_ss = v_gate[:, :, 2]  # Scalar -> scalar gate

        # Update vectors: gated self-interaction
        vector_update = vector * a_vv.unsqueeze(-1)

        # Update scalars: combine scalar and vector information
        scalar_input = torch.cat([scalar, a_sv], dim=-1)  # (n_atoms, 2 * n_atom_basis)
        scalar_gate = self.scalar_update_net(scalar_input)  # (n_atoms, 3 * n_atom_basis)
        scalar_gate = scalar_gate.reshape(-1, self.n_atom_basis, 3)

        # Apply gating
        a_ss_gate = scalar_gate[:, :, 0]
        a_sv_gate = scalar_gate[:, :, 1]
        a_vv_scalar = scalar_gate[:, :, 2]

        scalar_update = scalar * a_ss_gate + a_sv * a_sv_gate

        return scalar_update, vector_update


class PaiNNInteraction(nn.Module):
    """
    Combined message passing and update for PaiNN.
    """

    def __init__(self, n_atom_basis: int, n_rbf: int):
        """
        Args:
            n_atom_basis: Number of atom feature channels
            n_rbf: Number of radial basis functions
        """
        super().__init__()
        self.message = PaiNNMessage(n_atom_basis, n_rbf)
        self.update = PaiNNUpdate(n_atom_basis)

    def forward(
        self,
        scalar: torch.Tensor,
        vector: torch.Tensor,
        edge_index: torch.Tensor,
        edge_rbf: torch.Tensor,
        edge_vector: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply one interaction block.

        Args:
            scalar: Scalar features (n_atoms, n_atom_basis)
            vector: Vector features (n_atoms, n_atom_basis, 3)
            edge_index: Edge indices [2, n_edges]
            edge_rbf: Radial basis functions (n_edges, n_rbf)
            edge_vector: Normalized edge vectors (n_edges, 3)

        Returns:
            Tuple of (scalar_updated, vector_updated)
        """
        # Message passing
        ds, dv = self.message(scalar, vector, edge_index, edge_rbf, edge_vector)
        scalar = scalar + ds
        vector = vector + dv

        # Self-update
        ds, dv = self.update(scalar, vector)
        scalar = scalar + ds
        vector = vector + dv

        return scalar, vector


class PaiNNOutput(nn.Module):
    """
    Output layer for PaiNN to predict energies and forces.
    """

    def __init__(
        self,
        n_atom_basis: int,
        n_hidden: int = None,
        predict_forces: bool = True,
    ):
        """
        Args:
            n_atom_basis: Number of atom feature channels
            n_hidden: Hidden layer size (default: n_atom_basis)
            predict_forces: Whether to predict forces from vector features
        """
        super().__init__()
        self.predict_forces = predict_forces

        if n_hidden is None:
            n_hidden = n_atom_basis

        # Energy prediction from scalar features
        self.energy_net = nn.Sequential(
            Dense(n_atom_basis, n_hidden, activation=nn.SiLU()),
            Dense(n_hidden, n_hidden // 2, activation=nn.SiLU()),
            Dense(n_hidden // 2, 1),
        )

        # Force prediction from vector features
        if predict_forces:
            self.force_net = nn.Sequential(
                Dense(n_atom_basis, n_hidden, activation=nn.SiLU()),
                Dense(n_hidden, 1),
            )

    def forward(
        self,
        scalar: torch.Tensor,
        vector: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Predict energy and forces.

        Args:
            scalar: Scalar features (n_atoms, n_atom_basis)
            vector: Vector features (n_atoms, n_atom_basis, 3)
            batch: Batch indices (n_atoms,) for batched prediction

        Returns:
            Dictionary with 'energy' and optionally 'forces'
        """
        # Predict atomic energies
        atomic_energies = self.energy_net(scalar)  # (n_atoms, 1)

        # Sum over atoms to get total energy
        if batch is not None:
            # Batched case: sum within each molecule
            n_molecules = int(batch.max()) + 1
            energy = scatter_sum(
                atomic_energies.squeeze(-1),
                batch,
                dim=0,
                dim_size=n_molecules,
            )
        else:
            # Single molecule case
            energy = atomic_energies.sum(dim=0)

        output = {"energy": energy}

        # Predict forces from vector features
        if self.predict_forces:
            # Force weights from scalar magnitudes
            force_weights = self.force_net(
                (vector ** 2).sum(dim=-1)
            )  # (n_atoms, 1)

            # Weighted sum of vector features
            forces = (vector * force_weights.unsqueeze(-1)).sum(dim=1)  # (n_atoms, 3)
            output["forces"] = forces

        return output


class PaiNN(nn.Module):
    """
    PaiNN: Polarizable Atom Interaction Neural Network

    Equivariant graph neural network for molecular property prediction.
    Maintains both scalar (invariant) and vector (equivariant) features.
    """

    def __init__(
        self,
        n_atom_basis: int = 128,
        n_interactions: int = 3,
        n_rbf: int = 20,
        cutoff: float = 5.0,
        max_z: int = 100,
        predict_forces: bool = True,
    ):
        """
        Args:
            n_atom_basis: Number of features per atom
            n_interactions: Number of interaction blocks
            n_rbf: Number of radial basis functions
            cutoff: Cutoff distance for interactions
            max_z: Maximum atomic number
            predict_forces: Whether to predict forces
        """
        super().__init__()
        self.n_atom_basis = n_atom_basis
        self.n_interactions = n_interactions
        self.cutoff = cutoff
        self.predict_forces = predict_forces

        # Atom embedding
        self.embedding = nn.Embedding(max_z, n_atom_basis)

        # Radial basis functions and cutoff
        self.rbf = RadialBasis(n_rbf=n_rbf, cutoff=cutoff)
        self.cutoff_fn = CosineCutoff(cutoff=cutoff)

        # Interaction blocks
        self.interactions = nn.ModuleList([
            PaiNNInteraction(n_atom_basis, n_rbf)
            for _ in range(n_interactions)
        ])

        # Output network
        self.output = PaiNNOutput(
            n_atom_basis,
            predict_forces=predict_forces,
        )

    def forward(
        self,
        z: torch.Tensor,
        positions: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through PaiNN.

        Args:
            z: Atomic numbers (n_atoms,)
            positions: Atomic positions (n_atoms, 3)
            edge_index: Edge indices [2, n_edges]
            batch: Batch indices (n_atoms,) for batched prediction

        Returns:
            Dictionary with predictions ('energy', 'forces', etc.)
        """
        # Initialize scalar features from atomic numbers
        scalar = self.embedding(z)  # (n_atoms, n_atom_basis)

        # Initialize vector features as zeros
        vector = torch.zeros(
            scalar.shape[0],
            self.n_atom_basis,
            3,
            dtype=scalar.dtype,
            device=scalar.device,
        )  # (n_atoms, n_atom_basis, 3)

        # Compute edge features
        idx_i, idx_j = edge_index[0], edge_index[1]
        pos_i = positions[idx_i]
        pos_j = positions[idx_j]

        # Edge vectors and distances
        edge_vec = pos_j - pos_i  # (n_edges, 3)
        edge_dist = torch.norm(edge_vec, dim=-1, keepdim=True)  # (n_edges, 1)
        edge_vec_normalized = edge_vec / (edge_dist + 1e-8)  # (n_edges, 3)

        # Radial basis functions
        edge_rbf = self.rbf(edge_dist.squeeze(-1))  # (n_edges, n_rbf)
        edge_cutoff = self.cutoff_fn(edge_dist.squeeze(-1))  # (n_edges,)
        edge_rbf = edge_rbf * edge_cutoff.unsqueeze(-1)

        # Apply interaction blocks
        for interaction in self.interactions:
            scalar, vector = interaction(
                scalar,
                vector,
                edge_index,
                edge_rbf,
                edge_vec_normalized,
            )

        # Predict output
        output = self.output(scalar, vector, batch)

        return output

    def reset_parameters(self):
        """Reset all learnable parameters."""
        self.embedding.reset_parameters()
        for interaction in self.interactions:
            for module in interaction.modules():
                if hasattr(module, 'reset_parameters'):
                    module.reset_parameters()
        for module in self.output.modules():
            if hasattr(module, 'reset_parameters'):
                module.reset_parameters()
