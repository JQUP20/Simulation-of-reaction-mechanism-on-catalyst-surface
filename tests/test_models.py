"""
Tests for PaiNN model.
"""

import pytest
import torch
import numpy as np
from catalyst_sim.models import PaiNN


def test_painn_initialization():
    """Test PaiNN model initialization."""
    model = PaiNN(
        n_atom_basis=32,
        n_interactions=2,
        n_rbf=10,
        cutoff=5.0,
    )

    assert model.n_atom_basis == 32
    assert model.n_interactions == 2
    assert model.cutoff == 5.0


def test_painn_forward():
    """Test forward pass of PaiNN."""
    model = PaiNN(
        n_atom_basis=32,
        n_interactions=2,
        n_rbf=10,
        cutoff=5.0,
    )

    # Create dummy input
    n_atoms = 10
    n_edges = 30

    z = torch.randint(1, 10, (n_atoms,))
    positions = torch.randn(n_atoms, 3)
    edge_index = torch.randint(0, n_atoms, (2, n_edges))

    # Forward pass
    output = model(z, positions, edge_index)

    # Check output
    assert 'energy' in output
    assert output['energy'].shape == (1,)

    if model.predict_forces:
        assert 'forces' in output
        assert output['forces'].shape == (n_atoms, 3)


def test_painn_batched():
    """Test batched forward pass."""
    model = PaiNN(
        n_atom_basis=32,
        n_interactions=2,
    )

    # Create batched input
    z = torch.tensor([1, 1, 6, 8, 1, 1, 6, 8])  # Two molecules
    positions = torch.randn(8, 3)
    edge_index = torch.tensor([
        [0, 1, 1, 0, 4, 5, 5, 4],
        [1, 0, 2, 3, 5, 4, 6, 7],
    ])
    batch = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])

    output = model(z, positions, edge_index, batch=batch)

    assert output['energy'].shape == (2,)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
