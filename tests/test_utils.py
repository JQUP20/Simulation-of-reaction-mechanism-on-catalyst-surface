"""
Tests for utility functions.
"""

import pytest
import numpy as np
from ase.build import molecule
from catalyst_sim.utils.graph import atoms_to_graph, build_neighbor_list
from catalyst_sim.utils.metrics import calculate_mae, calculate_rmse, calculate_r2


def test_atoms_to_graph():
    """Test conversion of atoms to graph."""
    atoms = molecule('H2O')

    z, positions, edge_index = atoms_to_graph(atoms, cutoff=2.0)

    assert len(z) == 3
    assert positions.shape == (3, 3)
    assert edge_index.shape[0] == 2
    assert edge_index.shape[1] > 0


def test_build_neighbor_list():
    """Test neighbor list construction."""
    positions = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [10.0, 10.0, 10.0],  # Far away
    ])

    edge_index, edge_vectors = build_neighbor_list(
        positions,
        cutoff=2.0,
    )

    # Should have edges between close atoms, not the far one
    assert edge_index.shape[1] > 0
    assert edge_vectors.shape[0] == edge_index.shape[1]
    assert edge_vectors.shape[1] == 3


def test_calculate_mae():
    """Test MAE calculation."""
    pred = np.array([1.0, 2.0, 3.0])
    true = np.array([1.1, 2.2, 2.8])

    mae = calculate_mae(pred, true)

    assert mae > 0
    assert mae < 1.0


def test_calculate_rmse():
    """Test RMSE calculation."""
    pred = np.array([1.0, 2.0, 3.0])
    true = np.array([1.1, 2.2, 2.8])

    rmse = calculate_rmse(pred, true)

    assert rmse > 0
    assert rmse < 1.0


def test_calculate_r2():
    """Test R² calculation."""
    # Perfect prediction
    pred = np.array([1.0, 2.0, 3.0, 4.0])
    true = np.array([1.0, 2.0, 3.0, 4.0])

    r2 = calculate_r2(pred, true)

    assert np.isclose(r2, 1.0)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
