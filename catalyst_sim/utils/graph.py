"""
Graph construction utilities for converting atomic structures to graphs.
"""

import numpy as np
from typing import Tuple
from ase import Atoms
from scipy.spatial import cKDTree


def build_neighbor_list(
    positions: np.ndarray,
    cutoff: float,
    cell: np.ndarray = None,
    pbc: np.ndarray = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build neighbor list for atoms within cutoff distance.

    Args:
        positions: Atomic positions (n_atoms, 3)
        cutoff: Cutoff radius
        cell: Unit cell vectors (3, 3)
        pbc: Periodic boundary conditions (3,)

    Returns:
        Tuple of (edge_index, edge_vectors)
        - edge_index: Array of shape (2, n_edges) with [source, target] indices
        - edge_vectors: Array of shape (n_edges, 3) with edge displacement vectors
    """
    n_atoms = len(positions)

    # For non-periodic systems
    if pbc is None or not np.any(pbc):
        tree = cKDTree(positions)
        pairs = tree.query_pairs(cutoff, output_type='ndarray')

        # Create bidirectional edges
        edge_index = np.concatenate([pairs, pairs[:, ::-1]], axis=0).T

        # Calculate edge vectors
        edge_vectors = positions[edge_index[1]] - positions[edge_index[0]]

        return edge_index, edge_vectors

    # For periodic systems
    else:
        from ase.neighborlist import neighbor_list

        # Create temporary atoms object for ASE neighbor list
        from ase import Atoms as ASEAtoms

        temp_atoms = ASEAtoms(
            numbers=np.ones(n_atoms, dtype=int),
            positions=positions,
            cell=cell,
            pbc=pbc,
        )

        # Use ASE's neighbor list
        i, j, S = neighbor_list('ijS', temp_atoms, cutoff)

        # Edge vectors with PBC
        edge_vectors = (
            positions[j] - positions[i] + np.dot(S, cell)
        )

        edge_index = np.array([i, j])

        return edge_index, edge_vectors


def atoms_to_graph(
    atoms: Atoms,
    cutoff: float = 5.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert ASE Atoms object to graph representation.

    Args:
        atoms: ASE Atoms object
        cutoff: Cutoff radius for neighbor list

    Returns:
        Tuple of (atomic_numbers, positions, edge_index)
        - atomic_numbers: Array of atomic numbers (n_atoms,)
        - positions: Atomic positions (n_atoms, 3)
        - edge_index: Edge indices (2, n_edges)
    """
    atomic_numbers = atoms.get_atomic_numbers()
    positions = atoms.get_positions()

    # Build neighbor list
    edge_index, _ = build_neighbor_list(
        positions,
        cutoff,
        cell=atoms.get_cell() if atoms.pbc.any() else None,
        pbc=atoms.pbc,
    )

    return atomic_numbers, positions, edge_index


def batch_graphs(graphs: list) -> dict:
    """
    Batch multiple graphs into a single graph for batched processing.

    Args:
        graphs: List of (z, pos, edge_index) tuples

    Returns:
        Dictionary with batched graph data
    """
    batch_z = []
    batch_pos = []
    batch_edge_index = []
    batch_indices = []

    n_atoms_cumsum = 0

    for graph_idx, (z, pos, edge_index) in enumerate(graphs):
        n_atoms = len(z)

        batch_z.append(z)
        batch_pos.append(pos)

        # Offset edge indices for batching
        batch_edge_index.append(edge_index + n_atoms_cumsum)

        # Track which atoms belong to which graph
        batch_indices.extend([graph_idx] * n_atoms)

        n_atoms_cumsum += n_atoms

    return {
        'z': np.concatenate(batch_z),
        'positions': np.concatenate(batch_pos),
        'edge_index': np.concatenate(batch_edge_index, axis=1),
        'batch': np.array(batch_indices),
    }


def radius_graph(
    positions: np.ndarray,
    cutoff: float,
    batch: np.ndarray = None,
    max_num_neighbors: int = 32,
) -> np.ndarray:
    """
    Construct radius graph (all pairs within cutoff).

    Args:
        positions: Atomic positions (n_atoms, 3)
        cutoff: Cutoff radius
        batch: Batch indices (n_atoms,)
        max_num_neighbors: Maximum neighbors per atom

    Returns:
        Edge index array (2, n_edges)
    """
    if batch is None:
        batch = np.zeros(len(positions), dtype=int)

    edges = []

    # Process each graph in the batch separately
    for graph_id in np.unique(batch):
        mask = batch == graph_id
        graph_positions = positions[mask]
        atom_indices = np.where(mask)[0]

        # Build tree for this graph
        tree = cKDTree(graph_positions)

        # Query neighbors
        for i, pos in enumerate(graph_positions):
            distances, neighbors = tree.query(
                pos,
                k=min(max_num_neighbors + 1, len(graph_positions)),
                distance_upper_bound=cutoff,
            )

            # Skip self-loops and invalid distances
            valid = (neighbors < len(graph_positions)) & (neighbors != i)
            neighbors = neighbors[valid]

            # Add edges
            for j in neighbors:
                edges.append([atom_indices[i], atom_indices[j]])

    if len(edges) == 0:
        return np.zeros((2, 0), dtype=int)

    return np.array(edges).T
