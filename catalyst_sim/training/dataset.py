"""
Dataset classes for loading and processing atomic structure data.
"""

import torch
import numpy as np
from typing import List, Dict, Any, Optional
from torch.utils.data import Dataset
from ase import Atoms
from ase.db import connect
from ..utils.graph import atoms_to_graph


class AtomsDataset(Dataset):
    """
    Dataset for atomic structures with energies and forces.
    """

    def __init__(
        self,
        db_path: Optional[str] = None,
        atoms_list: Optional[List[Atoms]] = None,
        energies: Optional[List[float]] = None,
        forces: Optional[List[np.ndarray]] = None,
        cutoff: float = 5.0,
    ):
        """
        Args:
            db_path: Path to ASE database file
            atoms_list: List of Atoms objects (alternative to db_path)
            energies: List of energies (required if atoms_list is provided)
            forces: List of forces (required if atoms_list is provided)
            cutoff: Cutoff radius for neighbor list
        """
        self.cutoff = cutoff
        self.data = []

        if db_path is not None:
            self._load_from_database(db_path)
        elif atoms_list is not None:
            if energies is None or forces is None:
                raise ValueError("energies and forces required with atoms_list")
            self._load_from_lists(atoms_list, energies, forces)
        else:
            raise ValueError("Either db_path or atoms_list must be provided")

    def _load_from_database(self, db_path: str):
        """Load data from ASE database."""
        db = connect(db_path)

        for row in db.select():
            atoms = row.toatoms()
            energy = row.energy if hasattr(row, 'energy') else row.data.get('energy')
            forces = row.forces if hasattr(row, 'forces') else row.data.get('forces')

            if energy is None:
                continue

            if forces is not None and isinstance(forces, list):
                forces = np.array(forces)

            self.data.append({
                'atoms': atoms,
                'energy': energy,
                'forces': forces,
            })

    def _load_from_lists(
        self,
        atoms_list: List[Atoms],
        energies: List[float],
        forces: List[np.ndarray],
    ):
        """Load data from lists."""
        for atoms, energy, force in zip(atoms_list, energies, forces):
            self.data.append({
                'atoms': atoms,
                'energy': energy,
                'forces': force,
            })

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get a single data point."""
        item = self.data[idx]
        atoms = item['atoms']

        # Convert to graph
        z, positions, edge_index = atoms_to_graph(atoms, cutoff=self.cutoff)

        # Create data dictionary
        data = {
            'z': torch.tensor(z, dtype=torch.long),
            'positions': torch.tensor(positions, dtype=torch.float32),
            'edge_index': torch.tensor(edge_index, dtype=torch.long),
            'energy': torch.tensor([item['energy']], dtype=torch.float32),
        }

        if item['forces'] is not None:
            data['forces'] = torch.tensor(item['forces'], dtype=torch.float32)

        return data


def collate_atoms(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """
    Collate function for batching atomic structures.

    Args:
        batch: List of data dictionaries

    Returns:
        Batched data dictionary
    """
    # Collect data
    z_list = []
    positions_list = []
    edge_index_list = []
    energy_list = []
    forces_list = []
    batch_indices = []

    n_atoms_cumsum = 0

    for i, data in enumerate(batch):
        n_atoms = len(data['z'])

        z_list.append(data['z'])
        positions_list.append(data['positions'])

        # Offset edge indices for batching
        edge_index = data['edge_index'] + n_atoms_cumsum
        edge_index_list.append(edge_index)

        energy_list.append(data['energy'])

        if 'forces' in data:
            forces_list.append(data['forces'])

        # Batch indices for scatter operations
        batch_indices.extend([i] * n_atoms)

        n_atoms_cumsum += n_atoms

    # Concatenate
    batched = {
        'z': torch.cat(z_list, dim=0),
        'positions': torch.cat(positions_list, dim=0),
        'edge_index': torch.cat(edge_index_list, dim=1),
        'energy': torch.cat(energy_list, dim=0),
        'batch': torch.tensor(batch_indices, dtype=torch.long),
    }

    if forces_list:
        batched['forces'] = torch.cat(forces_list, dim=0)

    return batched


class TrajectoryDataset(Dataset):
    """
    Dataset for loading data from trajectory files.
    """

    def __init__(
        self,
        trajectory_path: str,
        cutoff: float = 5.0,
    ):
        """
        Args:
            trajectory_path: Path to trajectory file (.traj, .xyz, etc.)
            cutoff: Cutoff radius for neighbor list
        """
        from ase.io import read

        self.cutoff = cutoff
        self.atoms_list = read(trajectory_path, index=':')

    def __len__(self) -> int:
        return len(self.atoms_list)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get a single structure."""
        atoms = self.atoms_list[idx]

        # Convert to graph
        z, positions, edge_index = atoms_to_graph(atoms, cutoff=self.cutoff)

        data = {
            'z': torch.tensor(z, dtype=torch.long),
            'positions': torch.tensor(positions, dtype=torch.float32),
            'edge_index': torch.tensor(edge_index, dtype=torch.long),
        }

        # Add energy and forces if available
        try:
            energy = atoms.get_potential_energy()
            data['energy'] = torch.tensor([energy], dtype=torch.float32)
        except:
            pass

        try:
            forces = atoms.get_forces()
            data['forces'] = torch.tensor(forces, dtype=torch.float32)
        except:
            pass

        return data
