"""
Adsorbate molecule representations and utilities.
"""

from typing import Optional
from ase import Atoms
from ase.build import molecule
import numpy as np


class Adsorbate:
    """
    Represents an adsorbate molecule.

    Wraps ASE Atoms with additional functionality for adsorbates.
    """

    def __init__(self, atoms: Atoms, binding_atom_index: Optional[int] = None):
        """
        Args:
            atoms: ASE Atoms object for the adsorbate
            binding_atom_index: Index of the atom that binds to surface
        """
        self.atoms = atoms
        self.binding_atom_index = binding_atom_index

    @classmethod
    def create_molecule(
        cls,
        name: str,
        binding_atom_index: Optional[int] = None,
    ) -> "Adsorbate":
        """
        Create adsorbate from molecular database.

        Args:
            name: Molecule name (e.g., 'CO', 'H2O', 'CH4')
            binding_atom_index: Index of binding atom

        Returns:
            Adsorbate object
        """
        atoms = molecule(name)

        # Auto-detect binding atom if not specified
        if binding_atom_index is None:
            binding_atom_index = cls._detect_binding_atom(atoms, name)

        return cls(atoms, binding_atom_index)

    @staticmethod
    def _detect_binding_atom(atoms: Atoms, name: str) -> int:
        """
        Heuristically detect which atom binds to the surface.

        Args:
            atoms: Adsorbate atoms
            name: Molecule name

        Returns:
            Index of binding atom
        """
        symbols = atoms.get_chemical_symbols()

        # Common binding atoms
        binding_elements = {
            "CO": "C",
            "CO2": "C",
            "NO": "N",
            "NO2": "N",
            "H2O": "O",
            "OH": "O",
            "CH3": "C",
            "CH4": "C",
            "NH3": "N",
        }

        if name in binding_elements:
            target_element = binding_elements[name]
            for i, symbol in enumerate(symbols):
                if symbol == target_element:
                    return i

        # Default: return first atom
        return 0

    def orient_for_adsorption(
        self,
        direction: str = "vertical",
    ):
        """
        Orient molecule for adsorption.

        Args:
            direction: Orientation direction ('vertical', 'horizontal')
        """
        if direction == "vertical":
            # Align binding atom to point downward (-z direction)
            if self.binding_atom_index is not None:
                positions = self.atoms.get_positions()
                com = self.atoms.get_center_of_mass()

                # Vector from COM to binding atom
                vec = positions[self.binding_atom_index] - com

                # Rotate to align with -z direction
                from ase.geometry import get_angles
                # Implementation would go here
                pass

    def get_atoms(self) -> Atoms:
        """Get underlying ASE Atoms object."""
        return self.atoms

    def copy(self) -> "Adsorbate":
        """Create a copy of the adsorbate."""
        return Adsorbate(
            self.atoms.copy(),
            binding_atom_index=self.binding_atom_index,
        )

    def __repr__(self):
        formula = self.atoms.get_chemical_formula()
        return f"Adsorbate({formula}, n_atoms={len(self.atoms)})"


def create_molecule(name: str, **kwargs) -> Atoms:
    """
    Convenience function to create a molecule.

    Args:
        name: Molecule name
        **kwargs: Additional arguments

    Returns:
        ASE Atoms object
    """
    return Adsorbate.create_molecule(name, **kwargs).get_atoms()


# Common adsorbates for catalysis
COMMON_ADSORBATES = {
    "CO": "Carbon monoxide",
    "CO2": "Carbon dioxide",
    "H2": "Hydrogen",
    "H2O": "Water",
    "OH": "Hydroxyl",
    "O2": "Oxygen",
    "N2": "Nitrogen",
    "NO": "Nitric oxide",
    "NO2": "Nitrogen dioxide",
    "NH3": "Ammonia",
    "CH4": "Methane",
    "CH3": "Methyl",
    "CH2": "Methylene",
    "CH": "Methylidyne",
    "C": "Carbon atom",
    "H": "Hydrogen atom",
    "O": "Oxygen atom",
    "N": "Nitrogen atom",
}


def list_common_adsorbates() -> dict:
    """
    Get dictionary of common adsorbates.

    Returns:
        Dictionary mapping molecule names to descriptions
    """
    return COMMON_ADSORBATES.copy()
