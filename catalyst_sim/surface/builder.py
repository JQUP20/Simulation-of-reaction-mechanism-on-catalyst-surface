"""
Surface builder utilities for creating complex catalyst structures.
"""

import numpy as np
from typing import Optional, Tuple, List
from ase import Atoms
from ase.build import add_adsorbate, molecule
from .surface import CatalystSurface


class SurfaceBuilder:
    """
    Builder class for creating complex catalyst surface structures.
    """

    @staticmethod
    def create_alloy_surface(
        elements: List[str],
        composition: List[float],
        size: Tuple[int, int, int],
        miller_indices: Tuple[int, int, int] = (1, 1, 1),
        random_seed: Optional[int] = None,
        **kwargs,
    ) -> CatalystSurface:
        """
        Create a random alloy surface.

        Args:
            elements: List of element symbols
            composition: List of compositions (must sum to 1.0)
            size: Surface size (nx, ny, n_layers)
            miller_indices: Miller indices
            random_seed: Random seed for reproducibility
            **kwargs: Additional arguments for surface creation

        Returns:
            CatalystSurface with random alloy composition
        """
        if not np.isclose(sum(composition), 1.0):
            raise ValueError("Compositions must sum to 1.0")

        # Create base surface with first element
        surface = CatalystSurface.create_fcc_surface(
            elements[0],
            size=size,
            miller_indices=miller_indices,
            **kwargs,
        )

        # Randomly replace atoms to create alloy
        if random_seed is not None:
            np.random.seed(random_seed)

        n_atoms = len(surface.atoms)
        atom_types = np.random.choice(
            elements,
            size=n_atoms,
            p=composition,
        )

        # Set chemical symbols
        surface.atoms.set_chemical_symbols(atom_types)

        return surface

    @staticmethod
    def create_stepped_surface(
        symbol: str,
        terrace_width: int,
        step_height: int = 1,
        size: Tuple[int, int] = (4, 4),
        **kwargs,
    ) -> CatalystSurface:
        """
        Create a stepped surface with terraces and steps.

        Args:
            symbol: Element symbol
            terrace_width: Width of terrace in atoms
            step_height: Height of step in atomic layers
            size: Surface size (nx, ny)
            **kwargs: Additional arguments

        Returns:
            CatalystSurface with steps
        """
        # Create base (111) surface
        n_layers = step_height * (size[1] // terrace_width + 1) + 2
        surface = CatalystSurface.create_fcc_surface(
            symbol,
            size=(size[0], size[1], n_layers),
            miller_indices=(1, 1, 1),
            **kwargs,
        )

        atoms = surface.atoms
        positions = atoms.get_positions()

        # Create steps by removing atoms
        y_coords = positions[:, 1]
        z_coords = positions[:, 2]

        keep_indices = []
        for i in range(len(atoms)):
            # Determine which terrace this atom belongs to
            terrace_idx = int(y_coords[i] / (terrace_width * 2.4))  # Approximate spacing
            required_z = z_coords.min() + terrace_idx * step_height * 2.3  # Layer spacing

            # Keep atom if it's at or below the required height
            if z_coords[i] <= required_z + 1.0:
                keep_indices.append(i)

        # Create new surface with stepped structure
        stepped_atoms = atoms[keep_indices]
        return CatalystSurface(stepped_atoms)

    @staticmethod
    def create_nanoparticle(
        symbol: str,
        n_atoms: int,
        structure: str = "icosahedron",
        **kwargs,
    ) -> Atoms:
        """
        Create a catalyst nanoparticle.

        Args:
            symbol: Element symbol
            n_atoms: Approximate number of atoms
            structure: Nanoparticle structure ('icosahedron', 'decahedron', 'fcc')
            **kwargs: Additional arguments

        Returns:
            ASE Atoms object representing the nanoparticle
        """
        from ase.cluster import Icosahedron, Decahedron, FaceCenteredCubic

        # Estimate size based on number of atoms
        # For icosahedron: N ≈ (10n³ + 15n² + 11n + 3) / 3
        # Approximate: n ≈ (N/4)^(1/3)
        n_shells = int((n_atoms / 4) ** (1 / 3)) + 1

        if structure == "icosahedron":
            particle = Icosahedron(symbol, noshells=n_shells, **kwargs)
        elif structure == "decahedron":
            particle = Decahedron(symbol, p=n_shells, q=n_shells, r=0, **kwargs)
        elif structure == "fcc":
            particle = FaceCenteredCubic(
                symbol,
                surfaces=[[1, 0, 0], [1, 1, 0], [1, 1, 1]],
                layers=[n_shells, n_shells, n_shells],
                **kwargs,
            )
        else:
            raise ValueError(f"Unknown structure: {structure}")

        return particle

    @staticmethod
    def add_multiple_adsorbates(
        surface: CatalystSurface,
        adsorbate: Atoms,
        n_adsorbates: int,
        height: float = 2.0,
        min_distance: float = 3.0,
        random_seed: Optional[int] = None,
    ) -> Atoms:
        """
        Add multiple adsorbates to surface at random positions.

        Args:
            surface: Catalyst surface
            adsorbate: Adsorbate molecule
            n_adsorbates: Number of adsorbates to add
            height: Height above surface
            min_distance: Minimum distance between adsorbates
            random_seed: Random seed

        Returns:
            Atoms object with adsorbates
        """
        if random_seed is not None:
            np.random.seed(random_seed)

        atoms = surface.atoms.copy()
        cell = atoms.get_cell()

        # Get surface height
        z_max = atoms.get_positions()[:, 2].max()

        # Place adsorbates
        adsorbate_positions = []

        for _ in range(n_adsorbates):
            # Try to find a valid position
            for attempt in range(100):
                # Random x, y position
                x = np.random.uniform(0, cell[0, 0])
                y = np.random.uniform(0, cell[1, 1])
                z = z_max + height

                position = np.array([x, y, z])

                # Check distance to existing adsorbates
                if len(adsorbate_positions) == 0:
                    valid = True
                else:
                    distances = [
                        np.linalg.norm(position[:2] - pos[:2])
                        for pos in adsorbate_positions
                    ]
                    valid = min(distances) >= min_distance

                if valid:
                    adsorbate_positions.append(position)
                    break

            # Add adsorbate
            ads_copy = adsorbate.copy()
            ads_center = ads_copy.get_center_of_mass()
            ads_copy.translate(position - ads_center)
            atoms.extend(ads_copy)

        return atoms
