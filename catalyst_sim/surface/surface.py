"""
Catalyst surface representation and manipulation.
"""

import numpy as np
from typing import Optional, List, Tuple
from ase import Atoms
from ase.build import fcc111, fcc100, fcc110, bcc110, hcp0001
from dataclasses import dataclass


@dataclass
class SurfaceSite:
    """
    Represents an adsorption site on a catalyst surface.
    """
    position: np.ndarray
    site_type: str  # 'ontop', 'bridge', 'hollow', 'fcc', 'hcp'
    coordinating_atoms: List[int]  # Indices of surface atoms

    def __repr__(self):
        return f"SurfaceSite(type={self.site_type}, position={self.position})"


class CatalystSurface:
    """
    Represents a catalyst surface with methods for manipulation and analysis.

    Wraps ASE Atoms object with additional functionality specific to
    catalytic surface studies.
    """

    def __init__(self, atoms: Atoms, n_layers: Optional[int] = None):
        """
        Args:
            atoms: ASE Atoms object representing the surface
            n_layers: Number of layers in the surface slab
        """
        self.atoms = atoms
        self.n_layers = n_layers
        self._surface_indices = None
        self._bulk_indices = None

    @classmethod
    def create_fcc_surface(
        cls,
        symbol: str,
        size: Tuple[int, int, int],
        miller_indices: Tuple[int, int, int] = (1, 1, 1),
        a: Optional[float] = None,
        vacuum: float = 10.0,
        orthogonal: bool = False,
    ) -> "CatalystSurface":
        """
        Create an FCC crystal surface.

        Args:
            symbol: Element symbol (e.g., 'Pt', 'Au', 'Pd')
            size: Surface size (nx, ny, n_layers)
            miller_indices: Miller indices of the surface
            a: Lattice constant (if None, uses experimental value)
            vacuum: Vacuum spacing above surface (Angstrom)
            orthogonal: Whether to create orthogonal cell

        Returns:
            CatalystSurface object
        """
        if miller_indices == (1, 1, 1):
            atoms = fcc111(
                symbol,
                size=size,
                a=a,
                vacuum=vacuum,
                orthogonal=orthogonal,
            )
        elif miller_indices == (1, 0, 0):
            atoms = fcc100(
                symbol,
                size=size,
                a=a,
                vacuum=vacuum,
                orthogonal=orthogonal,
            )
        elif miller_indices == (1, 1, 0):
            atoms = fcc110(
                symbol,
                size=size,
                a=a,
                vacuum=vacuum,
                orthogonal=orthogonal,
            )
        else:
            raise ValueError(f"Unsupported Miller indices: {miller_indices}")

        return cls(atoms, n_layers=size[2])

    @classmethod
    def create_hcp_surface(
        cls,
        symbol: str,
        size: Tuple[int, int, int],
        a: Optional[float] = None,
        c: Optional[float] = None,
        vacuum: float = 10.0,
        orthogonal: bool = False,
    ) -> "CatalystSurface":
        """
        Create an HCP crystal surface (0001 facet).

        Args:
            symbol: Element symbol (e.g., 'Ru', 'Co')
            size: Surface size (nx, ny, n_layers)
            a: Lattice constant a
            c: Lattice constant c
            vacuum: Vacuum spacing above surface
            orthogonal: Whether to create orthogonal cell

        Returns:
            CatalystSurface object
        """
        atoms = hcp0001(
            symbol,
            size=size,
            a=a,
            c=c,
            vacuum=vacuum,
            orthogonal=orthogonal,
        )
        return cls(atoms, n_layers=size[2])

    def identify_surface_atoms(self, threshold: float = 0.5) -> List[int]:
        """
        Identify surface atoms based on z-coordinate.

        Args:
            threshold: Distance threshold below maximum z (Angstrom)

        Returns:
            List of indices of surface atoms
        """
        positions = self.atoms.get_positions()
        z_coords = positions[:, 2]
        z_max = z_coords.max()

        surface_indices = np.where(z_coords > z_max - threshold)[0].tolist()
        self._surface_indices = surface_indices

        return surface_indices

    def identify_bulk_atoms(self) -> List[int]:
        """
        Identify bulk (non-surface) atoms.

        Returns:
            List of indices of bulk atoms
        """
        if self._surface_indices is None:
            self.identify_surface_atoms()

        all_indices = set(range(len(self.atoms)))
        bulk_indices = list(all_indices - set(self._surface_indices))
        self._bulk_indices = bulk_indices

        return bulk_indices

    def find_adsorption_sites(
        self,
        site_types: List[str] = None,
    ) -> List[SurfaceSite]:
        """
        Find adsorption sites on the surface.

        Args:
            site_types: Types of sites to find (default: all types)

        Returns:
            List of SurfaceSite objects
        """
        if site_types is None:
            site_types = ["ontop", "bridge", "hollow"]

        if self._surface_indices is None:
            self.identify_surface_atoms()

        sites = []
        positions = self.atoms.get_positions()
        surface_positions = positions[self._surface_indices]

        # Ontop sites: directly above surface atoms
        if "ontop" in site_types:
            for i, idx in enumerate(self._surface_indices):
                pos = surface_positions[i].copy()
                sites.append(
                    SurfaceSite(
                        position=pos,
                        site_type="ontop",
                        coordinating_atoms=[idx],
                    )
                )

        # Bridge sites: midpoint between pairs of surface atoms
        if "bridge" in site_types:
            from scipy.spatial import distance_matrix

            dist_matrix = distance_matrix(surface_positions, surface_positions)

            # Find nearest neighbors (typically < 3.5 Å for metals)
            cutoff = 3.5
            for i in range(len(surface_positions)):
                for j in range(i + 1, len(surface_positions)):
                    if dist_matrix[i, j] < cutoff:
                        bridge_pos = (surface_positions[i] + surface_positions[j]) / 2
                        sites.append(
                            SurfaceSite(
                                position=bridge_pos,
                                site_type="bridge",
                                coordinating_atoms=[
                                    self._surface_indices[i],
                                    self._surface_indices[j],
                                ],
                            )
                        )

        # Hollow sites: center of triangles/squares of surface atoms
        if "hollow" in site_types or "fcc" in site_types or "hcp" in site_types:
            # Simplified: find centers of triangles
            from scipy.spatial import Delaunay

            # Project to 2D for triangulation
            xy_positions = surface_positions[:, :2]
            tri = Delaunay(xy_positions)

            for simplex in tri.simplices:
                # Get the three atoms forming the triangle
                triangle_atoms = [self._surface_indices[i] for i in simplex]
                triangle_pos = surface_positions[simplex]

                # Center of triangle
                center = triangle_pos.mean(axis=0)

                sites.append(
                    SurfaceSite(
                        position=center,
                        site_type="hollow",
                        coordinating_atoms=triangle_atoms,
                    )
                )

        return sites

    def add_adsorbate(
        self,
        adsorbate: Atoms,
        position: str = "ontop",
        site_index: int = 0,
        height: float = 2.0,
    ) -> Atoms:
        """
        Add an adsorbate to the surface.

        Args:
            adsorbate: ASE Atoms object for the adsorbate
            position: Type of adsorption site ('ontop', 'bridge', 'hollow')
            site_index: Index of the site (if multiple sites of same type)
            height: Height above the surface (Angstrom)

        Returns:
            New Atoms object with adsorbate added
        """
        # Find adsorption sites
        sites = self.find_adsorption_sites([position])

        if site_index >= len(sites):
            raise ValueError(
                f"Site index {site_index} out of range. "
                f"Found {len(sites)} {position} sites."
            )

        site = sites[site_index]

        # Position adsorbate
        ads_copy = adsorbate.copy()
        ads_center = ads_copy.get_center_of_mass()

        # Place at site with specified height
        target_position = site.position.copy()
        target_position[2] += height

        ads_copy.translate(target_position - ads_center)

        # Combine with surface
        combined = self.atoms.copy()
        combined.extend(ads_copy)

        return combined

    def constrain_bottom_layers(self, n_fixed_layers: int = 2):
        """
        Fix bottom layers of the slab.

        Args:
            n_fixed_layers: Number of bottom layers to fix
        """
        from ase.constraints import FixAtoms

        if self.n_layers is None:
            raise ValueError("Number of layers not specified")

        positions = self.atoms.get_positions()
        z_coords = positions[:, 2]

        # Sort z-coordinates to find layer boundaries
        z_sorted = np.sort(np.unique(z_coords))

        if len(z_sorted) < n_fixed_layers:
            raise ValueError(
                f"Surface has only {len(z_sorted)} distinct layers, "
                f"cannot fix {n_fixed_layers}"
            )

        # Find threshold z-coordinate
        z_threshold = z_sorted[n_fixed_layers - 1] + 0.1

        # Fix atoms below threshold
        fixed_indices = np.where(z_coords < z_threshold)[0]

        constraint = FixAtoms(indices=fixed_indices)
        self.atoms.set_constraint(constraint)

    def get_atoms(self) -> Atoms:
        """Get the underlying ASE Atoms object."""
        return self.atoms

    def copy(self) -> "CatalystSurface":
        """Create a copy of the surface."""
        return CatalystSurface(self.atoms.copy(), n_layers=self.n_layers)

    def __len__(self):
        return len(self.atoms)

    def __repr__(self):
        return f"CatalystSurface({self.atoms.get_chemical_formula()}, n_atoms={len(self.atoms)})"
