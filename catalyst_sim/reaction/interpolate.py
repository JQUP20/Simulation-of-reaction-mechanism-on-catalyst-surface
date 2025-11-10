"""
Interpolation methods for creating initial reaction paths.
"""

import numpy as np
from typing import List
from ase import Atoms
from scipy.interpolate import interp1d


class LinearInterpolator:
    """
    Simple linear interpolation between initial and final structures.
    """

    def interpolate(
        self,
        initial: Atoms,
        final: Atoms,
        n_images: int = 10,
    ) -> List[Atoms]:
        """
        Create linearly interpolated images.

        Args:
            initial: Initial structure
            final: Final structure
            n_images: Total number of images (including endpoints)

        Returns:
            List of interpolated Atoms objects
        """
        if len(initial) != len(final):
            raise ValueError("Initial and final structures must have same number of atoms")

        images = []

        pos_initial = initial.get_positions()
        pos_final = final.get_positions()

        for i in range(n_images):
            # Interpolation parameter
            t = i / (n_images - 1)

            # Linearly interpolate positions
            pos = pos_initial * (1 - t) + pos_final * t

            # Create new atoms object
            image = initial.copy()
            image.set_positions(pos)
            images.append(image)

        return images


class IDPPInterpolator:
    """
    Image-Dependent Pair Potential (IDPP) interpolation.

    More sophisticated interpolation that preserves local geometry better
    than linear interpolation.

    Reference: Smidstrup et al., J. Chem. Phys. 140, 214106 (2014)
    """

    def __init__(
        self,
        fmax: float = 0.1,
        steps: int = 100,
        mic: bool = True,
    ):
        """
        Args:
            fmax: Force convergence criterion
            steps: Maximum optimization steps
            mic: Use minimum image convention
        """
        self.fmax = fmax
        self.steps = steps
        self.mic = mic

    def interpolate(
        self,
        initial: Atoms,
        final: Atoms,
        n_images: int = 10,
    ) -> List[Atoms]:
        """
        Create IDPP interpolated images.

        Args:
            initial: Initial structure
            final: Final structure
            n_images: Total number of images

        Returns:
            List of interpolated Atoms objects
        """
        # Start with linear interpolation
        linear_interp = LinearInterpolator()
        images = linear_interp.interpolate(initial, final, n_images)

        # Calculate target distances from endpoints
        d_initial = self._get_all_distances(initial)
        d_final = self._get_all_distances(final)

        # Optimize intermediate images with IDPP
        for i in range(1, n_images - 1):
            # Interpolation parameter
            t = i / (n_images - 1)

            # Target distances: linear interpolation in distance space
            d_target = d_initial * (1 - t) + d_final * t

            # Optimize to match target distances
            images[i] = self._optimize_to_distances(
                images[i],
                d_target,
            )

        return images

    def _get_all_distances(self, atoms: Atoms) -> np.ndarray:
        """
        Calculate all pairwise distances.

        Args:
            atoms: Atoms object

        Returns:
            Distance matrix (n_atoms, n_atoms)
        """
        from ase.geometry import get_distances

        n_atoms = len(atoms)
        distances = np.zeros((n_atoms, n_atoms))

        positions = atoms.get_positions()

        for i in range(n_atoms):
            for j in range(i + 1, n_atoms):
                if self.mic:
                    dist = atoms.get_distance(i, j, mic=True)
                else:
                    dist = np.linalg.norm(positions[i] - positions[j])

                distances[i, j] = dist
                distances[j, i] = dist

        return distances

    def _optimize_to_distances(
        self,
        atoms: Atoms,
        target_distances: np.ndarray,
    ) -> Atoms:
        """
        Optimize structure to match target distances.

        Args:
            atoms: Initial structure
            target_distances: Target distance matrix

        Returns:
            Optimized structure
        """
        from scipy.optimize import minimize

        def objective(positions_flat):
            """IDPP objective function."""
            positions = positions_flat.reshape(-1, 3)

            # Current distances
            n_atoms = len(positions)
            current_dist = np.zeros((n_atoms, n_atoms))

            for i in range(n_atoms):
                for j in range(i + 1, n_atoms):
                    d = np.linalg.norm(positions[i] - positions[j])
                    current_dist[i, j] = d
                    current_dist[j, i] = d

            # IDPP potential: weighted sum of squared distance differences
            # Weight by inverse distance to emphasize close pairs
            weights = 1.0 / (target_distances + 1e-8)
            weights = weights - np.diag(np.diag(weights))  # Zero diagonal

            error = np.sum(weights * (current_dist - target_distances) ** 2)

            return error

        # Optimize
        pos_initial = atoms.get_positions().flatten()

        result = minimize(
            objective,
            pos_initial,
            method='L-BFGS-B',
            options={'maxiter': self.steps, 'ftol': self.fmax},
        )

        # Update positions
        optimized_atoms = atoms.copy()
        optimized_atoms.set_positions(result.x.reshape(-1, 3))

        return optimized_atoms


class SplineInterpolator:
    """
    Spline interpolation for smooth paths.
    """

    def __init__(self, kind: str = 'cubic'):
        """
        Args:
            kind: Interpolation kind ('linear', 'quadratic', 'cubic')
        """
        self.kind = kind

    def interpolate(
        self,
        images: List[Atoms],
        n_images: int = 20,
    ) -> List[Atoms]:
        """
        Create spline interpolation through given images.

        Args:
            images: Key images to interpolate through
            n_images: Number of output images

        Returns:
            Spline-interpolated images
        """
        n_input = len(images)
        n_atoms = len(images[0])

        # Input parameter (0 to 1)
        t_input = np.linspace(0, 1, n_input)

        # Output parameter
        t_output = np.linspace(0, 1, n_images)

        # Get positions
        positions_input = np.array([img.get_positions() for img in images])
        # Shape: (n_input, n_atoms, 3)

        # Interpolate each coordinate
        interpolated_positions = np.zeros((n_images, n_atoms, 3))

        for atom_idx in range(n_atoms):
            for coord_idx in range(3):
                # Extract coordinate time series
                y = positions_input[:, atom_idx, coord_idx]

                # Create spline
                f = interp1d(t_input, y, kind=self.kind)

                # Interpolate
                interpolated_positions[:, atom_idx, coord_idx] = f(t_output)

        # Create output images
        output_images = []
        for i in range(n_images):
            image = images[0].copy()
            image.set_positions(interpolated_positions[i])
            output_images.append(image)

        return output_images
