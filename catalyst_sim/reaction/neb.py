"""
Nudged Elastic Band (NEB) method for reaction path finding.
"""

import numpy as np
from typing import List, Optional
from ase import Atoms
from ase.calculators.calculator import Calculator


class NEB:
    """
    Nudged Elastic Band method for finding minimum energy paths.

    Standard NEB implementation with optional climbing image.
    """

    def __init__(
        self,
        images: List[Atoms],
        k: float = 0.1,
        climb: bool = False,
        parallel: bool = False,
        remove_rotation_and_translation: bool = True,
    ):
        """
        Args:
            images: List of ASE Atoms (initial, intermediates, final)
            k: Spring constant for elastic band (eV/Å²)
            climb: Use climbing image NEB
            parallel: Enable parallel force calculations
            remove_rotation_and_translation: Remove global rotation/translation
        """
        self.images = images
        self.k = k
        self.climb = climb
        self.parallel = parallel
        self.remove_rotation_and_translation = remove_rotation_and_translation
        self.neb_forces = None

    def get_forces(self) -> np.ndarray:
        """
        Calculate NEB forces for all images.

        Returns:
            Array of forces for all movable images
        """
        n_images = len(self.images)

        # Calculate energies and forces
        energies = []
        real_forces = []

        for image in self.images:
            energy = image.get_potential_energy()
            forces = image.get_forces()
            energies.append(energy)
            real_forces.append(forces)

        # Find tangent vectors
        tangents = self._get_tangents(energies)

        # Calculate NEB forces
        neb_forces = []

        for i in range(1, n_images - 1):  # Skip endpoints
            # Parallel component of real force
            f_real = real_forces[i]
            tangent = tangents[i - 1]

            # Remove parallel component
            f_perp = f_real - np.dot(f_real.ravel(), tangent.ravel()) * tangent

            # Spring force (parallel only)
            pos_prev = self.images[i - 1].get_positions()
            pos_curr = self.images[i].get_positions()
            pos_next = self.images[i + 1].get_positions()

            f_spring_parallel = self.k * (
                np.linalg.norm(pos_next - pos_curr) -
                np.linalg.norm(pos_curr - pos_prev)
            ) * tangent

            # Total NEB force
            f_neb = f_perp + f_spring_parallel

            # Climbing image: invert parallel component
            if self.climb and i == self._get_climbing_image_index(energies):
                f_parallel = np.dot(f_real.ravel(), tangent.ravel()) * tangent
                f_neb = f_real - 2 * f_parallel

            neb_forces.append(f_neb)

        self.neb_forces = neb_forces
        return np.array(neb_forces)

    def _get_tangents(self, energies: List[float]) -> List[np.ndarray]:
        """
        Calculate tangent vectors along the path.

        Args:
            energies: List of energies for each image

        Returns:
            List of normalized tangent vectors
        """
        n_images = len(self.images)
        tangents = []

        for i in range(1, n_images - 1):
            pos_prev = self.images[i - 1].get_positions()
            pos_curr = self.images[i].get_positions()
            pos_next = self.images[i + 1].get_positions()

            # Improved tangent estimate (Henkelman & Jónsson, 2000)
            if energies[i + 1] > energies[i] > energies[i - 1]:
                tangent = pos_next - pos_curr
            elif energies[i + 1] < energies[i] < energies[i - 1]:
                tangent = pos_curr - pos_prev
            else:
                # At extremum: weighted average
                dE_max = max(abs(energies[i + 1] - energies[i]),
                           abs(energies[i - 1] - energies[i]))
                dE_min = min(abs(energies[i + 1] - energies[i]),
                           abs(energies[i - 1] - energies[i]))

                if energies[i + 1] > energies[i - 1]:
                    tangent = (pos_next - pos_curr) * dE_max + \
                             (pos_curr - pos_prev) * dE_min
                else:
                    tangent = (pos_next - pos_curr) * dE_min + \
                             (pos_curr - pos_prev) * dE_max

            # Normalize
            tangent = tangent / np.linalg.norm(tangent)
            tangents.append(tangent)

        return tangents

    def _get_climbing_image_index(self, energies: List[float]) -> int:
        """
        Get index of the image with highest energy (for climbing).

        Args:
            energies: List of energies

        Returns:
            Index of highest energy image
        """
        # Find max among movable images (exclude endpoints)
        movable_energies = energies[1:-1]
        max_idx = np.argmax(movable_energies)
        return max_idx + 1  # Adjust for skipped first image

    def get_positions(self) -> np.ndarray:
        """
        Get positions of all images as flat array.

        Returns:
            Flat array of all positions
        """
        positions = []
        for image in self.images[1:-1]:  # Skip endpoints
            positions.append(image.get_positions())
        return np.array(positions)

    def set_positions(self, positions: np.ndarray):
        """
        Set positions of all images from flat array.

        Args:
            positions: Flat array of positions
        """
        n_images = len(self.images) - 2  # Movable images
        n_atoms = len(self.images[0])

        positions = positions.reshape(n_images, n_atoms, 3)

        for i, pos in enumerate(positions):
            self.images[i + 1].set_positions(pos)


class MLNEB(NEB):
    """
    Machine Learning accelerated NEB.

    Uses ML model for quick evaluations and selective DFT refinement.
    """

    def __init__(
        self,
        images: List[Atoms],
        ml_calculator: Calculator,
        dft_calculator: Optional[Calculator] = None,
        k: float = 0.1,
        climb: bool = False,
        use_dft_every_n_steps: int = 10,
        dft_force_threshold: float = 0.1,
    ):
        """
        Args:
            images: List of ASE Atoms
            ml_calculator: ML calculator (e.g., PaiNN)
            dft_calculator: DFT calculator for refinement
            k: Spring constant
            climb: Use climbing image
            use_dft_every_n_steps: Frequency of DFT refinement
            dft_force_threshold: Use DFT when forces below this threshold
        """
        super().__init__(images, k=k, climb=climb)

        self.ml_calculator = ml_calculator
        self.dft_calculator = dft_calculator
        self.use_dft_every_n_steps = use_dft_every_n_steps
        self.dft_force_threshold = dft_force_threshold

        self.step_count = 0
        self.dft_call_count = 0

        # Set ML calculator initially
        for image in self.images:
            image.calc = self.ml_calculator

    def get_forces(self) -> np.ndarray:
        """
        Calculate forces with adaptive ML-DFT switching.

        Returns:
            Array of NEB forces
        """
        self.step_count += 1

        # Decide whether to use DFT
        use_dft = False

        if self.dft_calculator is not None:
            # Periodic DFT refinement
            if self.step_count % self.use_dft_every_n_steps == 0:
                use_dft = True

            # Or when forces are small (near convergence)
            if self.neb_forces is not None:
                max_force = np.abs(self.neb_forces).max()
                if max_force < self.dft_force_threshold:
                    use_dft = True

        if use_dft:
            # Switch to DFT for critical images
            energies = []
            for image in self.images:
                energies.append(image.get_potential_energy())

            # Find TS image
            ts_idx = self._get_climbing_image_index(energies)

            # Refine TS and neighbors with DFT
            for idx in [ts_idx - 1, ts_idx, ts_idx + 1]:
                if 0 < idx < len(self.images) - 1:
                    self.images[idx].calc = self.dft_calculator
                    self.dft_call_count += 1

            print(f"Step {self.step_count}: Using DFT for images near TS")

        # Calculate NEB forces
        forces = super().get_forces()

        # Switch back to ML
        if use_dft:
            for image in self.images:
                image.calc = self.ml_calculator

        return forces

    def get_statistics(self) -> dict:
        """
        Get statistics about ML vs DFT usage.

        Returns:
            Dictionary with statistics
        """
        return {
            "total_steps": self.step_count,
            "dft_calls": self.dft_call_count,
            "ml_calls": self.step_count * len(self.images) - self.dft_call_count,
        }
