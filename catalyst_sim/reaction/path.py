"""
Reaction path representation and prediction.
"""

import numpy as np
from typing import List, Optional, Dict, Any
from ase import Atoms
from ase.calculators.calculator import Calculator
import matplotlib.pyplot as plt


class ReactionPath:
    """
    Represents a reaction path between initial and final states.
    """

    def __init__(
        self,
        images: List[Atoms],
        energies: Optional[List[float]] = None,
        forces: Optional[List[np.ndarray]] = None,
    ):
        """
        Args:
            images: List of ASE Atoms along the path
            energies: List of energies for each image
            forces: List of forces for each image
        """
        self.images = images
        self.energies = energies
        self.forces = forces

    @property
    def n_images(self) -> int:
        """Number of images in the path."""
        return len(self.images)

    def get_activation_energy(self, forward: bool = True) -> float:
        """
        Get activation energy.

        Args:
            forward: If True, return forward barrier; else reverse barrier

        Returns:
            Activation energy in eV
        """
        if self.energies is None:
            raise ValueError("Energies not available")

        E_max = max(self.energies)
        E_initial = self.energies[0]
        E_final = self.energies[-1]

        if forward:
            return E_max - E_initial
        else:
            return E_max - E_final

    def get_reaction_energy(self) -> float:
        """
        Get reaction energy (E_final - E_initial).

        Returns:
            Reaction energy in eV
        """
        if self.energies is None:
            raise ValueError("Energies not available")

        return self.energies[-1] - self.energies[0]

    def get_ts_index(self) -> int:
        """
        Get index of transition state (highest energy image).

        Returns:
            Index of TS image
        """
        if self.energies is None:
            raise ValueError("Energies not available")

        return int(np.argmax(self.energies))

    def get_ts_structure(self) -> Atoms:
        """
        Get transition state structure.

        Returns:
            ASE Atoms object at transition state
        """
        ts_idx = self.get_ts_index()
        return self.images[ts_idx]

    def plot_energy_profile(
        self,
        show: bool = True,
        save_path: Optional[str] = None,
    ):
        """
        Plot energy profile along the reaction path.

        Args:
            show: Whether to show the plot
            save_path: Path to save the plot
        """
        if self.energies is None:
            raise ValueError("Energies not available")

        fig, ax = plt.subplots(figsize=(10, 6))

        # Reaction coordinate (just image index for now)
        x = np.arange(len(self.energies))

        # Plot energy profile
        ax.plot(x, self.energies, 'o-', linewidth=2, markersize=8)

        # Mark initial, final, and TS
        ax.plot(0, self.energies[0], 'go', markersize=12, label='Initial')
        ax.plot(len(self.energies) - 1, self.energies[-1], 'ro', markersize=12, label='Final')

        ts_idx = self.get_ts_index()
        ax.plot(ts_idx, self.energies[ts_idx], 'y*', markersize=20, label='TS')

        ax.set_xlabel('Image Index', fontsize=14)
        ax.set_ylabel('Energy (eV)', fontsize=14)
        ax.set_title('Reaction Energy Profile', fontsize=16)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)

        # Add activation energy annotation
        Ea_forward = self.get_activation_energy(forward=True)
        Ea_reverse = self.get_activation_energy(forward=False)
        dE = self.get_reaction_energy()

        text = f'Ea(forward) = {Ea_forward:.2f} eV\n'
        text += f'Ea(reverse) = {Ea_reverse:.2f} eV\n'
        text += f'ΔE = {dE:.2f} eV'

        ax.text(
            0.02, 0.98, text,
            transform=ax.transAxes,
            fontsize=11,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5)
        )

        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')

        if show:
            plt.show()

        return fig, ax

    def save_trajectory(self, filename: str):
        """
        Save reaction path as trajectory file.

        Args:
            filename: Output filename (.xyz, .traj, etc.)
        """
        from ase.io import write

        write(filename, self.images)

    def __len__(self):
        return len(self.images)

    def __repr__(self):
        status = f"ReactionPath(n_images={self.n_images}"
        if self.energies is not None:
            status += f", Ea={self.get_activation_energy():.2f} eV"
        status += ")"
        return status


class ReactionPathPredictor:
    """
    Predicts reaction paths using ML model and optionally DFT refinement.
    """

    def __init__(
        self,
        calculator: Calculator,
        use_dft_refinement: bool = False,
        dft_calculator: Optional[Calculator] = None,
        refine_ts: bool = True,
        refine_endpoints: bool = False,
    ):
        """
        Args:
            calculator: Primary calculator (e.g., PaiNN)
            use_dft_refinement: Whether to refine with DFT
            dft_calculator: DFT calculator for refinement
            refine_ts: Whether to refine transition state with DFT
            refine_endpoints: Whether to refine endpoints with DFT
        """
        self.calculator = calculator
        self.use_dft_refinement = use_dft_refinement
        self.dft_calculator = dft_calculator
        self.refine_ts = refine_ts
        self.refine_endpoints = refine_endpoints

        if use_dft_refinement and dft_calculator is None:
            raise ValueError("DFT calculator required for refinement")

    def predict_path(
        self,
        initial_state: Atoms,
        final_state: Atoms,
        n_images: int = 10,
        method: str = "neb",
        fmax: float = 0.05,
        steps: int = 200,
        **kwargs,
    ) -> ReactionPath:
        """
        Predict reaction path between initial and final states.

        Args:
            initial_state: Initial structure
            final_state: Final structure
            n_images: Number of images along path
            method: Path finding method ('neb', 'string', 'linear')
            fmax: Force convergence criterion
            steps: Maximum optimization steps
            **kwargs: Additional arguments for the method

        Returns:
            ReactionPath object
        """
        if method == "neb":
            from .neb import NEB
            from .interpolate import LinearInterpolator

            # Create interpolated images
            interpolator = LinearInterpolator()
            images = interpolator.interpolate(
                initial_state,
                final_state,
                n_images=n_images,
            )

            # Set calculator
            for image in images:
                image.calc = self.calculator

            # Run NEB
            neb = NEB(
                images,
                k=kwargs.get('spring_constant', 0.1),
                climb=kwargs.get('climb', True),
            )

            from ase.optimize import BFGS
            optimizer = BFGS(neb, trajectory=kwargs.get('trajectory'))
            optimizer.run(fmax=fmax, steps=steps)

            # Extract energies
            energies = [image.get_potential_energy() for image in images]

            # DFT refinement
            if self.use_dft_refinement:
                energies = self._refine_with_dft(images, energies)

            return ReactionPath(images, energies)

        elif method == "linear":
            from .interpolate import LinearInterpolator

            interpolator = LinearInterpolator()
            images = interpolator.interpolate(
                initial_state,
                final_state,
                n_images=n_images,
            )

            # Calculate energies
            energies = []
            for image in images:
                image.calc = self.calculator
                energies.append(image.get_potential_energy())

            return ReactionPath(images, energies)

        else:
            raise ValueError(f"Unknown method: {method}")

    def _refine_with_dft(
        self,
        images: List[Atoms],
        ml_energies: List[float],
    ) -> List[float]:
        """
        Refine energies with DFT calculations.

        Args:
            images: List of structures
            ml_energies: ML-predicted energies

        Returns:
            Refined energies
        """
        refined_energies = ml_energies.copy()

        indices_to_refine = []

        if self.refine_endpoints:
            indices_to_refine.extend([0, len(images) - 1])

        if self.refine_ts:
            # Find transition state (max energy)
            ts_idx = int(np.argmax(ml_energies))
            indices_to_refine.append(ts_idx)

        # Remove duplicates
        indices_to_refine = list(set(indices_to_refine))

        # Refine selected images with DFT
        for idx in indices_to_refine:
            print(f"Refining image {idx} with DFT...")
            images[idx].calc = self.dft_calculator
            dft_energy = images[idx].get_potential_energy()
            refined_energies[idx] = dft_energy

        return refined_energies

    def find_transition_state(
        self,
        initial_guess: Atoms,
        method: str = "dimer",
        fmax: float = 0.05,
        steps: int = 200,
    ) -> Atoms:
        """
        Find transition state starting from initial guess.

        Args:
            initial_guess: Initial TS guess structure
            method: TS search method ('dimer', 'qst')
            fmax: Force convergence
            steps: Maximum steps

        Returns:
            Optimized TS structure
        """
        if method == "dimer":
            from ase.dimer import DimerControl, MinModeAtoms, MinModeTranslate

            initial_guess.calc = self.calculator

            # Set up dimer method
            d_control = DimerControl(initial_eigenmode_method='displacement')
            d_atoms = MinModeAtoms(initial_guess, d_control)

            optimizer = MinModeTranslate(d_atoms)
            optimizer.run(fmax=fmax, steps=steps)

            # Refine with DFT if requested
            if self.use_dft_refinement and self.refine_ts:
                d_atoms.calc = self.dft_calculator
                optimizer = MinModeTranslate(d_atoms)
                optimizer.run(fmax=fmax, steps=steps // 2)

            return initial_guess

        else:
            raise ValueError(f"Unknown method: {method}")
