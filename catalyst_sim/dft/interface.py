"""
DFT interface modules for various quantum chemistry packages.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator


class DFTInterface(ABC):
    """
    Abstract base class for DFT interfaces.

    Provides a common interface for different DFT packages.
    """

    @abstractmethod
    def setup_calculator(self, **kwargs) -> Calculator:
        """
        Set up and return a DFT calculator.

        Returns:
            ASE Calculator object
        """
        pass

    @abstractmethod
    def calculate_energy(self, atoms: Atoms) -> float:
        """
        Calculate total energy.

        Args:
            atoms: ASE Atoms object

        Returns:
            Total energy in eV
        """
        pass

    @abstractmethod
    def calculate_forces(self, atoms: Atoms) -> np.ndarray:
        """
        Calculate forces on atoms.

        Args:
            atoms: ASE Atoms object

        Returns:
            Forces array of shape (n_atoms, 3) in eV/Å
        """
        pass

    def calculate_energy_and_forces(
        self,
        atoms: Atoms,
    ) -> tuple[float, np.ndarray]:
        """
        Calculate both energy and forces.

        Args:
            atoms: ASE Atoms object

        Returns:
            Tuple of (energy, forces)
        """
        energy = self.calculate_energy(atoms)
        forces = self.calculate_forces(atoms)
        return energy, forces


class ASEInterface(DFTInterface):
    """
    Generic interface for any ASE-compatible calculator.
    """

    def __init__(self, calculator: Calculator):
        """
        Args:
            calculator: Any ASE calculator instance
        """
        self.calculator = calculator

    def setup_calculator(self, **kwargs) -> Calculator:
        """Return the stored calculator."""
        return self.calculator

    def calculate_energy(self, atoms: Atoms) -> float:
        """Calculate total energy using ASE calculator."""
        atoms.calc = self.calculator
        energy = atoms.get_potential_energy()
        return energy

    def calculate_forces(self, atoms: Atoms) -> np.ndarray:
        """Calculate forces using ASE calculator."""
        atoms.calc = self.calculator
        forces = atoms.get_forces()
        return forces


class GPAWInterface(DFTInterface):
    """
    Interface for GPAW DFT calculator.

    GPAW is a density-functional theory (DFT) Python code based on the
    projector-augmented wave (PAW) method.
    """

    def __init__(
        self,
        mode: str = "lcao",
        xc: str = "PBE",
        basis: str = "dzp",
        kpts: tuple = (1, 1, 1),
        convergence: Optional[Dict[str, float]] = None,
        **kwargs,
    ):
        """
        Args:
            mode: Calculation mode ('lcao', 'fd', 'pw')
            xc: Exchange-correlation functional
            basis: Basis set (for LCAO mode)
            kpts: k-point sampling
            convergence: Convergence criteria
            **kwargs: Additional GPAW parameters
        """
        self.mode = mode
        self.xc = xc
        self.basis = basis
        self.kpts = kpts
        self.convergence = convergence or {"energy": 0.0005}
        self.kwargs = kwargs
        self.calculator = None

    def setup_calculator(self, **override_kwargs) -> Calculator:
        """
        Set up GPAW calculator.

        Args:
            **override_kwargs: Override default parameters

        Returns:
            GPAW calculator instance
        """
        try:
            from gpaw import GPAW
        except ImportError:
            raise ImportError(
                "GPAW is not installed. Install with: pip install gpaw"
            )

        # Merge kwargs
        params = {
            "mode": self.mode,
            "xc": self.xc,
            "kpts": self.kpts,
            "convergence": self.convergence,
            **self.kwargs,
            **override_kwargs,
        }

        # Add basis for LCAO mode
        if self.mode == "lcao":
            params["basis"] = self.basis

        self.calculator = GPAW(**params)
        return self.calculator

    def calculate_energy(self, atoms: Atoms) -> float:
        """Calculate total energy using GPAW."""
        if self.calculator is None:
            self.setup_calculator()

        atoms.calc = self.calculator
        energy = atoms.get_potential_energy()
        return energy

    def calculate_forces(self, atoms: Atoms) -> np.ndarray:
        """Calculate forces using GPAW."""
        if self.calculator is None:
            self.setup_calculator()

        atoms.calc = self.calculator
        forces = atoms.get_forces()
        return forces


class DFTDataGenerator:
    """
    Generate DFT training data for machine learning models.

    Automates the process of generating DFT calculations on
    catalyst surfaces for training PaiNN models.
    """

    def __init__(
        self,
        dft_interface: DFTInterface,
        output_file: str = "dft_data.db",
    ):
        """
        Args:
            dft_interface: DFT interface to use for calculations
            output_file: Output database file
        """
        self.dft_interface = dft_interface
        self.output_file = output_file

    def generate_single_point(self, atoms: Atoms) -> Dict[str, Any]:
        """
        Generate single-point energy and forces for given structure.

        Args:
            atoms: ASE Atoms object

        Returns:
            Dictionary with energy and forces
        """
        energy, forces = self.dft_interface.calculate_energy_and_forces(atoms)

        return {
            "atoms": atoms,
            "energy": energy,
            "forces": forces,
        }

    def generate_from_trajectory(
        self,
        trajectory: list[Atoms],
        save_to_db: bool = True,
    ) -> list[Dict[str, Any]]:
        """
        Generate DFT data for a trajectory of structures.

        Args:
            trajectory: List of ASE Atoms objects
            save_to_db: Whether to save results to database

        Returns:
            List of dictionaries with DFT results
        """
        from ase.db import connect

        results = []

        if save_to_db:
            db = connect(self.output_file)

        for i, atoms in enumerate(trajectory):
            print(f"Calculating structure {i+1}/{len(trajectory)}...")

            result = self.generate_single_point(atoms)
            results.append(result)

            if save_to_db:
                db.write(
                    atoms,
                    data={
                        "energy": result["energy"],
                        "forces": result["forces"].tolist(),
                    },
                )

        return results

    def generate_adsorbate_configurations(
        self,
        surface: Atoms,
        adsorbate: Atoms,
        n_configs: int = 10,
        height_range: tuple[float, float] = (1.5, 3.0),
    ) -> list[Dict[str, Any]]:
        """
        Generate DFT data for multiple adsorbate configurations.

        Args:
            surface: Catalyst surface
            adsorbate: Adsorbate molecule
            n_configs: Number of configurations to generate
            height_range: Range of adsorbate heights to sample

        Returns:
            List of DFT results
        """
        from ..surface import CatalystSurface

        results = []

        for i in range(n_configs):
            # Random height
            height = np.random.uniform(*height_range)

            # Random lateral position
            cell = surface.get_cell()
            x = np.random.uniform(0, cell[0, 0])
            y = np.random.uniform(0, cell[1, 1])

            # Create configuration
            config = surface.copy()
            ads_copy = adsorbate.copy()
            ads_copy.translate([x, y, height])
            config.extend(ads_copy)

            # Calculate DFT
            print(f"Configuration {i+1}/{n_configs}...")
            result = self.generate_single_point(config)
            results.append(result)

        return results
