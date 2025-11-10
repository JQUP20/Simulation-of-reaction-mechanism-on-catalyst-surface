"""
ASE Calculator interfaces for PaiNN and hybrid ML-DFT calculations.
"""

import torch
import numpy as np
from typing import Optional, Dict, Any
from ase.calculators.calculator import Calculator, all_changes
from ..models import PaiNN
from ..utils.graph import atoms_to_graph


class PaiNNCalculator(Calculator):
    """
    ASE Calculator interface for PaiNN model.

    Allows using a trained PaiNN model as an ASE calculator
    for energy and force predictions.
    """

    implemented_properties = ["energy", "forces"]

    def __init__(
        self,
        model: PaiNN,
        device: str = "cpu",
        **kwargs,
    ):
        """
        Args:
            model: Trained PaiNN model
            device: Device to run calculations on ('cpu' or 'cuda')
            **kwargs: Additional arguments for Calculator base class
        """
        super().__init__(**kwargs)
        self.model = model
        self.device = device
        self.model.to(device)
        self.model.eval()

    def calculate(
        self,
        atoms=None,
        properties=["energy", "forces"],
        system_changes=all_changes,
    ):
        """
        Calculate energy and forces for given atoms object.

        Args:
            atoms: ASE Atoms object
            properties: List of properties to calculate
            system_changes: List of changes since last calculation
        """
        Calculator.calculate(self, atoms, properties, system_changes)

        # Convert atoms to graph representation
        z, positions, edge_index = atoms_to_graph(
            atoms,
            cutoff=self.model.cutoff,
        )

        # Move to device
        z = torch.tensor(z, dtype=torch.long, device=self.device)
        positions = torch.tensor(positions, dtype=torch.float32, device=self.device)
        edge_index = torch.tensor(edge_index, dtype=torch.long, device=self.device)

        # Forward pass
        with torch.no_grad():
            output = self.model(z, positions, edge_index)

        # Extract results
        if "energy" in properties:
            energy = output["energy"].item()
            self.results["energy"] = energy

        if "forces" in properties and "forces" in output:
            forces = output["forces"].cpu().numpy()
            self.results["forces"] = forces


class HybridCalculator(Calculator):
    """
    Hybrid ML-DFT calculator that combines PaiNN predictions with DFT refinement.

    Uses PaiNN for fast initial predictions and switches to DFT for
    accurate calculations when needed (e.g., at critical points).
    """

    implemented_properties = ["energy", "forces"]

    def __init__(
        self,
        ml_calculator: PaiNNCalculator,
        dft_calculator: Calculator,
        threshold: float = 0.1,
        use_dft_probability: float = 0.0,
        **kwargs,
    ):
        """
        Args:
            ml_calculator: PaiNN calculator for fast predictions
            dft_calculator: DFT calculator for accurate refinement
            threshold: Energy threshold for switching to DFT (not yet implemented)
            use_dft_probability: Probability of using DFT for random sampling
            **kwargs: Additional arguments for Calculator base class
        """
        super().__init__(**kwargs)
        self.ml_calculator = ml_calculator
        self.dft_calculator = dft_calculator
        self.threshold = threshold
        self.use_dft_probability = use_dft_probability
        self.call_count = 0
        self.dft_call_count = 0

    def calculate(
        self,
        atoms=None,
        properties=["energy", "forces"],
        system_changes=all_changes,
    ):
        """
        Calculate energy and forces using hybrid ML-DFT approach.

        Args:
            atoms: ASE Atoms object
            properties: List of properties to calculate
            system_changes: List of changes since last calculation
        """
        Calculator.calculate(self, atoms, properties, system_changes)
        self.call_count += 1

        # Decide whether to use DFT
        use_dft = np.random.random() < self.use_dft_probability

        if use_dft:
            # Use DFT calculator
            self.dft_calculator.calculate(atoms, properties, system_changes)
            self.results = self.dft_calculator.results.copy()
            self.dft_call_count += 1
        else:
            # Use ML calculator
            self.ml_calculator.calculate(atoms, properties, system_changes)
            self.results = self.ml_calculator.results.copy()

    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about calculator usage."""
        return {
            "total_calls": self.call_count,
            "dft_calls": self.dft_call_count,
            "ml_calls": self.call_count - self.dft_call_count,
            "dft_fraction": self.dft_call_count / max(self.call_count, 1),
        }

    def reset_statistics(self):
        """Reset usage statistics."""
        self.call_count = 0
        self.dft_call_count = 0


class EnsembleCalculator(Calculator):
    """
    Ensemble calculator that averages predictions from multiple models.

    Useful for uncertainty estimation and improved accuracy.
    """

    implemented_properties = ["energy", "forces"]

    def __init__(
        self,
        calculators: list[Calculator],
        weights: Optional[list[float]] = None,
        **kwargs,
    ):
        """
        Args:
            calculators: List of calculators to ensemble
            weights: Optional weights for each calculator (default: equal weights)
            **kwargs: Additional arguments for Calculator base class
        """
        super().__init__(**kwargs)
        self.calculators = calculators

        if weights is None:
            weights = [1.0 / len(calculators)] * len(calculators)
        self.weights = np.array(weights)
        self.weights = self.weights / self.weights.sum()

    def calculate(
        self,
        atoms=None,
        properties=["energy", "forces"],
        system_changes=all_changes,
    ):
        """
        Calculate energy and forces by averaging over ensemble.

        Args:
            atoms: ASE Atoms object
            properties: List of properties to calculate
            system_changes: List of changes since last calculation
        """
        Calculator.calculate(self, atoms, properties, system_changes)

        # Collect predictions from all calculators
        energies = []
        forces_list = []

        for calc in self.calculators:
            calc.calculate(atoms, properties, system_changes)

            if "energy" in properties:
                energies.append(calc.results["energy"])

            if "forces" in properties:
                forces_list.append(calc.results["forces"])

        # Weighted average
        if "energy" in properties:
            self.results["energy"] = np.average(energies, weights=self.weights)
            # Also store uncertainty (standard deviation)
            self.results["energy_std"] = np.std(energies)

        if "forces" in properties:
            forces_array = np.array(forces_list)  # (n_models, n_atoms, 3)
            self.results["forces"] = np.average(
                forces_array,
                axis=0,
                weights=self.weights,
            )
            # Also store uncertainty
            self.results["forces_std"] = np.std(forces_array, axis=0)
