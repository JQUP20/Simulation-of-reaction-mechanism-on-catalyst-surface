"""
Loss functions for training energy and force prediction models.
"""

import torch
import torch.nn as nn


class EnergyForcesLoss(nn.Module):
    """
    Combined loss for energy and force predictions.

    L = w_energy * L_energy + w_forces * L_forces
    """

    def __init__(
        self,
        energy_weight: float = 1.0,
        forces_weight: float = 100.0,
        energy_loss: str = 'mse',
        forces_loss: str = 'mse',
    ):
        """
        Args:
            energy_weight: Weight for energy loss
            forces_weight: Weight for forces loss
            energy_loss: Energy loss type ('mse', 'mae')
            forces_loss: Forces loss type ('mse', 'mae')
        """
        super().__init__()
        self.energy_weight = energy_weight
        self.forces_weight = forces_weight

        # Loss functions
        if energy_loss == 'mse':
            self.energy_loss_fn = nn.MSELoss()
        elif energy_loss == 'mae':
            self.energy_loss_fn = nn.L1Loss()
        else:
            raise ValueError(f"Unknown energy loss: {energy_loss}")

        if forces_loss == 'mse':
            self.forces_loss_fn = nn.MSELoss()
        elif forces_loss == 'mae':
            self.forces_loss_fn = nn.L1Loss()
        else:
            raise ValueError(f"Unknown forces loss: {forces_loss}")

    def forward(
        self,
        pred_energy: torch.Tensor,
        true_energy: torch.Tensor,
        pred_forces: torch.Tensor = None,
        true_forces: torch.Tensor = None,
    ) -> tuple[torch.Tensor, dict]:
        """
        Calculate combined loss.

        Args:
            pred_energy: Predicted energies (batch_size,)
            true_energy: True energies (batch_size,)
            pred_forces: Predicted forces (n_atoms, 3)
            true_forces: True forces (n_atoms, 3)

        Returns:
            Tuple of (total_loss, loss_dict)
        """
        # Energy loss
        energy_loss = self.energy_loss_fn(pred_energy, true_energy)
        total_loss = self.energy_weight * energy_loss

        loss_dict = {
            'energy_loss': energy_loss.item(),
        }

        # Forces loss
        if pred_forces is not None and true_forces is not None:
            forces_loss = self.forces_loss_fn(pred_forces, true_forces)
            total_loss = total_loss + self.forces_weight * forces_loss
            loss_dict['forces_loss'] = forces_loss.item()

        loss_dict['total_loss'] = total_loss.item()

        return total_loss, loss_dict


class HuberEnergyForcesLoss(nn.Module):
    """
    Huber loss for robust training with outliers.
    """

    def __init__(
        self,
        energy_weight: float = 1.0,
        forces_weight: float = 100.0,
        delta: float = 1.0,
    ):
        """
        Args:
            energy_weight: Weight for energy loss
            forces_weight: Weight for forces loss
            delta: Huber loss delta parameter
        """
        super().__init__()
        self.energy_weight = energy_weight
        self.forces_weight = forces_weight
        self.delta = delta

        self.huber = nn.HuberLoss(delta=delta)

    def forward(
        self,
        pred_energy: torch.Tensor,
        true_energy: torch.Tensor,
        pred_forces: torch.Tensor = None,
        true_forces: torch.Tensor = None,
    ) -> tuple[torch.Tensor, dict]:
        """Calculate Huber loss."""
        energy_loss = self.huber(pred_energy, true_energy)
        total_loss = self.energy_weight * energy_loss

        loss_dict = {'energy_loss': energy_loss.item()}

        if pred_forces is not None and true_forces is not None:
            forces_loss = self.huber(pred_forces, true_forces)
            total_loss = total_loss + self.forces_weight * forces_loss
            loss_dict['forces_loss'] = forces_loss.item()

        loss_dict['total_loss'] = total_loss.item()

        return total_loss, loss_dict
