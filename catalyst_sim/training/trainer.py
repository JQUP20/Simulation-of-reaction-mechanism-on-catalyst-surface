"""
Trainer class for training PaiNN models.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Optional, Dict, Any
import numpy as np
from tqdm import tqdm
import os


class Trainer:
    """
    Trainer for PaiNN energy and force prediction models.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        loss_fn: Optional[nn.Module] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        device: str = 'cpu',
        checkpoint_dir: str = 'checkpoints',
    ):
        """
        Args:
            model: PaiNN model to train
            train_loader: Training data loader
            val_loader: Validation data loader
            loss_fn: Loss function
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            device: Device to train on
            checkpoint_dir: Directory to save checkpoints
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.checkpoint_dir = checkpoint_dir

        # Move model to device
        self.model.to(device)

        # Set up loss function
        if loss_fn is None:
            from .loss import EnergyForcesLoss
            loss_fn = EnergyForcesLoss()
        self.loss_fn = loss_fn

        # Set up optimizer
        if optimizer is None:
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        self.optimizer = optimizer

        # Scheduler
        self.scheduler = scheduler

        # Training state
        self.epoch = 0
        self.best_val_loss = float('inf')
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_energy_loss': [],
            'val_energy_loss': [],
            'train_forces_loss': [],
            'val_forces_loss': [],
        }

        # Create checkpoint directory
        os.makedirs(checkpoint_dir, exist_ok=True)

    def train_epoch(self) -> Dict[str, float]:
        """
        Train for one epoch.

        Returns:
            Dictionary with average losses
        """
        self.model.train()

        total_loss = 0.0
        total_energy_loss = 0.0
        total_forces_loss = 0.0
        n_batches = 0

        pbar = tqdm(self.train_loader, desc=f'Epoch {self.epoch}')

        for batch in pbar:
            # Move batch to device
            batch = {k: v.to(self.device) for k, v in batch.items()}

            # Forward pass
            self.optimizer.zero_grad()

            output = self.model(
                batch['z'],
                batch['positions'],
                batch['edge_index'],
                batch=batch['batch'],
            )

            # Calculate loss
            loss, loss_dict = self.loss_fn(
                pred_energy=output['energy'],
                true_energy=batch['energy'],
                pred_forces=output.get('forces'),
                true_forces=batch.get('forces'),
            )

            # Backward pass
            loss.backward()
            self.optimizer.step()

            # Accumulate losses
            total_loss += loss_dict['total_loss']
            total_energy_loss += loss_dict['energy_loss']
            if 'forces_loss' in loss_dict:
                total_forces_loss += loss_dict['forces_loss']
            n_batches += 1

            # Update progress bar
            pbar.set_postfix({
                'loss': loss_dict['total_loss'],
                'E': loss_dict['energy_loss'],
                'F': loss_dict.get('forces_loss', 0.0),
            })

        # Average losses
        avg_losses = {
            'train_loss': total_loss / n_batches,
            'train_energy_loss': total_energy_loss / n_batches,
            'train_forces_loss': total_forces_loss / n_batches,
        }

        return avg_losses

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """
        Validate on validation set.

        Returns:
            Dictionary with average losses
        """
        if self.val_loader is None:
            return {}

        self.model.eval()

        total_loss = 0.0
        total_energy_loss = 0.0
        total_forces_loss = 0.0
        n_batches = 0

        for batch in tqdm(self.val_loader, desc='Validation'):
            # Move batch to device
            batch = {k: v.to(self.device) for k, v in batch.items()}

            # Forward pass
            output = self.model(
                batch['z'],
                batch['positions'],
                batch['edge_index'],
                batch=batch['batch'],
            )

            # Calculate loss
            _, loss_dict = self.loss_fn(
                pred_energy=output['energy'],
                true_energy=batch['energy'],
                pred_forces=output.get('forces'),
                true_forces=batch.get('forces'),
            )

            # Accumulate losses
            total_loss += loss_dict['total_loss']
            total_energy_loss += loss_dict['energy_loss']
            if 'forces_loss' in loss_dict:
                total_forces_loss += loss_dict['forces_loss']
            n_batches += 1

        # Average losses
        avg_losses = {
            'val_loss': total_loss / n_batches,
            'val_energy_loss': total_energy_loss / n_batches,
            'val_forces_loss': total_forces_loss / n_batches,
        }

        return avg_losses

    def train(
        self,
        epochs: int,
        save_best: bool = True,
        save_every: int = 10,
    ):
        """
        Train for multiple epochs.

        Args:
            epochs: Number of epochs
            save_best: Save best model based on validation loss
            save_every: Save checkpoint every N epochs
        """
        for epoch in range(epochs):
            self.epoch = epoch

            # Train
            train_losses = self.train_epoch()

            # Validate
            val_losses = self.validate()

            # Update learning rate
            if self.scheduler is not None:
                self.scheduler.step()

            # Update history
            for key, value in {**train_losses, **val_losses}.items():
                if key in self.history:
                    self.history[key].append(value)

            # Print summary
            print(f"\nEpoch {epoch} Summary:")
            print(f"  Train Loss: {train_losses['train_loss']:.4f}")
            if val_losses:
                print(f"  Val Loss: {val_losses['val_loss']:.4f}")

            # Save best model
            if save_best and val_losses:
                if val_losses['val_loss'] < self.best_val_loss:
                    self.best_val_loss = val_losses['val_loss']
                    self.save_checkpoint('best_model.pt')
                    print(f"  Saved best model (val_loss={self.best_val_loss:.4f})")

            # Save periodic checkpoint
            if (epoch + 1) % save_every == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch}.pt')

        # Save final model
        self.save_checkpoint('final_model.pt')

    def save_checkpoint(self, filename: str):
        """
        Save model checkpoint.

        Args:
            filename: Checkpoint filename
        """
        checkpoint = {
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'history': self.history,
        }

        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()

        path = os.path.join(self.checkpoint_dir, filename)
        torch.save(checkpoint, path)

    def load_checkpoint(self, filename: str):
        """
        Load model checkpoint.

        Args:
            filename: Checkpoint filename
        """
        path = os.path.join(self.checkpoint_dir, filename)
        checkpoint = torch.load(path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']
        self.history = checkpoint['history']

        if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    def plot_history(self, save_path: Optional[str] = None):
        """
        Plot training history.

        Args:
            save_path: Path to save plot
        """
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(15, 5))

        # Total loss
        axes[0].plot(self.history['train_loss'], label='Train')
        if self.history['val_loss']:
            axes[0].plot(self.history['val_loss'], label='Validation')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Total Loss')
        axes[0].set_title('Total Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Energy and forces loss
        axes[1].plot(self.history['train_energy_loss'], label='Train Energy', linestyle='--')
        axes[1].plot(self.history['train_forces_loss'], label='Train Forces', linestyle='-.')
        if self.history['val_energy_loss']:
            axes[1].plot(self.history['val_energy_loss'], label='Val Energy', linestyle='--')
            axes[1].plot(self.history['val_forces_loss'], label='Val Forces', linestyle='-.')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].set_title('Energy and Forces Loss')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')

        plt.show()
