"""
Plotting utilities for visualizing structures and results.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from typing import Optional, List
from ase import Atoms


def plot_structure(
    atoms: Atoms,
    rotation: str = '10x,10y,0z',
    show_unit_cell: bool = True,
    show_axes: bool = True,
    save_path: Optional[str] = None,
):
    """
    Plot atomic structure.

    Args:
        atoms: ASE Atoms object
        rotation: Rotation angles
        show_unit_cell: Show unit cell box
        show_axes: Show coordinate axes
        save_path: Path to save figure
    """
    from ase.visualize.plot import plot_atoms

    fig, ax = plt.subplots(figsize=(10, 8))

    plot_atoms(
        atoms,
        ax=ax,
        rotation=rotation,
        show_unit_cell=show_unit_cell if atoms.pbc.any() else False,
    )

    if not show_axes:
        ax.axis('off')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()


def plot_energy_profile(
    energies: List[float],
    labels: Optional[List[str]] = None,
    highlight_ts: bool = True,
    save_path: Optional[str] = None,
):
    """
    Plot energy profile along reaction coordinate.

    Args:
        energies: List of energies
        labels: Labels for each point
        highlight_ts: Highlight transition state
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(energies))

    # Plot profile
    ax.plot(x, energies, 'o-', linewidth=2, markersize=8, color='steelblue')

    # Highlight transition state
    if highlight_ts:
        ts_idx = np.argmax(energies)
        ax.plot(ts_idx, energies[ts_idx], '*', markersize=20, color='gold',
                label='Transition State')

    # Mark endpoints
    ax.plot(0, energies[0], 'go', markersize=12, label='Initial')
    ax.plot(len(energies)-1, energies[-1], 'ro', markersize=12, label='Final')

    # Labels
    if labels:
        for i, label in enumerate(labels):
            ax.text(i, energies[i] + 0.05, label, ha='center', fontsize=9)

    # Formatting
    ax.set_xlabel('Reaction Coordinate', fontsize=14)
    ax.set_ylabel('Energy (eV)', fontsize=14)
    ax.set_title('Energy Profile', fontsize=16)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)

    # Add energy differences
    E_initial = energies[0]
    E_final = energies[-1]
    E_ts = max(energies)

    text = f'Ea (forward) = {E_ts - E_initial:.2f} eV\n'
    text += f'Ea (reverse) = {E_ts - E_final:.2f} eV\n'
    text += f'ΔE = {E_final - E_initial:.2f} eV'

    ax.text(0.02, 0.98, text, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', bbox=dict(boxstyle='round',
            facecolor='wheat', alpha=0.5))

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()


def plot_training_curves(
    history: dict,
    save_path: Optional[str] = None,
):
    """
    Plot training history curves.

    Args:
        history: Dictionary with training history
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # Total loss
    axes[0, 0].plot(history.get('train_loss', []), label='Train', linewidth=2)
    if 'val_loss' in history and history['val_loss']:
        axes[0, 0].plot(history['val_loss'], label='Validation', linewidth=2)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Total Loss')
    axes[0, 0].set_title('Total Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_yscale('log')

    # Energy loss
    axes[0, 1].plot(history.get('train_energy_loss', []), label='Train', linewidth=2)
    if 'val_energy_loss' in history and history['val_energy_loss']:
        axes[0, 1].plot(history['val_energy_loss'], label='Validation', linewidth=2)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Energy Loss (eV²)')
    axes[0, 1].set_title('Energy Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_yscale('log')

    # Forces loss
    axes[1, 0].plot(history.get('train_forces_loss', []), label='Train', linewidth=2)
    if 'val_forces_loss' in history and history['val_forces_loss']:
        axes[1, 0].plot(history['val_forces_loss'], label='Validation', linewidth=2)
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Forces Loss (eV²/Å²)')
    axes[1, 0].set_title('Forces Loss')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_yscale('log')

    # Learning rate (if available)
    if 'learning_rate' in history:
        axes[1, 1].plot(history['learning_rate'], linewidth=2, color='green')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Learning Rate')
        axes[1, 1].set_title('Learning Rate Schedule')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].set_yscale('log')
    else:
        axes[1, 1].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()


def plot_parity(
    predictions: np.ndarray,
    targets: np.ndarray,
    property_name: str = 'Energy',
    units: str = 'eV',
    save_path: Optional[str] = None,
):
    """
    Plot parity plot (predicted vs. true values).

    Args:
        predictions: Predicted values
        targets: True values
        property_name: Name of property
        units: Units
        save_path: Path to save figure
    """
    from ..utils.metrics import calculate_mae, calculate_rmse, calculate_r2

    fig, ax = plt.subplots(figsize=(8, 8))

    # Scatter plot
    ax.scatter(targets, predictions, alpha=0.5, s=30)

    # Perfect prediction line
    min_val = min(targets.min(), predictions.min())
    max_val = max(targets.max(), predictions.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2,
            label='Perfect Prediction')

    # Calculate metrics
    mae = calculate_mae(predictions, targets)
    rmse = calculate_rmse(predictions, targets)
    r2 = calculate_r2(predictions, targets)

    # Add metrics text
    text = f'MAE = {mae:.3f} {units}\n'
    text += f'RMSE = {rmse:.3f} {units}\n'
    text += f'R² = {r2:.3f}'

    ax.text(0.05, 0.95, text, transform=ax.transAxes, fontsize=12,
            verticalalignment='top', bbox=dict(boxstyle='round',
            facecolor='wheat', alpha=0.5))

    ax.set_xlabel(f'True {property_name} ({units})', fontsize=14)
    ax.set_ylabel(f'Predicted {property_name} ({units})', fontsize=14)
    ax.set_title(f'{property_name} Parity Plot', fontsize=16)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)

    # Equal aspect ratio
    ax.set_aspect('equal', adjustable='box')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()


def plot_forces_comparison(
    pred_forces: np.ndarray,
    true_forces: np.ndarray,
    save_path: Optional[str] = None,
):
    """
    Plot comparison of predicted and true forces.

    Args:
        pred_forces: Predicted forces (n_atoms, 3)
        true_forces: True forces (n_atoms, 3)
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    components = ['x', 'y', 'z']
    colors = ['red', 'green', 'blue']

    for i, (comp, color) in enumerate(zip(components, colors)):
        pred_comp = pred_forces[:, i].flatten()
        true_comp = true_forces[:, i].flatten()

        axes[i].scatter(true_comp, pred_comp, alpha=0.5, s=20, color=color)

        # Perfect prediction line
        min_val = min(true_comp.min(), pred_comp.min())
        max_val = max(true_comp.max(), pred_comp.max())
        axes[i].plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=2)

        axes[i].set_xlabel(f'True Force {comp} (eV/Å)', fontsize=12)
        axes[i].set_ylabel(f'Predicted Force {comp} (eV/Å)', fontsize=12)
        axes[i].set_title(f'Force Component {comp}', fontsize=14)
        axes[i].grid(True, alpha=0.3)
        axes[i].set_aspect('equal', adjustable='box')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()
