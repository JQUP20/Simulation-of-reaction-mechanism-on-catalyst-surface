"""
Metrics for evaluating model performance.
"""

import numpy as np
from typing import Dict, Any


def calculate_mae(predictions: np.ndarray, targets: np.ndarray) -> float:
    """
    Calculate Mean Absolute Error.

    Args:
        predictions: Predicted values
        targets: Target values

    Returns:
        MAE value
    """
    return np.mean(np.abs(predictions - targets))


def calculate_rmse(predictions: np.ndarray, targets: np.ndarray) -> float:
    """
    Calculate Root Mean Squared Error.

    Args:
        predictions: Predicted values
        targets: Target values

    Returns:
        RMSE value
    """
    return np.sqrt(np.mean((predictions - targets) ** 2))


def calculate_r2(predictions: np.ndarray, targets: np.ndarray) -> float:
    """
    Calculate R² score.

    Args:
        predictions: Predicted values
        targets: Target values

    Returns:
        R² value
    """
    ss_res = np.sum((targets - predictions) ** 2)
    ss_tot = np.sum((targets - np.mean(targets)) ** 2)

    if ss_tot == 0:
        return 1.0 if ss_res == 0 else 0.0

    return 1 - (ss_res / ss_tot)


def energy_forces_metrics(
    pred_energies: np.ndarray,
    true_energies: np.ndarray,
    pred_forces: np.ndarray,
    true_forces: np.ndarray,
) -> Dict[str, float]:
    """
    Calculate comprehensive metrics for energy and force predictions.

    Args:
        pred_energies: Predicted energies
        true_energies: True energies
        pred_forces: Predicted forces
        true_forces: True forces

    Returns:
        Dictionary with all metrics
    """
    metrics = {}

    # Energy metrics
    metrics['energy_mae'] = calculate_mae(pred_energies, true_energies)
    metrics['energy_rmse'] = calculate_rmse(pred_energies, true_energies)
    metrics['energy_r2'] = calculate_r2(pred_energies, true_energies)

    # Force metrics (flatten to treat all components equally)
    pred_forces_flat = pred_forces.reshape(-1)
    true_forces_flat = true_forces.reshape(-1)

    metrics['force_mae'] = calculate_mae(pred_forces_flat, true_forces_flat)
    metrics['force_rmse'] = calculate_rmse(pred_forces_flat, true_forces_flat)
    metrics['force_r2'] = calculate_r2(pred_forces_flat, true_forces_flat)

    # Per-component force metrics
    for i, component in enumerate(['x', 'y', 'z']):
        pred_comp = pred_forces[:, :, i].reshape(-1)
        true_comp = true_forces[:, :, i].reshape(-1)

        metrics[f'force_{component}_mae'] = calculate_mae(pred_comp, true_comp)
        metrics[f'force_{component}_rmse'] = calculate_rmse(pred_comp, true_comp)

    return metrics


def calculate_adsorption_energy_error(
    pred_E_system: float,
    pred_E_surface: float,
    pred_E_adsorbate: float,
    true_E_ads: float,
) -> float:
    """
    Calculate error in adsorption energy prediction.

    E_ads = E_system - E_surface - E_adsorbate

    Args:
        pred_E_system: Predicted energy of surface+adsorbate
        pred_E_surface: Predicted energy of bare surface
        pred_E_adsorbate: Predicted energy of free adsorbate
        true_E_ads: True adsorption energy

    Returns:
        Absolute error in adsorption energy
    """
    pred_E_ads = pred_E_system - pred_E_surface - pred_E_adsorbate
    return abs(pred_E_ads - true_E_ads)


def uncertainty_calibration_metrics(
    predictions: np.ndarray,
    targets: np.ndarray,
    uncertainties: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """
    Calculate uncertainty calibration metrics.

    Args:
        predictions: Predicted values
        targets: Target values
        uncertainties: Predicted uncertainties (std dev)
        n_bins: Number of bins for calibration curve

    Returns:
        Dictionary with calibration metrics
    """
    errors = np.abs(predictions - targets)

    # Expected calibration error
    # Bin by predicted uncertainty
    uncertainty_bins = np.linspace(
        uncertainties.min(),
        uncertainties.max(),
        n_bins + 1,
    )

    calibration_errors = []

    for i in range(n_bins):
        mask = (
            (uncertainties >= uncertainty_bins[i]) &
            (uncertainties < uncertainty_bins[i + 1])
        )

        if mask.sum() > 0:
            mean_uncertainty = uncertainties[mask].mean()
            mean_error = errors[mask].mean()
            calibration_errors.append(abs(mean_uncertainty - mean_error))

    ece = np.mean(calibration_errors) if calibration_errors else 0.0

    # Negative log-likelihood (assuming Gaussian errors)
    nll = 0.5 * np.mean(
        (errors / uncertainties) ** 2 + 2 * np.log(uncertainties)
    )

    return {
        'expected_calibration_error': ece,
        'negative_log_likelihood': nll,
        'mean_uncertainty': uncertainties.mean(),
        'mean_error': errors.mean(),
    }
