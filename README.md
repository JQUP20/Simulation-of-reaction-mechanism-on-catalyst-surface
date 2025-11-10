# Catalyst Surface Reaction Mechanism Simulation

## 催化剂表面反应机理模拟系统

A comprehensive simulation system combining PaiNN (Polarizable Atom Interaction Neural Network) with DFT (Density Functional Theory) to predict reaction paths on catalyst surfaces.

## Features

- **PaiNN Neural Network**: Advanced message-passing neural network for molecular property prediction
- **DFT Integration**: Interface with popular DFT packages (ASE, GPAW, etc.)
- **Catalyst Surface Modeling**: Representation and manipulation of catalyst surface structures
- **Reaction Path Prediction**: NEB (Nudged Elastic Band) and other methods for transition state search
- **Hybrid ML-DFT**: Combine neural network predictions with DFT refinement
- **Visualization**: Tools for visualizing reaction paths and energy landscapes

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Prepare Catalyst Surface

```python
from catalyst_sim.surface import CatalystSurface
from catalyst_sim.adsorbate import Adsorbate

# Create a catalyst surface (e.g., Pt(111))
surface = CatalystSurface.create_fcc_surface('Pt', size=(4, 4, 3), miller_indices=(1, 1, 1))

# Add adsorbate (e.g., CO molecule)
adsorbate = Adsorbate.create_molecule('CO')
surface.add_adsorbate(adsorbate, position='ontop', coverage=0.25)
```

### 2. Train PaiNN Model

```python
from catalyst_sim.models import PaiNN
from catalyst_sim.training import Trainer

# Initialize PaiNN model
model = PaiNN(
    n_atom_features=128,
    n_interactions=3,
    cutoff=5.0
)

# Train on DFT data
trainer = Trainer(model, train_data, val_data)
trainer.train(epochs=100)
```

### 3. Predict Reaction Path

```python
from catalyst_sim.reaction import ReactionPathPredictor

# Initialize predictor
predictor = ReactionPathPredictor(
    model=model,
    use_dft_refinement=True
)

# Predict reaction path from initial to final state
path = predictor.predict_path(
    initial_state=surface_initial,
    final_state=surface_final,
    n_images=10
)

# Visualize results
path.plot_energy_profile()
path.save_trajectory('reaction_path.xyz')
```

## Project Structure

```
catalyst_sim/
├── models/           # Neural network models (PaiNN, etc.)
├── dft/             # DFT interface and calculators
├── surface/         # Catalyst surface representations
├── adsorbate/       # Adsorbate molecules
├── reaction/        # Reaction path prediction
├── training/        # Training utilities
├── data/            # Data loading and processing
├── utils/           # Utility functions
└── visualization/   # Plotting and visualization tools

examples/            # Example scripts
tests/              # Unit tests
docs/               # Documentation
```

## Methods

### PaiNN Architecture

PaiNN uses equivariant message passing to learn rotationally invariant molecular representations while maintaining directional information through equivariant features.

### Hybrid ML-DFT Workflow

1. **Initial prediction**: Fast PaiNN prediction for reaction path
2. **DFT refinement**: Refine critical points (TS, intermediates) with DFT
3. **Path optimization**: Optimize full path using hybrid energy/force predictions

## Requirements

- Python >= 3.8
- PyTorch >= 1.12
- ASE (Atomic Simulation Environment)
- NumPy, SciPy
- Matplotlib (visualization)

## Citation

If you use this code in your research, please cite:

```bibtex
@software{catalyst_surface_simulation,
  title={Catalyst Surface Reaction Mechanism Simulation},
  author={Your Name},
  year={2025}
}
```

## License

MIT License

## References

- PaiNN: Schütt et al., "Equivariant message passing for the prediction of tensorial properties and molecular spectra" (2021)
- NEB: Henkelman & Jónsson, "Improved tangent estimate in the nudged elastic band method for finding minimum energy paths" (2000)
