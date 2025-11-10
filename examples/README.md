# Examples

This directory contains example scripts demonstrating the usage of the catalyst surface simulation framework.

## Getting Started

Before running the examples, make sure you have installed all dependencies:

```bash
pip install -r ../requirements.txt
```

## Examples Overview

### 01_create_surface.py
**Creating and manipulating catalyst surfaces**

Demonstrates:
- Creating FCC and HCP surfaces with different Miller indices
- Identifying surface atoms and adsorption sites
- Adding adsorbates (e.g., CO, H2O)
- Applying constraints to fix bottom layers
- Saving structures in various formats

```bash
python 01_create_surface.py
```

### 02_train_painn.py
**Training a PaiNN model**

Demonstrates:
- Creating a dataset from atomic structures
- Setting up a PaiNN model
- Training with energy and force loss
- Monitoring validation performance
- Saving model checkpoints

```bash
python 02_train_painn.py
```

### 03_predict_reaction_path.py
**Predicting reaction paths with NEB**

Demonstrates:
- Loading a trained PaiNN model
- Creating ASE calculator interface
- Setting up initial and final states
- Running NEB to find reaction paths
- Calculating activation energies
- Visualizing energy profiles

```bash
python 03_predict_reaction_path.py
```

### 04_hybrid_ml_dft.py
**Hybrid ML-DFT workflow**

Demonstrates:
- Combining ML and DFT calculators
- Adaptive calculator switching
- DFT refinement of critical points
- Performance statistics and speedup analysis

```bash
python 04_hybrid_ml_dft.py
```

## Expected Outputs

Each example will generate various output files:

- `.xyz` files: Atomic structures that can be visualized with tools like VESTA, Avogadro, or ASE GUI
- `.traj` files: Trajectory files for animations
- `.png` files: Plots and figures
- `.pt` files: Saved PyTorch models
- Checkpoint files in `checkpoints/` directory

## Visualization

To visualize structures, you can use:

**ASE GUI:**
```bash
ase gui structure.xyz
```

**Python script:**
```python
from ase.io import read
from ase.visualize import view

atoms = read('structure.xyz')
view(atoms)
```

## Notes

- Examples 2-4 require a trained model. Run example 02 first to train a model.
- For production use, you should train on real DFT data, not the dummy data used in these examples.
- DFT calculations require appropriate quantum chemistry software (e.g., GPAW, VASP).

## Common Issues

**ImportError for catalyst_sim:**
- Make sure you're running from the `examples/` directory
- Or install the package: `pip install -e ..`

**CUDA out of memory:**
- Reduce batch size in training examples
- Use smaller model size (reduce n_atom_basis)
- Use CPU instead: set device='cpu'

**No display for visualization:**
- Set `show=False` in plotting functions
- Save figures instead of displaying them

## Further Reading

For more information, see:
- Main README.md in the project root
- Documentation in `docs/` directory
- Source code comments and docstrings
