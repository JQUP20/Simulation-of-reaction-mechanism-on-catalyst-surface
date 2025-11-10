"""
Example 3: Predicting reaction paths using PaiNN

This example demonstrates how to use a trained PaiNN model to predict
reaction paths on catalyst surfaces using NEB.
"""

import sys
sys.path.insert(0, '..')

import torch
import numpy as np
from ase.build import fcc111, molecule
from catalyst_sim.models import PaiNN
from catalyst_sim.dft import PaiNNCalculator
from catalyst_sim.reaction import ReactionPathPredictor


def create_initial_state():
    """Create initial state: CO far from surface."""
    surface = fcc111('Pt', size=(4, 4, 3), vacuum=10.0)

    # CO molecule positioned above surface
    co = molecule('CO')
    co.translate([5.0, 5.0, 15.0])  # Far from surface

    # Combine
    initial = surface.copy()
    initial.extend(co)

    return initial


def create_final_state():
    """Create final state: CO adsorbed on surface."""
    surface = fcc111('Pt', size=(4, 4, 3), vacuum=10.0)

    # CO molecule on surface
    co = molecule('CO')
    co.translate([5.0, 5.0, 12.5])  # Close to surface

    # Combine
    final = surface.copy()
    final.extend(co)

    return final


def main():
    print("=" * 60)
    print("Example 3: Predicting Reaction Paths")
    print("=" * 60)

    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")

    # 1. Load or create model
    print("\n1. Loading PaiNN model...")
    model = PaiNN(
        n_atom_basis=64,
        n_interactions=3,
        n_rbf=20,
        cutoff=5.0,
        predict_forces=True,
    )

    # Try to load trained weights
    try:
        model.load_state_dict(torch.load('painn_model.pt', map_location=device))
        print("   Loaded trained model from painn_model.pt")
    except:
        print("   Using untrained model (for demonstration)")

    model.to(device)
    model.eval()

    # 2. Create calculator
    print("\n2. Creating PaiNN calculator...")
    calculator = PaiNNCalculator(model, device=device)

    # 3. Create initial and final states
    print("\n3. Creating initial and final states...")
    initial_state = create_initial_state()
    final_state = create_final_state()

    print(f"   Initial state: {len(initial_state)} atoms")
    print(f"   Final state: {len(final_state)} atoms")

    # Save states
    from ase.io import write
    write('initial_state.xyz', initial_state)
    write('final_state.xyz', final_state)
    print("   Saved initial_state.xyz and final_state.xyz")

    # 4. Create reaction path predictor
    print("\n4. Setting up reaction path predictor...")
    predictor = ReactionPathPredictor(
        calculator=calculator,
        use_dft_refinement=False,  # Set to True if DFT calculator available
    )

    # 5. Predict reaction path with NEB
    print("\n5. Predicting reaction path with NEB...")
    print("   (This may take a few minutes...)")

    try:
        path = predictor.predict_path(
            initial_state=initial_state,
            final_state=final_state,
            n_images=10,
            method='neb',
            fmax=0.05,
            steps=100,
            climb=True,
            trajectory='neb_optimization.traj',
        )

        print(f"\n   Path found with {path.n_images} images")
        print(f"   Activation energy (forward): {path.get_activation_energy(forward=True):.3f} eV")
        print(f"   Activation energy (reverse): {path.get_activation_energy(forward=False):.3f} eV")
        print(f"   Reaction energy: {path.get_reaction_energy():.3f} eV")

        # 6. Save results
        print("\n6. Saving results...")
        path.save_trajectory('reaction_path.xyz')
        print("   Saved trajectory to: reaction_path.xyz")

        # Plot energy profile
        try:
            path.plot_energy_profile(
                show=False,
                save_path='energy_profile.png',
            )
            print("   Saved energy profile to: energy_profile.png")
        except:
            print("   Skipping energy profile plot")

        # Save transition state
        ts_structure = path.get_ts_structure()
        write('transition_state.xyz', ts_structure)
        print("   Saved transition state to: transition_state.xyz")

    except Exception as e:
        print(f"\n   Error during path prediction: {e}")
        print("   This is expected with an untrained model.")
        print("   Train a model first using example 02_train_painn.py")

    print("\n" + "=" * 60)
    print("Example completed!")
    print("=" * 60)


if __name__ == '__main__':
    main()
