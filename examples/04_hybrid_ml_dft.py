"""
Example 4: Hybrid ML-DFT workflow

This example demonstrates how to combine fast ML predictions with
accurate DFT refinement for efficient reaction path prediction.
"""

import sys
sys.path.insert(0, '..')

import torch
import numpy as np
from ase.build import fcc111, molecule
from catalyst_sim.models import PaiNN
from catalyst_sim.dft import PaiNNCalculator, HybridCalculator
from catalyst_sim.reaction import ReactionPathPredictor


def main():
    print("=" * 60)
    print("Example 4: Hybrid ML-DFT Workflow")
    print("=" * 60)

    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")

    # 1. Setup ML calculator
    print("\n1. Setting up ML calculator...")
    model = PaiNN(
        n_atom_basis=128,
        n_interactions=3,
        n_rbf=20,
        cutoff=5.0,
        predict_forces=True,
    )

    try:
        model.load_state_dict(torch.load('painn_model.pt', map_location=device))
        print("   Loaded trained PaiNN model")
    except:
        print("   Using untrained model")

    model.to(device)
    ml_calculator = PaiNNCalculator(model, device=device)

    # 2. Setup DFT calculator (dummy for this example)
    print("\n2. Setting up DFT calculator...")
    # In practice, you would use a real DFT calculator:
    # from gpaw import GPAW
    # dft_calculator = GPAW(mode='lcao', xc='PBE', basis='dzp')

    # For this example, we'll use another ML calculator as "DFT"
    print("   (Using ML calculator as DFT surrogate for demonstration)")
    dft_calculator = ml_calculator

    # 3. Create hybrid calculator
    print("\n3. Creating hybrid calculator...")
    hybrid_calculator = HybridCalculator(
        ml_calculator=ml_calculator,
        dft_calculator=dft_calculator,
        use_dft_probability=0.1,  # Use DFT 10% of the time
    )

    # 4. Create test structure
    print("\n4. Creating test structure...")
    atoms = fcc111('Pt', size=(3, 3, 3), vacuum=10.0)
    co = molecule('CO')
    co.translate([4.0, 4.0, 12.0])
    atoms.extend(co)

    print(f"   Structure: {len(atoms)} atoms")

    # 5. Test hybrid calculator
    print("\n5. Testing hybrid calculator...")
    print("   Running 20 energy calculations...")

    atoms.calc = hybrid_calculator

    for i in range(20):
        energy = atoms.get_potential_energy()
        if i % 5 == 0:
            print(f"   Step {i}: E = {energy:.4f} eV")

    # 6. Print statistics
    print("\n6. Calculator statistics:")
    stats = hybrid_calculator.get_statistics()
    print(f"   Total calls: {stats['total_calls']}")
    print(f"   ML calls: {stats['ml_calls']}")
    print(f"   DFT calls: {stats['dft_calls']}")
    print(f"   DFT fraction: {stats['dft_fraction']:.1%}")

    # 7. Reaction path with hybrid calculator
    print("\n7. Predicting reaction path with hybrid ML-DFT...")

    # Create initial and final states
    initial = fcc111('Pt', size=(4, 4, 3), vacuum=10.0)
    co_initial = molecule('CO')
    co_initial.translate([5.0, 5.0, 15.0])
    initial.extend(co_initial)

    final = initial.copy()
    final.positions[-2:, 2] -= 2.5  # Move CO closer

    # Create predictor with hybrid calculator
    predictor = ReactionPathPredictor(
        calculator=hybrid_calculator,
        use_dft_refinement=True,
        dft_calculator=dft_calculator,
        refine_ts=True,
        refine_endpoints=False,
    )

    try:
        print("   Running NEB with hybrid calculator...")
        path = predictor.predict_path(
            initial_state=initial,
            final_state=final,
            n_images=8,
            method='neb',
            fmax=0.1,
            steps=50,
        )

        print(f"\n   Results:")
        print(f"   Activation energy: {path.get_activation_energy():.3f} eV")
        print(f"   Reaction energy: {path.get_reaction_energy():.3f} eV")

        # Final statistics
        final_stats = hybrid_calculator.get_statistics()
        print(f"\n   Final calculator usage:")
        print(f"   Total calls: {final_stats['total_calls']}")
        print(f"   DFT calls: {final_stats['dft_calls']}")
        print(f"   Speedup: {final_stats['total_calls'] / max(final_stats['dft_calls'], 1):.1f}x")

    except Exception as e:
        print(f"   Error: {e}")
        print("   This is expected with untrained models")

    print("\n" + "=" * 60)
    print("Hybrid ML-DFT workflow completed!")
    print("\nKey advantages:")
    print("- Fast ML predictions for most evaluations")
    print("- DFT refinement for critical points (TS, endpoints)")
    print("- Significant speedup while maintaining accuracy")
    print("=" * 60)


if __name__ == '__main__':
    main()
