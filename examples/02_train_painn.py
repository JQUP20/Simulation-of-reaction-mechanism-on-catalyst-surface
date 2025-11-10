"""
Example 2: Training a PaiNN model on catalyst surface data

This example demonstrates how to train a PaiNN model for energy
and force prediction on catalyst surfaces.
"""

import sys
sys.path.insert(0, '..')

import torch
from torch.utils.data import DataLoader, random_split
from catalyst_sim.models import PaiNN
from catalyst_sim.training import Trainer, AtomsDataset, collate_atoms, EnergyForcesLoss
import numpy as np
from ase import Atoms


def generate_dummy_data(n_samples=100):
    """
    Generate dummy training data for demonstration.

    In practice, you would load real DFT data from a database.
    """
    print("Generating dummy training data...")

    atoms_list = []
    energies = []
    forces_list = []

    from ase.build import fcc111

    for i in range(n_samples):
        # Create small surface slab with random perturbations
        atoms = fcc111('Pt', size=(3, 3, 2), vacuum=5.0)

        # Add random displacement
        positions = atoms.get_positions()
        positions += np.random.normal(0, 0.1, positions.shape)
        atoms.set_positions(positions)

        # Random energy and forces
        energy = -10.0 + np.random.randn() * 0.5
        forces = np.random.randn(len(atoms), 3) * 0.1

        atoms_list.append(atoms)
        energies.append(energy)
        forces_list.append(forces)

    return atoms_list, energies, forces_list


def main():
    print("=" * 60)
    print("Example 2: Training PaiNN Model")
    print("=" * 60)

    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)

    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")

    # 1. Generate/load data
    print("\n1. Preparing data...")
    atoms_list, energies, forces_list = generate_dummy_data(n_samples=100)
    print(f"   Generated {len(atoms_list)} samples")

    # 2. Create dataset
    dataset = AtomsDataset(
        atoms_list=atoms_list,
        energies=energies,
        forces=forces_list,
        cutoff=5.0,
    )
    print(f"   Dataset size: {len(dataset)}")

    # 3. Split into train/val
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )
    print(f"   Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    # 4. Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=8,
        shuffle=True,
        collate_fn=collate_atoms,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=8,
        shuffle=False,
        collate_fn=collate_atoms,
    )
    print(f"   Train batches: {len(train_loader)}")
    print(f"   Val batches: {len(val_loader)}")

    # 5. Create model
    print("\n2. Creating PaiNN model...")
    model = PaiNN(
        n_atom_basis=64,  # Smaller for faster training
        n_interactions=3,
        n_rbf=20,
        cutoff=5.0,
        max_z=100,
        predict_forces=True,
    )
    print(f"   Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # 6. Create optimizer and loss
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = EnergyForcesLoss(
        energy_weight=1.0,
        forces_weight=100.0,
    )

    # 7. Create trainer
    print("\n3. Setting up trainer...")
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        device=device,
        checkpoint_dir='checkpoints',
    )

    # 8. Train
    print("\n4. Training model...")
    trainer.train(
        epochs=10,
        save_best=True,
        save_every=5,
    )

    # 9. Plot training history
    print("\n5. Plotting training history...")
    try:
        trainer.plot_history(save_path='training_history.png')
        print("   Saved to: training_history.png")
    except:
        print("   Skipping plot (no display available)")

    # 10. Save final model
    print("\n6. Saving final model...")
    torch.save(model.state_dict(), 'painn_model.pt')
    print("   Saved to: painn_model.pt")

    print("\n" + "=" * 60)
    print("Training completed successfully!")
    print(f"Best validation loss: {trainer.best_val_loss:.4f}")
    print("=" * 60)


if __name__ == '__main__':
    main()
