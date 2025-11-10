"""
Example 1: Creating and visualizing catalyst surfaces

This example demonstrates how to create different types of catalyst surfaces
and add adsorbates.
"""

import sys
sys.path.insert(0, '..')

from catalyst_sim.surface import CatalystSurface
from catalyst_sim.adsorbate import Adsorbate
from ase.visualize import view


def main():
    print("=" * 60)
    print("Example 1: Creating Catalyst Surfaces")
    print("=" * 60)

    # 1. Create a Pt(111) surface
    print("\n1. Creating Pt(111) surface...")
    surface = CatalystSurface.create_fcc_surface(
        symbol='Pt',
        size=(4, 4, 3),  # 4x4 surface with 3 layers
        miller_indices=(1, 1, 1),
        vacuum=10.0,  # 10 Å vacuum above surface
    )
    print(f"   Created: {surface}")
    print(f"   Number of atoms: {len(surface)}")

    # Visualize (optional - comment out if no display available)
    # view(surface.atoms)

    # 2. Identify surface atoms
    print("\n2. Identifying surface atoms...")
    surface_atoms = surface.identify_surface_atoms()
    print(f"   Surface atoms: {len(surface_atoms)} atoms")
    print(f"   Indices: {surface_atoms}")

    # 3. Find adsorption sites
    print("\n3. Finding adsorption sites...")
    sites = surface.find_adsorption_sites(['ontop', 'bridge', 'hollow'])
    print(f"   Found {len(sites)} adsorption sites:")
    for site_type in ['ontop', 'bridge', 'hollow']:
        count = sum(1 for s in sites if s.site_type == site_type)
        print(f"   - {site_type}: {count} sites")

    # 4. Add CO adsorbate
    print("\n4. Adding CO adsorbate...")
    co_molecule = Adsorbate.create_molecule('CO')
    print(f"   CO molecule: {co_molecule}")

    surface_with_co = surface.add_adsorbate(
        co_molecule.get_atoms(),
        position='ontop',
        site_index=0,
        height=2.0,  # 2 Å above surface
    )
    print(f"   Surface with CO: {len(surface_with_co)} atoms")

    # Save structure
    from ase.io import write
    write('pt111_with_co.xyz', surface_with_co)
    print("   Saved to: pt111_with_co.xyz")

    # 5. Create other surface types
    print("\n5. Creating other surface types...")

    # Pt(100)
    surface_100 = CatalystSurface.create_fcc_surface(
        symbol='Pt',
        size=(4, 4, 3),
        miller_indices=(1, 0, 0),
    )
    print(f"   Pt(100): {surface_100}")
    write('pt100.xyz', surface_100.atoms)

    # Au(111)
    au_surface = CatalystSurface.create_fcc_surface(
        symbol='Au',
        size=(5, 5, 4),
        miller_indices=(1, 1, 1),
    )
    print(f"   Au(111): {au_surface}")
    write('au111.xyz', au_surface.atoms)

    # 6. Constrain bottom layers
    print("\n6. Adding constraints...")
    surface.constrain_bottom_layers(n_fixed_layers=2)
    print("   Fixed bottom 2 layers")
    print(f"   Constraints: {surface.atoms.constraints}")

    print("\n" + "=" * 60)
    print("Example completed successfully!")
    print("=" * 60)


if __name__ == '__main__':
    main()
