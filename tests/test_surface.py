"""
Tests for catalyst surface module.
"""

import pytest
import numpy as np
from catalyst_sim.surface import CatalystSurface
from catalyst_sim.adsorbate import Adsorbate


def test_create_fcc_surface():
    """Test FCC surface creation."""
    surface = CatalystSurface.create_fcc_surface(
        symbol='Pt',
        size=(3, 3, 2),
        miller_indices=(1, 1, 1),
    )

    assert len(surface) > 0
    assert surface.n_layers == 2
    assert all(surface.atoms.get_chemical_symbols()[i] == 'Pt' for i in range(len(surface)))


def test_identify_surface_atoms():
    """Test surface atom identification."""
    surface = CatalystSurface.create_fcc_surface(
        symbol='Pt',
        size=(3, 3, 3),
        miller_indices=(1, 1, 1),
    )

    surface_atoms = surface.identify_surface_atoms()

    assert len(surface_atoms) > 0
    assert len(surface_atoms) < len(surface)


def test_find_adsorption_sites():
    """Test adsorption site finding."""
    surface = CatalystSurface.create_fcc_surface(
        symbol='Pt',
        size=(3, 3, 2),
        miller_indices=(1, 1, 1),
    )

    sites = surface.find_adsorption_sites(['ontop'])

    assert len(sites) > 0
    assert all(site.site_type == 'ontop' for site in sites)


def test_add_adsorbate():
    """Test adding adsorbate to surface."""
    surface = CatalystSurface.create_fcc_surface(
        symbol='Pt',
        size=(3, 3, 2),
        miller_indices=(1, 1, 1),
    )

    co = Adsorbate.create_molecule('CO')
    surface_with_ads = surface.add_adsorbate(
        co.get_atoms(),
        position='ontop',
        site_index=0,
        height=2.0,
    )

    assert len(surface_with_ads) == len(surface.atoms) + len(co.atoms)


def test_create_adsorbate():
    """Test adsorbate creation."""
    co = Adsorbate.create_molecule('CO')

    assert len(co.atoms) == 2
    assert co.binding_atom_index is not None


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
