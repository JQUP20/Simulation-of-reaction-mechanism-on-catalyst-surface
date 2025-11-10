"""
Animation utilities for trajectories.
"""

import numpy as np
from typing import List, Optional
from ase import Atoms
from ase.io import write


def create_trajectory_animation(
    images: List[Atoms],
    output_file: str = 'trajectory.gif',
    rotation: str = '10x,10y,0z',
    interval: int = 200,
):
    """
    Create animated GIF of trajectory.

    Args:
        images: List of ASE Atoms objects
        output_file: Output filename (.gif)
        rotation: Rotation angles
        interval: Interval between frames (ms)
    """
    try:
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation, PillowWriter
        from ase.visualize.plot import plot_atoms

        fig, ax = plt.subplots(figsize=(10, 8))

        def update(frame):
            ax.clear()
            plot_atoms(images[frame], ax=ax, rotation=rotation)
            ax.set_title(f'Frame {frame + 1}/{len(images)}')
            return ax,

        anim = FuncAnimation(
            fig,
            update,
            frames=len(images),
            interval=interval,
            blit=False,
        )

        writer = PillowWriter(fps=1000 // interval)
        anim.save(output_file, writer=writer)

        plt.close()

        print(f"Animation saved to {output_file}")

    except ImportError:
        print("Pillow required for GIF creation. Falling back to XYZ trajectory.")
        write(output_file.replace('.gif', '.xyz'), images)


def save_interactive_html(
    atoms: Atoms,
    output_file: str = 'structure.html',
):
    """
    Save interactive 3D structure as HTML.

    Requires py3Dmol.

    Args:
        atoms: ASE Atoms object
        output_file: Output HTML file
    """
    try:
        import py3Dmol
        from ase.io import write
        import tempfile
        import os

        # Write to temporary XYZ file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            temp_xyz = f.name
            write(temp_xyz, atoms)

        # Read XYZ content
        with open(temp_xyz, 'r') as f:
            xyz_content = f.read()

        # Clean up temp file
        os.unlink(temp_xyz)

        # Create 3D visualization
        view = py3Dmol.view(width=800, height=600)
        view.addModel(xyz_content, 'xyz')
        view.setStyle({'sphere': {'scale': 0.3}, 'stick': {'radius': 0.15}})
        view.setBackgroundColor('white')
        view.zoomTo()

        # Save to HTML
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Molecular Structure</title>
            <script src="https://3Dmol.csb.pitt.edu/build/3Dmol-min.js"></script>
        </head>
        <body>
            <div id="container" style="width: 800px; height: 600px; position: relative;"></div>
            <script>
                let element = document.getElementById('container');
                let viewer = $3Dmol.createViewer(element);
                viewer.addModel(`{xyz_content}`, 'xyz');
                viewer.setStyle({{}}, {{sphere: {{scale: 0.3}}, stick: {{radius: 0.15}}}});
                viewer.setBackgroundColor('white');
                viewer.zoomTo();
                viewer.render();
            </script>
        </body>
        </html>
        """

        with open(output_file, 'w') as f:
            f.write(html_content)

        print(f"Interactive HTML saved to {output_file}")

    except ImportError:
        print("py3Dmol not available. Install with: pip install py3Dmol")


def create_2d_projection(
    atoms: Atoms,
    plane: str = 'xy',
    save_path: Optional[str] = None,
):
    """
    Create 2D projection of structure.

    Args:
        atoms: ASE Atoms object
        plane: Projection plane ('xy', 'xz', 'yz')
        save_path: Path to save figure
    """
    import matplotlib.pyplot as plt

    positions = atoms.get_positions()
    symbols = atoms.get_chemical_symbols()

    # Select coordinates based on plane
    if plane == 'xy':
        x, y = positions[:, 0], positions[:, 1]
        xlabel, ylabel = 'x (Å)', 'y (Å)'
    elif plane == 'xz':
        x, y = positions[:, 0], positions[:, 2]
        xlabel, ylabel = 'x (Å)', 'z (Å)'
    elif plane == 'yz':
        x, y = positions[:, 1], positions[:, 2]
        xlabel, ylabel = 'y (Å)', 'z (Å)'
    else:
        raise ValueError(f"Unknown plane: {plane}")

    # Color by element
    from ase.data import covalent_radii, atomic_numbers
    from ase.data.colors import jmol_colors

    fig, ax = plt.subplots(figsize=(10, 8))

    for symbol in set(symbols):
        mask = np.array(symbols) == symbol
        color = jmol_colors[atomic_numbers[symbol]]
        size = covalent_radii[atomic_numbers[symbol]] * 100

        ax.scatter(
            x[mask], y[mask],
            c=[color],
            s=size,
            alpha=0.7,
            edgecolors='black',
            linewidth=1,
            label=symbol,
        )

    ax.set_xlabel(xlabel, fontsize=14)
    ax.set_ylabel(ylabel, fontsize=14)
    ax.set_title(f'{plane.upper()} Projection', fontsize=16)
    ax.legend(fontsize=12)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()
