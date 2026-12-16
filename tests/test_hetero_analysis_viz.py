import numpy as np
import pytest
import os
import matplotlib
matplotlib.use('Agg') # Use non-interactive backend for testing

from matplotlib.backends.backend_agg import FigureCanvasAgg
from chromdyn.traj_utils import Analyzer
from chromdyn.visualization import visualize

class MockTrajectory:
    def __init__(self, positions):
        self.positions = positions # shape (T, N, 3)
        self.n_frames = positions.shape[0]
        # mock topology
        class MockTopology:
            def chains(self):
                class MockChain:
                    def atoms(self):
                        class MockAtom:
                            def __init__(self, index):
                                self.index = index
                        return [MockAtom(i) for i in range(positions.shape[1])]
                return [MockChain()]
        self.topology = MockTopology()

    def xyz(self, frames, bead_selection=None):
        if bead_selection is not None:
            return self.positions[frames[0]:frames[1]:frames[2]][:, bead_selection, :]
        return self.positions[frames[0]:frames[1]:frames[2]]

def test_mass_weighted_rg():
    # 1. Create a dummy coordinate set (1 frame, 2 particles)
    # P1 at (0, 0, 0), P2 at (10, 0, 0)
    pos = np.array([[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]])
    
    # 2. Geometric Rg (uniform mass)
    # COM is (5, 0, 0).
    # Deviations: P1 -> 5^2=25, P2 -> 5^2=25. Average deviation = 25.
    # Rg = sqrt(25) = 5.0
    rg_geom = Analyzer.compute_RG(pos, return_components=False, bead_masses=None)
    np.testing.assert_allclose(rg_geom[0], 5.0, err_msg="Geometric Rg failed")

    # 3. Mass-weighted Rg
    # P1 mass = 9.0, P2 mass = 1.0. Total mass = 10.0
    # COM = (0*9 + 10*1) / 10 = (1, 0, 0)
    # Deviations:
    # P1 -> (-1)^2 = 1. Weight = 9.
    # P2 -> (9)^2 = 81. Weight = 1.
    # Weighted average deviation = (1*9 + 81*1) / 10 = (9 + 81)/10 = 90/10 = 9.0
    # Rg = sqrt(9) = 3.0
    masses = np.array([9.0, 1.0])
    rg_mass = Analyzer.compute_RG(pos, return_components=False, bead_masses=masses)
    np.testing.assert_allclose(rg_mass[0], 3.0, err_msg="Mass-weighted Rg failed")
    print("test_mass_weighted_rg passed!")

def test_hetero_visualization(tmp_path):
    # 1. Create mock trajectory
    n_beads = 5
    pos = np.random.rand(1, n_beads, 3) * 10.0
    traj = MockTrajectory(pos)
    
    # 2. Create heterogeneous radii array
    radii = np.array([0.5, 1.0, 0.5, 2.0, 1.0])
    
    # 3. Test visualize function execution
    output_file = str(tmp_path / "test_viz.png")
    try:
        visualize(
            traj=traj,
            select_frame=0,
            r=radii,
            output_name=output_file
        )
        assert os.path.exists(output_file), "Visualization output file was not created"
    except Exception as e:
        pytest.fail(f"visualize with radii array crashed: {e}")
        
    print("test_hetero_visualization passed!")

if __name__ == "__main__":
    import tempfile
    test_mass_weighted_rg()
    with tempfile.TemporaryDirectory() as tmp_path:
        from pathlib import Path
        test_hetero_visualization(Path(tmp_path))


@pytest.mark.parametrize("colors", [["r", "b"], ["#ff0000", "#0000ff"],
                                     np.array([[1., 0., 0., 1.], [0., 0., 1., 1.]])])
def test_animation_chain_colors(colors):
    from chromdyn import TopologyGenerator
    from chromdyn.visualization import visualize_animation

    traj = MockTrajectory(np.eye(3)[None])
    gen = TopologyGenerator()
    gen.gen_top([1, 2])
    traj.topology = gen.topology
    anim = visualize_animation(traj, colors=colors)
    collection = anim._fig.axes[0].collections[0]
    # A closed pyplot figure can have a non-rendering base canvas on Matplotlib 3.11.
    FigureCanvasAgg(anim._fig).draw()
    # Matplotlib orders 3-D points by depth on draw.
    rgb = collection.get_facecolors()[:, :3]
    np.testing.assert_allclose(rgb[np.argsort(rgb[:, 0])], [[0, 0, 1], [0, 0, 1], [1, 0, 0]])


def test_animation_save_errors_are_visible(tmp_path, monkeypatch):
    from matplotlib.animation import FuncAnimation
    from chromdyn.visualization import visualize_animation

    def fail(animation, *args, **kwargs):
        FigureCanvasAgg(animation._fig).draw()
        raise OSError("encoder failed")

    monkeypatch.setattr(FuncAnimation, "save", fail)
    traj = MockTrajectory(np.eye(3)[None])
    with pytest.raises(ValueError, match="at least one frame"):
        visualize_animation(traj, start_frame=1, output_name=tmp_path / "empty.gif")
    with pytest.raises(ValueError, match="extension"):
        visualize_animation(traj, output_name=tmp_path / "file.bad")
    with pytest.raises(OSError, match="encoder failed"):
        visualize_animation(traj, output_name=tmp_path / "file.mp4")


def test_animation_saves_a_readable_gif(tmp_path):
    from PIL import Image
    from chromdyn.visualization import visualize_animation

    path = tmp_path / "beads.gif"
    traj = MockTrajectory(np.stack((np.eye(3), np.eye(3)[::-1])))
    visualize_animation(traj, output_name=path, r=np.array([.04, .05, .06]))
    with Image.open(path) as gif:
        assert gif.n_frames == 2


@pytest.mark.parametrize("pbc,wrap", [(False, True), (True, False), (True, True)])
def test_animation_wrapping_requires_both_flags(pbc, wrap):
    from chromdyn.visualization import visualize_animation

    traj = MockTrajectory(np.eye(3)[None])
    calls = []

    def wrapped(**kwargs):
        calls.append(True)
        return traj.xyz(**kwargs)

    traj.xyz_wrapped = wrapped
    anim = visualize_animation(traj, PBC=pbc, wrap=wrap)
    FigureCanvasAgg(anim._fig).draw()
    assert bool(calls) == (pbc and wrap)
