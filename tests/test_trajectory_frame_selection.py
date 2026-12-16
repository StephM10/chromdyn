import os

import h5py
import numpy as np
import pytest

from chromdyn import TopologyGenerator
from chromdyn.traj_utils import Trajectory, TrajectoryLoader
from chromdyn.reporters import SaveStructure


def write_cndb(path, keys, coords=None, box=None):
    if coords is None:
        coords = np.array([[[int(k), 0.0, 0.0], [int(k), 1.0, 0.0]] for k in keys])
    with h5py.File(path, "w") as f:
        f["types"] = np.array([b"A"] * len(coords[0]))
        for i, key in enumerate(keys):
            ds = f.create_dataset(str(key), data=coords[i])
            if box is not None:
                ds.attrs["box"] = box if np.ndim(box) == 2 else box[i]


def test_legacy_loader_orders_frames_numerically_and_keeps_id_modulo_sampling(tmp_path):
    p = tmp_path / "frames.cndb"
    write_cndb(p, range(12))
    np.testing.assert_array_equal(TrajectoryLoader.load(p)[:, 0, 0], np.arange(12))
    np.testing.assert_array_equal(
        TrajectoryLoader.load(p, d=2)[:, 0, 0], np.arange(0, 12, 2)
    )


@pytest.mark.parametrize("keys", [[0, 2, 10], [1, 2, 3], ["00", "02", "10"]])
@pytest.mark.parametrize("mode", ["memory", "batch", "memmap"])
def test_xyz_uses_sorted_frame_positions_in_all_storage_modes(tmp_path, keys, mode):
    p = tmp_path / "frames.cndb"
    write_cndb(p, keys)
    t = Trajectory(str(p))
    kwargs = {} if mode == "memory" else dict(frame_batch_size=1, dtype=np.float32)
    if mode == "memmap":
        kwargs.update(storage="memmap", memmap_path=str(tmp_path / "coords.dat"))
    try:
        xyz = t.xyz(frames=[1, None, 1], **kwargs)
        np.testing.assert_array_equal(xyz[:, 0, 0], [int(k) for k in keys[1:]])
        assert t.frame_keys == [str(k) for k in keys]
    finally:
        t.close()


@pytest.mark.parametrize(
    "start,end,stride,expected",
    [(0, None, 2, [1, 3, 5]), (1, None, 2, [2, 4]), (1, 5, 2, [2, 4])],
)
def test_distance_distribution_selects_frames_once(
    tmp_path, start, end, stride, expected
):
    p = tmp_path / "dist.cndb"
    coords = np.array([[[0.0, 0, 0], [i + 1.0, 0, 0]] for i in range(5)])
    write_cndb(p, range(5), coords)
    t = Trajectory(str(p))
    try:
        actual = t.get_distance_distribution_by_separation_and_type(
            start_frame=start, end_frame=end, sampling_step=stride, device="cpu"
        )
        np.testing.assert_allclose(actual["A-A"], expected)
    finally:
        t.close()


def test_wrapped_distances_use_minimum_image(tmp_path):
    p = tmp_path / "pbc.cndb"
    write_cndb(p, [0], np.array([[[0.1, 0, 0], [9.9, 0, 0]]]), np.eye(3) * 10)
    t = Trajectory(str(p))
    try:
        actual = t.get_distance_distribution_by_separation_and_type(
            wrapped=True, device="cpu"
        )
        np.testing.assert_allclose(actual["A-A"], [0.2], atol=1e-12)
    finally:
        t.close()


def test_contour_separation_does_not_pair_across_chains(tmp_path):
    p = tmp_path / "chains.cndb"
    write_cndb(
        p, [0], np.array([[[0.0, 0, 0], [1.0, 0, 0], [10.0, 0, 0], [11.0, 0, 0]]])
    )
    t = Trajectory(str(p))
    gen = TopologyGenerator()
    gen.gen_top([2, 2])
    t.topology = gen.topology
    try:
        actual = t.get_distance_distribution_by_separation_and_type(device="cpu")
        np.testing.assert_allclose(actual["A-A"], [1, 1])
    finally:
        t.close()


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_native_topology_sparse_frames_and_boxes_stay_aligned(tmp_path, device):
    if device == "gpu":
        if os.environ.get("CHROMDYN_TEST_GPU") != "1":
            pytest.skip("optional local GPU parity")
        cp = pytest.importorskip("cupy")
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip("No CUDA device")
    p = tmp_path / "native.cndb"
    gen = TopologyGenerator()
    gen.gen_top([2, 2], types=["A", "B", "A", "B"])
    writer = SaveStructure(p, PBC=True, topology=gen.topology)
    try:
        for key, length in zip(["00", "04", "10"], [10.0, 20.0, 30.0]):
            ds = writer.saveFile.create_dataset(
                key, data=[[0.1, 0, 0], [length - 0.1, 0, 0], [4.0, 0, 0], [5.0, 0, 0]]
            )
            ds.attrs["box"] = np.eye(3) * length
    finally:
        writer.close()
    t = Trajectory(str(p))
    try:
        result = t.get_distance_distribution_by_separation_and_type(
            sampling_step=2, wrapped=True, device=device, batch_size=1
        )
        np.testing.assert_allclose(result["A-B"], [0.2, 1.0, 0.2, 1.0], atol=1e-12)
        assert t.xyz_wrapped(frames=[1, None, 2], xyz_cols=[0]).shape == (1, 4, 1)
    finally:
        t.close()


def test_empty_frame_selection_returns_empty_distribution(tmp_path):
    p = tmp_path / "frames.cndb"
    write_cndb(p, [0])
    t = Trajectory(str(p))
    try:
        assert (
            t.get_distance_distribution_by_separation_and_type(
                start_frame=1, device="cpu"
            )
            == {}
        )
    finally:
        t.close()


def test_public_get_xyz_and_mixed_precision_selection(tmp_path):
    from chromdyn.traj_utils import get_xyz

    path = tmp_path / "mixed.cndb"
    frames = []
    with h5py.File(path, "w") as f:
        for i, dtype in enumerate([np.float32, np.float64]):
            frame = np.arange(9, dtype=dtype).reshape(3, 3) + i * 1e-9
            f[str(i)] = frame
            frames.append(frame)
    traj = Trajectory(path)
    try:
        expected = np.stack(frames)[:, [2, 0, 2]][:, :, [2, 0]]
        actual = get_xyz(traj, bead_selection=[2, 0, 2], xyz_cols=[2, 0])
        np.testing.assert_array_equal(actual, expected)
        assert actual.dtype == np.float64
        mapped = traj.xyz(bead_selection=[2, 0, 2], xyz_cols=[2, 0],
                          storage="memmap", memmap_path=tmp_path / "mixed.bin")
        assert isinstance(mapped, np.memmap)
        assert mapped.dtype == expected.dtype
        np.testing.assert_array_equal(mapped, expected)
        narrow = traj.xyz(frames=(0, 1, 1), storage="memmap", memmap_path=tmp_path / "first.bin")
        assert narrow.dtype == np.float32
    finally:
        traj.close()


def test_reload_is_atomic_and_empty_metadata_is_reset(tmp_path):
    source = tmp_path / "valid.cndb"
    empty = tmp_path / "empty.cndb"
    corrupt = tmp_path / "bad.cndb"
    write_cndb(source, [0], box=np.eye(3))
    with h5py.File(empty, "w"):
        pass
    with h5py.File(corrupt, "w") as f:
        f["0"] = np.ones((2, 3))
        f["types"] = np.array([b"wrong-count"])
    traj = Trajectory(source)
    try:
        with pytest.raises(ValueError, match="types"):
            traj.load(corrupt)
        assert traj.filename == source
        assert traj.xyz().shape == (1, 2, 3)
        with h5py.File(corrupt, "r+"):
            pass
        traj.load(empty)
        assert (traj.n_frames, traj.n_beads, traj.frame_keys) == (0, 0, [])
        assert traj.chrom_seq == [] and not traj.dict_chrom_seq
        assert traj.box_vectors is None and traj.topology is None
        assert traj.xyz().shape == (0, 0, 3)
    finally:
        traj.close()


def test_memmap_cannot_overwrite_source_cndb(tmp_path):
    path = tmp_path / "input.cndb"
    write_cndb(path, [0])
    traj = Trajectory(path)
    try:
        with pytest.raises(ValueError, match="CNDB"):
            traj.xyz(storage="memmap", memmap_path=path)
    finally:
        traj.close()
    with h5py.File(path) as f:
        assert f["0"].shape == (2, 3)


def test_persistence_counts_real_pairs_within_chains():
    gen = TopologyGenerator()
    types = np.array(["A"]*25 + ["B"]*22 + ["B"]*25 + ["A"]*22)
    gen.gen_top([47, 47], types=types.tolist())
    traj = Trajectory()
    traj.topology = gen.topology
    first = np.arange(47)
    second = 1000. + np.arange(47) % 2
    pos = np.zeros((1, 94, 3))
    pos[0, :, 0] = np.r_[first, second]
    result = traj.compute_persistent_length_type(custom_types=types, positions=pos,
                                                device="cpu", max_bond_sep=3)
    for key in ("general", "A", "B"):
        expected = []
        for lag in range(4):
            pairs = []
            for start in (0, 47):
                bonds = np.diff(pos[0, start:start+47, 0])
                labels = types[start:start+47]
                for i in range(len(bonds)-lag):
                    if key == "general" or np.all(labels[i:i+lag+2] == key):
                        pairs.append(bonds[i] * bonds[i+lag])
            expected.append(np.mean(pairs))
        assert result[key]["mean_bond_length"] == 1
        np.testing.assert_allclose(result[key]["tangent_corr"], expected, atol=1e-12)


def test_rg_components_have_same_structure_for_one_type(tmp_path):
    path = tmp_path / "uniform.cndb"
    write_cndb(path, [0, 1])
    traj = Trajectory(path)
    try:
        result = traj.compute_rg_type(get_components=True)["general"]
        np.testing.assert_allclose(result["total"], [0.5, 0.5])
        np.testing.assert_allclose(result["components"], [[0, 0.5, 0]] * 2)
    finally:
        traj.close()


def test_native_topology_preserves_long_utf8_names_and_labels(tmp_path):
    from openmm.app import Topology
    from chromdyn.forcefield import ForceFieldManager
    from openmm import System

    labels = ["染色质长标签", "B"]
    topo = Topology()
    res = topo.addResidue("R", topo.addChain("X"))
    names = ["bead_" * 4 + "粒子", "beta"]
    a, b = [topo.addAtom(n, t, res) for n, t in zip(names, labels)]
    topo.addBond(a, b)
    path = tmp_path / "roundtrip.cndb"
    writer = SaveStructure(path, False, topo)
    try:
        writer.saveFile["0"] = np.zeros((2, 3))
    finally:
        writer.close()
    traj = Trajectory(path)
    try:
        assert traj.chrom_seq == labels
        assert [atom.name for atom in traj.topology.atoms()] == names
        system = System()
        for _ in labels:
            system.addParticle(1.)
        fm = ForceFieldManager(traj.topology, system)
        fm.add_type_to_type_interaction(np.eye(2), type_labels=labels)
    finally:
        traj.close()


def test_ambiguous_type_pairs_fail_explicitly(tmp_path):
    from chromdyn.traj_utils import Analyzer

    path = tmp_path / "pairs.cndb"
    coords = np.zeros((1, 4, 3))
    write_cndb(path, [0], coords)
    traj = Trajectory(path)
    labels = np.array(["A", "B-C", "A-B", "C"])
    try:
        with pytest.raises(ValueError, match="ambiguous"):
            traj.get_distance_distribution_by_separation_and_type(bead_types=labels, device="cpu")
        with pytest.raises(ValueError, match="ambiguous"):
            Analyzer.calculate_spatial_vel_corr(coords, coords, labels, dist_range=1., platform="cpu")
    finally:
        traj.close()


def test_animation_uses_per_bead_marker_sizes_on_first_frame(tmp_path):
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from chromdyn.visualization import visualize_animation

    gen = TopologyGenerator()
    gen.gen_top([3])
    path = tmp_path / "markers.cndb"
    writer = SaveStructure(path, False, gen.topology)
    try:
        writer.saveFile["0"] = np.eye(3)
        writer.saveFile["1"] = np.eye(3) + 1.
    finally:
        writer.close()
    traj = Trajectory(path)
    try:
        anim = visualize_animation(traj, r=np.array([.04, .05, .06]))
        FigureCanvasAgg(anim._fig).draw()
        sizes = np.sort(anim._fig.axes[0].collections[0].get_sizes())
        np.testing.assert_allclose(sizes / sizes[0], np.array([4, 5, 6])**2 / 16)
    finally:
        plt.close("all")
        traj.close()


def test_wrapping_check_uses_only_within_chain_bonds_and_box_scale(tmp_path, caplog):
    import logging

    gen = TopologyGenerator()
    gen.gen_top([3, 3])
    traj = Trajectory()
    traj.topology = gen.topology
    traj.box_vectors = np.eye(3)[None] * 100
    coords = np.zeros((1, 6, 3))
    coords[0, :, 0] = [0, 12, 24, 80, 81, 82]
    traj.xyz = lambda frames: coords
    with caplog.at_level(logging.WARNING, logger="chromdyn.traj_utils"):
        traj.check_if_wrapped()
        assert not caplog.records
        traj.box_vectors = np.eye(3)[None] * 5
        coords[0, :, 0] = [4.9, .1, .3, 2., 2.2, 2.4]
        traj.check_if_wrapped()
        assert "wrapped" in caplog.text.lower()


def test_persistence_checks_frame_selection_before_using_periodic_boxes(tmp_path):
    path = tmp_path / "subset.cndb"
    xyz = np.zeros((3, 5, 3))
    xyz[:, :, 0] = np.arange(5)
    write_cndb(path, [0, 1, 2], xyz, np.eye(3) * 9.)
    traj = Trajectory(path)
    try:
        subset = traj.xyz(frames=[1, None, 1])
        with pytest.raises(ValueError, match="box_vectors.*frame"):
            traj.compute_persistent_length_type(positions=subset, device="cpu")
        result = traj.compute_persistent_length_type(
            positions=subset, box_vectors=traj.box_vectors[1:], device="cpu")
        assert result["general"]["mean_bond_length"] == 1.
    finally:
        traj.close()


@pytest.mark.parametrize("reason", ["missing", "driver"])
def test_analysis_defaults_fall_back_without_cuda(tmp_path, monkeypatch, reason):
    from types import SimpleNamespace
    from chromdyn import traj_utils

    def count():
        if reason == "driver":
            raise RuntimeError("no driver")
        return 0

    fake = SimpleNamespace(cuda=SimpleNamespace(runtime=SimpleNamespace(getDeviceCount=count)))
    monkeypatch.setattr(traj_utils, "CUPY_AVAILABLE", True)
    monkeypatch.setattr(traj_utils, "cp", fake)
    xyz = np.zeros((1, 4, 3))
    xyz[0, :, 0] = np.arange(4)
    path = tmp_path / "device.cndb"
    write_cndb(path, [0], xyz)
    traj = Trajectory(path)
    try:
        assert traj_utils.Analyzer.compute_tangent_correlation(xyz)["mean_bond_length"] == 1
        assert traj.compute_persistent_length_type()["general"]["mean_bond_length"] == 1
        distances = traj.get_distance_distribution_by_separation_and_type()
        np.testing.assert_array_equal(distances["A-A"], [1., 1., 1.])
    finally:
        traj.close()
