import logging
import os

import h5py
import numpy as np
import pytest

from chromdyn.hic_utils import HiCManager
from chromdyn.traj_utils import Trajectory


def write_frames(path, markers):
    with h5py.File(path, "w") as f:
        f["types"] = [b"A", b"B"]
        for i, length in enumerate(markers):
            ds = f.create_dataset(str(i * 3), data=[[0., 0, 0], [9., 0, 0]])
            if length is not None:
                ds.attrs["box"] = np.eye(3) * length


def test_ordinary_reads_and_dense_selection_cost(tmp_path, monkeypatch):
    path = tmp_path / "dense.cndb"
    write_frames(path, [10] * 20)
    reads = []
    original = h5py.AttributeManager.__getitem__

    def counted(self, key):
        if key == "box":
            reads.append(key)
        return original(self, key)

    monkeypatch.setattr(h5py.AttributeManager, "__getitem__", counted)
    traj = Trajectory(path)
    try:
        traj.xyz(frames=[2, None, 4])
        assert not reads
        traj.xyz_wrapped(frames=[2, None, 4])
        assert len(reads) == 5
    finally:
        traj.close()


def test_sparse_boxes_match_forward_scan_and_reset_on_reload(tmp_path):
    path = tmp_path / "sparse.cndb"
    rng = np.random.default_rng(123)
    markers = [None, 10, None, 8, None, 0, None] + rng.choice(
        [None, None, 0, 10, 20], size=60
    ).tolist()
    write_frames(path, markers)
    reference = []
    last = 0
    for value in markers:
        if value is not None:
            last = value
        reference.append(np.eye(3) * last)
    reference = np.array(reference)
    traj = Trajectory(path)
    try:
        for start, stride in [(1, 1), (0, 2), (6, 7), (2, 19), (0, 1)]:
            _, boxes = traj.xyz(frames=[start, None, stride], return_boxes=True)
            np.testing.assert_equal(boxes, reference[start::stride])
        np.testing.assert_equal(traj.box_vectors, reference)
        assert traj.box_vectors is traj.box_vectors
        other = tmp_path / "other.cndb"
        write_frames(other, [None, None])
        traj.load(other)
        assert traj.box_vectors is None
    finally:
        traj.close()


def test_strict_mic_reports_stored_frame_id(tmp_path):
    path = tmp_path / "mixed.cndb"
    write_frames(path, [None, 8, None, 0, None])
    traj = Trajectory(path)
    try:
        np.testing.assert_equal(traj.xyz_wrapped(frames=[2, 3, 1])[0, 1, 0], 1.)
        with pytest.raises(ValueError, match="frame 12"):
            traj.get_distance_distribution_by_separation_and_type(
                s=1, start_frame=4, end_frame=5, wrapped=True
            )
    finally:
        traj.close()


@pytest.mark.parametrize("platform", ["CPU", "CUDA"])
def test_skipped_updates_and_zero_reset_in_hic(tmp_path, platform):
    if platform == "CUDA":
        if os.environ.get("CHROMDYN_TEST_GPU") != "1":
            pytest.skip("optional local GPU parity")
        cp = pytest.importorskip("cupy")
        if not cp.is_available():
            pytest.skip("No GPU")
    path = tmp_path / "mixed.cndb"
    write_frames(path, [None, 10, None, 12, None, 0, None])
    hm = HiCManager(logger=logging.getLogger(__name__))
    hic = hm.gen_pbc_hic_from_cndb(
        path, platform=platform, skip_frames=2, parallel=False, batch_size=1,
        mu=2., rc=2., p=None,
    )
    expected = np.mean(0.5 * (1 + np.tanh(2 * (2 - np.array([9., 1., 3., 9.])))))
    assert hic[0, 1] == pytest.approx(expected, abs=1e-6)


def test_invalid_box_is_reported_only_on_demand(tmp_path):
    path = tmp_path / "invalid.cndb"
    write_frames(path, [10, np.nan, None])
    traj = Trajectory(path)
    try:
        assert traj.xyz().shape == (3, 2, 3)
        with pytest.raises(ValueError, match="frame 3"):
            traj.xyz_wrapped(frames=[2, None, 1])
    finally:
        traj.close()
