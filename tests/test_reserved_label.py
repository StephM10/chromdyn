import h5py
import numpy as np
import pytest

from chromdyn.traj_utils import Analyzer, Trajectory


@pytest.mark.parametrize("name", ["compute_rg_type", "compute_persistent_length_type"])
def test_reserved_label_checked_before_loading_coordinates(name, monkeypatch):
    traj = Trajectory()
    traj.chrom_seq = ["general", "B"]
    monkeypatch.setattr(traj, "xyz", lambda **kw: pytest.fail("read coordinates"))
    with pytest.raises(ValueError, match="general.*reserved"):
        getattr(traj, name)()


def test_existing_file_can_be_relabelled_for_analysis(tmp_path):
    path = tmp_path / "types.cndb"
    with h5py.File(path, "w") as f:
        f["types"] = [b"general", b"general", b"B"]
        f["0"] = [[0., 0, 0], [2., 0, 0], [4., 0, 0]]
    traj = Trajectory(path)
    try:
        with pytest.raises(ValueError, match="general.*reserved"):
            traj.compute_rg_type()
        result = traj.compute_rg_type(custom_types=["General", "General", "B"])
        np.testing.assert_allclose(result["general"], [np.sqrt(8 / 3)])
        np.testing.assert_allclose(result["General"], [1.])
        assert traj.chrom_seq[0] == "general"
    finally:
        traj.close()


@pytest.mark.parametrize("label", ["general", b"general"])
def test_vacf_reserves_whole_system_key(label):
    v = np.array([[[1., 0, 0], [3., 0, 0]]])
    with pytest.raises(ValueError, match="general.*reserved"):
        Analyzer.calculate_vacf(v, [label, "B"], platform="CPU")
    result = Analyzer.calculate_vacf(v, ["General", "B"], platform="CPU")
    np.testing.assert_allclose(result["general"], [5.])
    np.testing.assert_allclose(result["General"], [1.])
