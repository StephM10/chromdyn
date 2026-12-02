"""Regression checks for unified analysis-layer CPU/CuPy backend dispatch."""

import logging
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from chromdyn import hic_utils, traj_utils
from chromdyn._backend import resolve_array_backend
from chromdyn.hic_utils import HiCManager
from chromdyn.traj_utils import Analyzer, Trajectory


def _fake_cupy(device_count=1, error=None):
    def get_device_count():
        if error is not None:
            raise error
        return device_count

    return SimpleNamespace(
        cuda=SimpleNamespace(
            runtime=SimpleNamespace(
                getDeviceCount=get_device_count,
                CUDARuntimeError=RuntimeError,
            )
        )
    )


@pytest.mark.parametrize("name", ["auto", "cpu", "CPU", "gpu", "GPU", "cuda", "CUDA"])
def test_resolve_array_backend_accepts_all_canonical_names(name):
    fake_cp = _fake_cupy(device_count=1)
    use_gpu, xp = resolve_array_backend(
        name, cupy_available=True, cupy_module=fake_cp, warn_on_fallback=False
    )
    if name.lower() == "cpu":
        assert not use_gpu
        assert xp is np
    else:
        assert use_gpu
        assert xp is fake_cp


@pytest.mark.parametrize("bad_name", ["opencl", "mps", "", None, 123])
def test_resolve_array_backend_rejects_invalid_names(bad_name):
    with pytest.raises(ValueError, match="auto.*cpu.*gpu.*cuda"):
        resolve_array_backend(bad_name)


@pytest.mark.parametrize(
    "cupy_available,device_count,error",
    [
        (False, 0, None),
        (True, 0, None),
        (True, 1, RuntimeError("no cuda driver")),
    ],
)
def test_resolve_array_backend_falls_back_cleanly_for_gpu_and_auto(
    caplog, cupy_available, device_count, error
):
    fake_cp = _fake_cupy(device_count=device_count, error=error) if cupy_available else None
    test_logger = logging.getLogger("chromdyn.test.backend")

    use_gpu_auto, xp_auto = resolve_array_backend(
        "auto", cupy_available=cupy_available, cupy_module=fake_cp, logger=test_logger
    )
    assert not use_gpu_auto
    assert xp_auto is np

    with caplog.at_level(logging.WARNING, logger=test_logger.name):
        with pytest.warns(UserWarning, match="Falling back to CPU"):
            use_gpu_explicit, xp_explicit = resolve_array_backend(
                "cuda",
                cupy_available=cupy_available,
                cupy_module=fake_cp,
                logger=test_logger,
                warn_on_fallback=True,
            )
    assert not use_gpu_explicit
    assert xp_explicit is np
    assert "Falling back to CPU" in caplog.text


@pytest.mark.parametrize("reason", ["no_device", "driver"])
@pytest.mark.parametrize("requested", ["gpu", "CUDA", "auto"])
def test_all_analysis_entry_points_fall_back_safely_without_cuda_device(
    tmp_path, monkeypatch, reason, requested
):
    fake_cp = _fake_cupy(
        device_count=0,
        error=RuntimeError("driver unavailable") if reason == "driver" else None,
    )
    monkeypatch.setattr(traj_utils, "CUPY_AVAILABLE", True)
    monkeypatch.setattr(traj_utils, "cp", fake_cp, raising=False)
    monkeypatch.setattr(hic_utils, "CUPY_AVAILABLE", True)
    monkeypatch.setattr(hic_utils, "cp", fake_cp, raising=False)

    rng = np.random.default_rng(7)
    coords = np.cumsum(rng.normal(scale=0.1, size=(6, 5, 3)), axis=0)
    vels = rng.normal(size=(6, 5, 3))
    bead_types = np.array(["A", "B", "A", "B", "A"])

    msd = Analyzer.compute_msd(coords, batch_size=2, platform=requested)
    assert msd.shape == (6, 5)

    avg = Analyzer.compute_msd_average(
        coords, bead_types=bead_types, batch_size=2, platform=requested
    )
    assert avg["msd"].shape == (6,)

    tc = Analyzer.compute_tangent_correlation(coords, device=requested)
    assert tc["tangent_corr"][0] == 1.0

    vacf = Analyzer.calculate_vacf(vels, bead_types, platform=requested)
    assert vacf["general"].shape == (6,)

    svc = Analyzer.calculate_spatial_vel_corr(
        coords, vels, bead_types, dist_range=2.0, num_bins=4, platform=requested
    )
    assert svc["general"].shape == (4,)

    dist_center = Analyzer.collect_distances_from_center_unified(
        coords, bead_types, batch_size=2, device=requested
    )
    assert set(dist_center.keys()) == {"A", "B"}

    dist_com = Analyzer.collect_distances_from_com_unified(
        coords, bead_types, batch_size=2, device=requested
    )
    assert set(dist_com.keys()) == {"A", "B"}

    cndb_path = tmp_path / "traj.cndb"
    with h5py.File(cndb_path, "w") as f:
        f["types"] = np.array([b"A", b"B", b"A", b"B", b"A"])
        for i in range(6):
            f.create_dataset(str(i), data=coords[i])

    traj = Trajectory(str(cndb_path))
    try:
        dist_sep = traj.get_distance_distribution_by_separation_and_type(
            s=1, device=requested
        )
        assert set(dist_sep.keys()) == {"A-B"}
    finally:
        traj.close()

    hm = HiCManager(logger=logging.getLogger(__name__))
    hic = hm.gen_hic_from_cndb(cndb_path, platform=requested, parallel=False)
    assert hic.shape == (5, 5)
