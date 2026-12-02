"""Public-API regression cases found during the final Phase 2 review."""

import os

import numpy as np
import pytest

from chromdyn.traj_utils import Analyzer


def _require_gpu():
    if os.environ.get("CHROMDYN_TEST_GPU") != "1":
        pytest.skip("optional local GPU parity")
    cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.getDeviceCount() < 1:
        pytest.skip("No CUDA device")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("entry", ["beads", "average"])
def test_gpu_ballistic_msd_keeps_small_lags_accurate(dtype, entry):
    _require_gpu()
    coords = np.zeros((20003, 1, 3), dtype=dtype)
    coords[:, 0, 0] = np.arange(len(coords))
    if entry == "beads":
        actual = Analyzer.compute_msd(coords, platform="gpu", batch_size=1)[:, 0]
    else:
        actual = Analyzer.compute_msd_average(coords, platform="gpu", batch_size=1)[
            "msd"
        ]
    # x(t)=t, so every displacement at lag k is exactly k: MSD(k)=k^2.
    np.testing.assert_allclose(actual[:8], np.arange(8) ** 2, rtol=1e-8, atol=5e-6)
    assert np.all(actual >= 0)


@pytest.mark.parametrize("offset", [0.0, 1e5])
def test_spatial_correlation_preserves_float64_bin_membership_on_gpu(offset):
    _require_gpu()
    coords = np.array([[[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]]) + offset
    velocities = np.ones_like(coords)
    types = np.array(["A", "B"])
    cpu = Analyzer.calculate_spatial_vel_corr(
        coords, velocities, types, 1.0, num_bins=10, platform="CPU"
    )
    gpu = Analyzer.calculate_spatial_vel_corr(
        coords, velocities, types, 1.0, num_bins=10, platform="CUDA"
    )
    # 0.1 in float64 lies below the first float32 edge 0.10000000149...
    assert cpu["general"][0] == 3
    assert np.count_nonzero(np.isfinite(cpu["general"])) == 1
    for key in cpu:
        np.testing.assert_allclose(gpu[key], cpu[key], atol=1e-12, equal_nan=True)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
@pytest.mark.parametrize("method", ["vectorized", "legacy"])
@pytest.mark.parametrize("entry", ["single", "between", "trajectory"])
def test_writhe_rejects_nonfinite_coordinates(bad, method, entry):
    curve = np.random.default_rng(123).normal(size=(5, 3))
    corrupt = curve.copy()
    corrupt[1, 0] = bad
    with pytest.raises(ValueError, match="finite"):
        if entry == "single":
            Analyzer.compute_writhe_single_curve(corrupt, method=method)
        elif entry == "between":
            Analyzer.compute_writhe_between_curves(curve, corrupt, method=method)
        else:
            Analyzer.compute_writhe_trajectory(
                np.array([corrupt]), processes=1, method=method
            )


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_tangent_box_forms_agree_and_reject_tilt(device):
    if device == "gpu":
        _require_gpu()
    lengths = np.array([10., 12., 20.])
    pos = np.array([[[9, 11, 0], [0, 11, 0], [0, 0, 0], [1, 0, 0]]])
    for box in (lengths, np.diag(lengths), np.diag(lengths)[None]):
        result = Analyzer.compute_tangent_correlation(pos, max_s=2, device=device, box_vectors=box)
        np.testing.assert_allclose(result["tangent_corr"], [1., 0., 1.], atol=1e-12)
        assert result["mean_bond_length"] == pytest.approx(1.)
    tilted = np.diag(lengths)
    tilted[1, 0] = 3.
    with pytest.raises(ValueError, match="orthorhombic"):
        Analyzer.compute_tangent_correlation(pos, device=device, box_vectors=tilted)
    np.testing.assert_array_equal(Analyzer.wrap_coordinates([[-1, -1, -1]], lengths.tolist()), [[9, 11, 19]])
    with pytest.raises(ValueError, match="orthorhombic"):
        Analyzer.wrap_coordinates(pos, tilted)


def test_single_bond_tangent_has_only_zero_lag():
    result = Analyzer.compute_tangent_correlation(np.array([[0., 0, 0], [2., 0, 0]]), device="cpu")
    np.testing.assert_array_equal(result["tangent_corr"], [1.])
    assert result["mean_bond_length"] == 2.


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_float32_vacf_long_lag_matches_direct_dot(device):
    if device == "gpu":
        _require_gpu()
    rng = np.random.default_rng(36)
    v = rng.normal(size=(10007, 2, 3)).astype(np.float32)
    result = Analyzer.calculate_vacf(v, np.array(["A", "A"]), platform=device)
    ref = v.astype(np.float64)
    for lag in (0, 1, 10000, 10006):
        expected = np.sum(ref[:len(v)-lag] * ref[lag:], axis=2).mean()
        assert result["general"][lag] == pytest.approx(expected, rel=1e-12, abs=2e-12)
