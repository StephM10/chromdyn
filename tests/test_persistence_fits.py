"""Regression checks for local exponential fits and separate block diagnostics."""
import numpy as np
import pytest
from scipy.optimize import curve_fit

from chromdyn.traj_utils import Analyzer, Trajectory


def summarize(values, **kwargs):
    return Analyzer._summarize_tangent_correlation(np.asarray(values, float), 1.25, **kwargs)


@pytest.mark.parametrize("space", ["log", "raw"])
def test_initial_window_and_zero_are_independent(space):
    corr = np.exp(-np.arange(6) * 0.25)
    tail = [0.005, -0.015, 0.7, 0.8]
    fit = summarize([*corr, *tail], fit_space=space)
    assert fit["fit_valid"] and fit["fit_reliable"]
    assert fit["fit_space"] == space
    assert fit["Lp"] == pytest.approx(5.)
    assert fit["fit_n_points"] == 5
    np.testing.assert_array_equal(fit["fit_separations"], np.arange(1, 6))
    assert fit["first_zero_s"] == pytest.approx(6.25)
    assert fit["first_zero_length"] == pytest.approx(6.25 * 1.25)
    short = summarize([*corr, *tail], fit_space=space, fit_max_s=3)
    assert short["fit_n_points"] == 3
    assert short["first_zero_s"] == fit["first_zero_s"]
    gap = summarize([1, .7, .4, np.nan, -.5], fit_space=space)
    assert gap["fit_valid"] and not gap["fit_reliable"]
    assert gap["fit_n_points"] == 2 and np.isnan(gap["first_zero_s"])


@pytest.mark.parametrize("space", ["log", "raw"])
@pytest.mark.parametrize("values", [
    [1], [1, 0., -.5], [1, .4, .01, .6], [1, 1, 1], [1, np.nan, .3, .2],
])
def test_no_estimate_for_missing_or_nondecaying_data(values, space):
    fit = summarize(values, fit_space=space)
    assert not fit["fit_valid"] and not fit["fit_reliable"]
    assert np.isnan(fit["Lp"])


@pytest.mark.parametrize("space", ["log", "raw"])
def test_warning_does_not_remove_an_estimate(space):
    for corr in ([1, .5, .5, .5], [1, .4, .3, .39]):
        result = summarize(corr, fit_space=space)
        assert result["fit_valid"] and not result["fit_reliable"]
        assert result["Lp"] > 0
        assert result["fit_warnings"]
    assert np.isnan(summarize([1, .5, .5], fit_space=space)["r_squared"])


def test_raw_fit_and_covariance_match_independent_nonlinear_regression():
    rng = np.random.default_rng(26)
    for n in (3, 6, 15):
        s = np.arange(1, n + 1)
        for _ in range(6):
            y = np.exp(-s / rng.uniform(2., 6.)) + rng.uniform(.012, .05, n)
            result = summarize([1, *y], fit_space="raw")
            params, cov = curve_fit(lambda x, a: np.exp(a*x), s, y, p0=[-.25],
                                    jac=lambda x, a: (x*np.exp(a*x))[:, None],
                                    ftol=1e-13, xtol=1e-13)
            assert result["fit_slope"] == pytest.approx(params[0], rel=1e-7)
            assert result["Lp"] == pytest.approx(-1.25 / params[0], rel=1e-7)
            np.testing.assert_allclose(result["fit_cov"], cov, rtol=1e-5)
            log_fit = summarize([1, *y])
            slope = (s @ np.log(y)) / (s @ s)
            assert log_fit["Lp"] == pytest.approx(-1.25/slope, rel=1e-13)


def test_short_segments_contribute_and_single_block_failure_does_not_veto_pool():
    # Average all 2**6 choices of independent left/right turns.
    # E[cos(angle difference)] = 0.65**s in each of the first three blocks.
    turns = np.indices((2,) * 6).reshape(6, -1).T
    angles = np.cumsum((2 * turns - 1) * np.arccos(.65), axis=1)
    angles = np.pad(angles, ((0, 0), (1, 0)))
    bonds = np.stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)], axis=-1)
    bent = np.pad(bonds.cumsum(axis=1), ((0, 0), (1, 1), (0, 0)))
    straight = np.zeros_like(bent)
    straight[:, :, 0] = np.arange(9)
    xyz = np.concatenate([bent, bent, bent, straight], axis=1)
    types = list(("A"*8 + "B")*4)
    result = Trajectory().compute_persistent_length_type(
        custom_types=types, positions=xyz, max_bond_sep=4, fit_max_s=3,
        fit_space="raw", use_pbc=False, device="cpu",
    )
    a = result["A"]
    assert [b["fit_valid"] for b in a["segment_diagnostics"]] == [True]*3 + [False]
    assert a["fit_valid"] and a["fit_reliable"] and a["fit_space"] == "raw"
    assert not result["B"]["fit_valid"]
    expected = (3*.65**np.arange(5) + 1)/4
    np.testing.assert_allclose(a["tangent_corr"], expected)
    assert a["Lp"] == pytest.approx(summarize(expected, fit_space="raw", fit_max_s=3)["Lp"]/1.25)


@pytest.mark.parametrize("kw", [{"fit_space": "auto"}, {"fit_max_s": 1}, {"fit_max_s": 2.5}])
def test_invalid_fit_options(kw):
    with pytest.raises(ValueError, match="fit_"):
        Analyzer.compute_tangent_correlation(np.zeros((2, 3)), device="cpu", **kw)
