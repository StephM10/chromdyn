import importlib

import numpy as np
import pytest

from chromdyn.optimization import EnergyLandscapeOptimizer


def test_nadam_matches_dozat_constant_momentum_reference(tmp_path):
    opt = EnergyLandscapeOptimizer(
        method="nadam",
        beta1=0.7,
        beta2=0.9,
        eta=0.01,
        epsilon=0,
        save_dir=str(tmp_path / "params"),
    )
    opt.phi_exp = np.zeros((1, 1))
    opt.init_optimization_params()
    # Dozat, Algorithm 8, mu_t=beta1. Golden values evaluated independently
    # with 50-digit Decimal arithmetic, including the t+1 bias correction.
    expected = [-0.01411764705882353, -0.026817512635088575, -0.02532649170736596]
    w = np.zeros((1, 1))
    for g, reference in zip([1.0, 2.0, -1.0], expected):
        w = opt.update_step(np.array([[g]]), w)
        np.testing.assert_allclose(w, [[reference]], rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("readonly", [False, True])
def test_optimization_does_not_modify_callers_contact_matrix(tmp_path, readonly):
    p = tmp_path / "hic.txt"
    np.savetxt(p, [[1.0, 0.5], [0.5, 1.0]])
    opt = EnergyLandscapeOptimizer(method="sgd", save_dir=str(tmp_path / "params"))
    opt.load_HiC(str(p))
    phi = np.array([[2.0, 3.0], [3.0, 4.0]])
    expected = phi.copy()
    if readonly:
        phi.flags.writeable = False
    opt.get_updated_params(np.zeros((2, 2)), phi)
    np.testing.assert_array_equal(phi, expected)


def test_importing_optimizer_does_not_construct_hic_manager(monkeypatch):
    import chromdyn.optimization as module
    from chromdyn import hic_utils

    def unexpected(*args, **kwargs):
        raise AssertionError("HiCManager constructed during import")

    try:
        with monkeypatch.context() as patch:
            patch.setattr(hic_utils, "HiCManager", unexpected)
            importlib.reload(module)
    finally:
        importlib.reload(module)


def test_nadam_resumes_moments_with_explicit_next_iteration(tmp_path):
    opts = dict(method="nadam", beta1=0.7, beta2=0.9, eta=0.01, epsilon=0)
    opt = EnergyLandscapeOptimizer(**opts, save_dir=str(tmp_path / "first"))
    opt.phi_exp = np.zeros((1, 1))
    opt.init_optimization_params()
    w = opt.update_step(np.array([[1.0]]), np.zeros((1, 1)))
    restored = EnergyLandscapeOptimizer(
        **opts, it=2, save_dir=str(tmp_path / "restored")
    )
    restored.set_optimization_params(str(tmp_path / "first" / "nadam_params_1.h5"))
    actual = restored.update_step(np.array([[2.0]]), w)
    expected = opt.update_step(np.array([[2.0]]), w)
    np.testing.assert_allclose(actual, expected, atol=1e-14)


def test_unknown_optimization_method_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Unsupported optimization method"):
        EnergyLandscapeOptimizer(method="bogus", save_dir=str(tmp_path / "bad"))

    opt = EnergyLandscapeOptimizer(method="sgd", save_dir=str(tmp_path / "ok"))
    with pytest.raises(ValueError, match="Unsupported optimization method"):
        opt.set_opt_method("bogus")


def test_switch_to_incompatible_moments_requires_explicit_restart(tmp_path):
    opt = EnergyLandscapeOptimizer(method="sgd", save_dir=tmp_path)
    opt.phi_exp = np.eye(2)
    opt.init_optimization_params()
    opt.update_step(np.ones((2, 2)), np.eye(2))
    with pytest.raises(ValueError, match="new optimizer"):
        opt.set_opt_method("adam")
    assert opt.method == "sgd"


def test_switch_before_first_update_initializes_missing_moments(tmp_path):
    opt = EnergyLandscapeOptimizer(method="sgd", save_dir=tmp_path)
    opt.phi_exp = np.eye(2)
    opt.init_optimization_params()
    opt.set_opt_method("adam")
    assert set(opt.opt_params) == {"m_dw", "v_dw"}
    assert np.isfinite(opt.update_step(np.ones((2, 2)), np.eye(2))).all()


def test_sgd_uses_the_entire_gradient_without_random_draws(tmp_path, monkeypatch):
    def unexpected(*args):
        pytest.fail("Full-gradient optimization must not consume random numbers")

    monkeypatch.setattr(np.random, "rand", unexpected)
    opt = EnergyLandscapeOptimizer(method="sgd", eta=.125, save_dir=tmp_path)
    opt.phi_exp = np.ones((3, 3))
    opt.init_optimization_params()
    grad = np.array([[1., 2., -3.], [2., 4., 5.], [-3., 5., 6.]])
    previous = np.eye(3)
    result = opt.update_step(grad, previous)
    np.testing.assert_array_equal(result, previous - .125 * grad)
    assert opt.t == 2 and (tmp_path / "sgd_params_1.h5").is_file()
    with pytest.raises(ValueError, match="Unsupported"):
        opt.set_opt_method("gd")


def test_sgd_uses_every_frame_at_fixed_parameters(tmp_path):
    import h5py
    from chromdyn.hic_utils import HiCManager

    # A 2-frame block and a 3-frame block with different contact probabilities.
    # Equal block weights, a missing tail or a random parameter mask change the answer.
    x = np.array([[0., d, 6.] for d in (1., 1., 2., 3., 4.)])
    path = tmp_path / "frames.cndb"
    with h5py.File(path, "w") as f:
        f["types"] = [b"A", b"A", b"A"]
        for key, coords in zip(("0", "2", "6", "10", "12"), x):
            f[key] = np.column_stack((coords, np.zeros((3, 2))))
    phi = HiCManager().gen_hic_from_cndb(path, parallel=False, mu=2., rc=2., skip_frames=1)
    distances = np.abs(x[:, :, None] - x[:, None, :])
    contacts = 0.5 * (1 + np.tanh(2. * (2. - distances)))
    weighted = (2 * contacts[:2].mean(axis=0) + 3 * contacts[2:].mean(axis=0)) / 5
    np.fill_diagonal(weighted, 0.)
    np.testing.assert_allclose(phi, weighted, atol=1e-14, rtol=1e-12)

    target = np.array([[0., .5, 0.], [.5, 0., .75], [0., .75, 0.]])
    hic = tmp_path / "contacts.txt"
    np.savetxt(hic, target)
    opt = EnergyLandscapeOptimizer(method="sgd", eta=.25, save_dir=tmp_path)
    opt.load_HiC(str(hic))
    result = opt.get_updated_params(np.zeros_like(target), phi)
    expected = .25 * (weighted - target)
    expected[0, 2] = expected[2, 0] = 0.  # Excluded by the experimental mask.
    np.testing.assert_allclose(result, expected, atol=1e-14, rtol=1e-12)
