import logging
import multiprocessing
import os
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from chromdyn.hic_utils import HiCManager
from chromdyn import hic_utils


def write_frames(path, count=21, padded=False):
    with h5py.File(path, "w") as f:
        f["types"] = np.array([b"A", b"A"])
        for i in range(count):
            distance = 0.5 if i < count - 1 else 4.0
            ds = f.create_dataset(
                f"{i:03d}" if padded else str(i), data=[[0.0, 0, 0], [distance, 0, 0]]
            )
            ds.attrs["box"] = np.eye(3) * 20


def manager():
    return HiCManager(logger=logging.getLogger(__name__))


def test_missing_gpu_falls_back_to_streaming_cpu(tmp_path, monkeypatch):
    p = tmp_path / "frames.cndb"
    write_frames(p, 3)
    monkeypatch.setattr(hic_utils, "CUPY_AVAILABLE", False)
    expected = manager().gen_hic_from_cndb(p, platform="CPU", parallel=False)
    actual = manager().gen_hic_from_cndb(p, platform="CUDA", parallel=False)
    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize("reason", ["no_device", "driver"])
def test_gpu_capability_failure_falls_back_to_cpu(tmp_path, monkeypatch, reason):
    p = tmp_path / "frames.cndb"
    write_frames(p, 3)

    class DriverError(RuntimeError):
        pass

    def devices():
        if reason == "driver":
            raise DriverError("driver unavailable")
        return 0

    runtime = SimpleNamespace(getDeviceCount=devices, CUDARuntimeError=DriverError)
    monkeypatch.setattr(hic_utils, "CUPY_AVAILABLE", True)
    monkeypatch.setattr(
        hic_utils,
        "cp",
        SimpleNamespace(cuda=SimpleNamespace(runtime=runtime)),
        raising=False,
    )
    expected = manager().gen_hic_from_cndb(p, platform="CPU", parallel=False)
    actual = manager().gen_hic_from_cndb(p, platform="CUDA", parallel=False)
    np.testing.assert_allclose(actual, expected)


def test_zero_padded_frame_keys_work_in_streaming_and_array_readers(tmp_path):
    p = tmp_path / "frames.cndb"
    write_frames(p, 3, padded=True)
    hm = manager()
    xyz = hm.cndb_to_numpy(p, skip_frames=2)
    assert xyz.shape == (2, 2, 3)
    result = hm.gen_hic_from_cndb(p, skip_frames=2, parallel=False)
    assert result[0, 1] == pytest.approx(
        np.mean([0.5 * (1 + np.tanh(3)), 0.5 * (1 + np.tanh(-4))])
    )


@pytest.mark.parametrize("power", [None, 3.0])
@pytest.mark.parametrize("parallel", [False, True])
def test_pbc_hic_includes_all_frames_and_excludes_self_contacts(
    tmp_path, monkeypatch, power, parallel
):
    p = tmp_path / "frames.cndb"
    write_frames(p)
    monkeypatch.setattr(multiprocessing, "cpu_count", lambda: 2)
    result = manager().gen_pbc_hic_from_cndb(
        p, platform="CPU", parallel=parallel, p=power
    )
    tail = 0.5 * (1 + np.tanh(-4)) if power is None else 0.5 * (2 / 4) ** power
    expected = (20 * 0.5 * (1 + np.tanh(3)) + tail) / 21
    np.testing.assert_allclose(np.diag(result), 0, atol=0)
    assert result[0, 1] == pytest.approx(expected, rel=2e-6)


def test_random_contact_map_is_symmetric_nonzero_and_has_zero_diagonal():
    result = manager().get_numpy_from_hic(8)
    assert result.shape == (8, 8)
    np.testing.assert_array_equal(result, result.T)
    np.testing.assert_array_equal(np.diag(result), 0)
    assert np.any(result > 0)
    assert np.all((0 <= result) & (result < 1))


def test_normalization_is_independent_of_excluded_diagonal_values():
    matrix = np.arange(36, dtype=float).reshape(6, 6) + 1
    matrix = matrix + matrix.T
    changed = matrix.copy()
    np.fill_diagonal(changed, 1000)
    hm = manager()
    np.testing.assert_allclose(hm.normalize_hic(changed), hm.normalize_hic(matrix))


def reference_normalization(matrix, first, second, p2):
    """Direct scalar reference with an explicit list of contour pairs."""
    from math import sqrt

    matrix = np.asarray(matrix, dtype=np.float64)
    n = len(matrix)
    first = {tuple(sorted(pair)) for pair in first}
    rows = [sum(abs(matrix[i, j]) for j in range(n)
                if i != j and tuple(sorted((i, j))) not in first) for i in range(n)]
    normalized = np.zeros((n, n))
    for i in range(n):
        for j in range(i):
            if (j, i) not in first and rows[i] and rows[j]:
                normalized[i, j] = normalized[j, i] = matrix[i, j] / sqrt(rows[i] * rows[j])
    normalized *= p2 / np.mean([normalized[i, j] for i, j in second])
    for i, j in first:
        normalized[i, j] = normalized[j, i] = 1
    return normalized


def mixed_chain_fixture(tmp_path):
    from chromdyn import TopologyGenerator
    from chromdyn.reporters import SaveStructure

    gen = TopologyGenerator()
    gen.gen_top([4, 5, 1], isRing=[1, 0, 0], chain_names=["ring", "linear", "single"])
    gen.save_top(tmp_path / "topology.txt")
    cndb = tmp_path / "trajectory.cndb"
    writer = SaveStructure(cndb, False, gen.topology)
    try:
        writer.saveFile["0"] = np.arange(30).reshape(10, 3) / 12.
        writer.saveFile["0"].attrs["box"] = np.diag([3., 4., 5.])
    finally:
        writer.close()
    first = [(0, 1), (1, 2), (2, 3), (0, 3), (4, 5), (5, 6), (6, 7), (7, 8)]
    second = [(0, 2), (1, 3), (4, 6), (5, 7), (6, 8)]
    return gen.topology, cndb, first, second


@pytest.mark.parametrize("source", ["object", "cndb", "table", "beside_text"])
def test_normalize_hic_uses_chain_topology(tmp_path, source):
    topology, cndb, first, second = mixed_chain_fixture(tmp_path)
    matrix = np.arange(100).reshape(10, 10) + 1.
    matrix += matrix.T.copy()
    before = matrix.copy()
    target = {"object": topology, "cndb": cndb, "table": tmp_path / "topology.txt"}
    if source == "beside_text":
        path = tmp_path / "contacts.txt"
        np.savetxt(path, matrix)
        result = manager().normalize_hic(path, p2=.37)
    else:
        result = manager().normalize_hic(matrix, p2=.37, topology=target[source])
    expected = reference_normalization(matrix, first, second, .37)
    np.testing.assert_allclose(result, expected, rtol=1e-13)
    np.testing.assert_array_equal(matrix, before)
    assert result[3, 4] != 1 and result[0, 9] != 1 and result[4, 8] != 1


@pytest.mark.parametrize("entry", ["gen_hic_from_cndb", "gen_pbc_hic_from_cndb"])
@pytest.mark.parametrize("device", ["CPU", "CUDA"])
def test_generated_hic_discovers_embedded_then_sidecar(tmp_path, entry, device):
    if device == "CUDA":
        if os.environ.get("CHROMDYN_TEST_GPU") != "1":
            pytest.skip("optional CUDA")
        if not pytest.importorskip("cupy").cuda.runtime.getDeviceCount():
            pytest.skip("No CUDA device")
    _, cndb, first, second = mixed_chain_fixture(tmp_path)
    # Historical text export without ring metadata describes one linear chain.
    table = tmp_path / "topology.txt"
    table.write_text("10\nID Name Type Loci Chain\n" +
                     "".join(f"{i+1} bead A L1 one\n" for i in reversed(range(10))))
    generate = getattr(manager(), entry)
    raw = generate(cndb, platform=device, parallel=False)
    options = dict(platform=device, parallel=False, normalize=True, p2=.4)
    np.testing.assert_allclose(generate(cndb, **options), reference_normalization(raw, first, second, .4),
                               rtol=1e-12)
    linear = reference_normalization(raw, [(i, i+1) for i in range(9)],
                                     [(i, i+2) for i in range(8)], .4)
    np.testing.assert_allclose(generate(cndb, topology=table, **options), linear)
    with h5py.File(cndb, "r+") as handle:
        del handle["topology"]
    np.testing.assert_allclose(generate(cndb, **options), linear)
    table.rename(tmp_path / "unrelated.txt")
    np.testing.assert_allclose(generate(cndb, **options), manager().normalize_hic(raw, p2=.4))


def test_normalization_checks_topology_and_requires_real_second_neighbors(tmp_path):
    from chromdyn import TopologyGenerator

    matrix = np.ones((4, 4))
    gen = TopologyGenerator()
    gen.gen_top([3, 1], isRing=[1, 0])
    with pytest.raises(ValueError, match="second"):
        manager().normalize_hic(matrix, topology=gen.topology)
    gen.gen_top([5])
    with pytest.raises(ValueError, match="bead|atom|size"):
        manager().normalize_hic(matrix, topology=gen.topology)
    table = tmp_path / "topology.txt"
    table.write_text("4\nID Name Type Loci Chain\n1 n A L1 a\n2 n A L2 a\n2 n B L1 b\n4 n B L2 b\n")
    with pytest.raises(ValueError, match="ID"):
        manager().normalize_hic(matrix, topology=table)
    with pytest.raises(FileNotFoundError):
        manager().normalize_hic(matrix, topology=tmp_path / "absent.txt")
    with h5py.File(tmp_path / "no-topology.cndb", "w") as handle:
        handle["0"] = np.zeros((4, 3))
    with pytest.raises(ValueError, match="embedded topology"):
        manager().normalize_hic(matrix, topology=tmp_path / "no-topology.cndb")
    table.write_text("4\nID Name Type Loci Chain\n" +
                     "".join(f"{i} n A L1 a\n" for i in range(4)) +
                     "# chromdyn contours [4]\n")
    matrix_path = tmp_path / "counts.txt"
    np.savetxt(matrix_path, matrix)
    with pytest.raises(ValueError, match="chain length"):
        manager().normalize_hic(matrix_path)


def test_legacy_matrix_only_matches_historical_first_and_second_pairs():
    matrix = np.arange(49, dtype=float).reshape(7, 7) + 1
    matrix += matrix.T.copy()
    expected = reference_normalization(matrix, [(i, i+1) for i in range(6)] + [(0, 6)],
                                       [(i, i+2) for i in range(5)], .5)
    np.testing.assert_allclose(manager().normalize_hic(matrix), expected, rtol=1e-13)


def test_two_three_bead_chains_do_not_fabricate_a_boundary_contact():
    from chromdyn import TopologyGenerator

    gen = TopologyGenerator()
    gen.gen_top([3, 3])
    raw = np.ones((6, 6))
    hm = manager()
    normalized = hm.normalize_hic(raw, p2=.5, topology=gen.topology)
    assert hm.normalize_hic(raw)[2, 3] == 1
    assert normalized[2, 3] == normalized[0, 5] == .5
    assert normalized[0, 2] == normalized[3, 5] == .5
    assert normalized[0, 1] == normalized[4, 5] == 1.


def test_historical_native_names_with_spaces_and_non_utf8_bytes(tmp_path):
    table = tmp_path / "old.txt"
    text = ["6", "ID Name Type Loci Chain"]
    for i in range(6):
        label = "polymère A" if i < 3 else "polymère B"
        residue = i % 3 + 1
        text.append(f"{i} {label}-L{residue}-1 long label L{residue} {label}")
    table.write_bytes("\n".join(text).encode("cp1252"))
    ref = reference_normalization(np.ones((6, 6)), [(0, 1), (1, 2), (3, 4), (4, 5)],
                                  [(0, 2), (3, 5)], .5)
    np.testing.assert_allclose(manager().normalize_hic(np.ones((6, 6)), topology=table), ref)


@pytest.mark.parametrize("offset", [0, 1])
def test_legacy_chain_table_aligns_shuffled_rows_by_bead_id(tmp_path, offset):
    matrix = np.arange(49, dtype=float).reshape(7, 7) + 1
    matrix += matrix.T.copy()
    table = tmp_path / "old.txt"
    table.write_text("7\nID Name Type Loci Chain\n" + "".join(
        f"{i+offset} bead A L1 {'a' if i % 2 == 0 else 'b'}\n" for i in reversed(range(7))))
    ref = reference_normalization(matrix, [(0, 2), (2, 4), (4, 6), (1, 3), (3, 5)],
                                  [(0, 4), (2, 6), (1, 5)], .5)
    np.testing.assert_allclose(manager().normalize_hic(matrix, topology=table), ref, rtol=1e-12)


def test_native_contours_with_repeated_chain_names_and_extra_crosslink(tmp_path):
    from chromdyn import TopologyGenerator

    gen = TopologyGenerator()
    gen.gen_top([5, 3], chain_names=["same chain"] * 2, isRing=[1, 0])
    atoms = list(gen.topology.atoms())
    gen.topology.addBond(atoms[4], atoms[5])
    table = tmp_path / "rings.txt"
    gen.save_top(table)
    matrix = np.arange(64, dtype=float).reshape(8, 8) + 1
    matrix += matrix.T.copy()
    expected = reference_normalization(
        matrix, [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4), (5, 6), (6, 7)],
        [(0, 2), (1, 3), (2, 4), (0, 3), (1, 4), (5, 7)], .5)
    for topology in (gen.topology, table):
        np.testing.assert_allclose(manager().normalize_hic(matrix, topology=topology), expected, rtol=1e-12)


@pytest.mark.skipif(
    os.environ.get("CHROMDYN_TEST_GPU") != "1", reason="optional local GPU parity"
)
def test_gpu_pbc_hic_matches_cpu(tmp_path):
    cp = pytest.importorskip("cupy")
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip("No CUDA device")
    p = tmp_path / "frames.cndb"
    write_frames(p)
    hm = manager()
    for power in [None, 3.0]:
        cpu = hm.gen_pbc_hic_from_cndb(p, platform="CPU", parallel=False, p=power)
        gpu = hm.gen_pbc_hic_from_cndb(p, platform="CUDA", batch_size=4, p=power)
        np.testing.assert_allclose(gpu, cpu, atol=1e-6)


def test_hic_map_and_shape_accessors_reflect_loaded_map(tmp_path):
    hm = manager()
    assert hm.get_hic_map() is None
    assert hm.get_shape() is None

    loaded = hm.get_numpy_from_hic(4)
    assert hm.get_hic_map() is loaded
    assert hm.get_shape() == (4, 4)

    txt = tmp_path / "hic.txt"
    np.savetxt(txt, [[0.0, 0.5], [0.5, 0.0]])
    loaded_txt = hm.get_numpy_from_hic(str(txt))
    assert hm.get_hic_map() is loaded_txt
    assert hm.get_shape() == (2, 2)


def test_text_hic_skips_multiple_columns_and_preserves_singleton_shape(tmp_path):
    source = tmp_path / "matrix.txt"
    source.write_text("id chr contact\na X 0.375\n")
    value = manager().get_numpy_from_hic(str(source), skiprows=1, skipcols=2)
    np.testing.assert_array_equal(value, [[0.375]])


def test_integer_contact_diagonal_averages_keep_fraction():
    mat = np.array([[0, 1, 0], [1, 0, 2], [0, 2, 0]])
    result = manager().get_flat_matrix(mat)
    assert result[0, 1] == result[2, 1] == 1.5


@pytest.mark.parametrize("dtype", [np.int32, np.float32, np.float64])
def test_flat_matrix_matches_upper_diagonal_means(dtype):
    rng = np.random.default_rng(42)
    # Deliberately asymmetric to check which triangle supplies the means.
    mat = rng.integers(0, 10, size=(16, 16)).astype(dtype)[::2, ::2]
    if np.issubdtype(dtype, np.floating):
        mat[1, 3] = np.nan
    means = np.array([np.nanmean(np.diag(mat, k)) for k in range(len(mat))])
    expected = means[np.abs(np.subtract.outer(np.arange(len(mat)), np.arange(len(mat))))]
    result = manager().get_flat_matrix(mat)
    assert result.dtype == expected.dtype
    np.testing.assert_array_equal(result, expected)


def test_flat_matrix_handles_empty_and_rejects_rectangular_input():
    assert manager().get_flat_matrix(np.empty((0, 0))).shape == (0, 0)
    with pytest.raises(ValueError, match="square"):
        manager().get_flat_matrix(np.ones((2, 3)))


def test_empty_contact_rows_do_not_poison_nonempty_rows():
    mat = np.ones((6, 6))
    mat[2, :] = mat[:, 2] = 0
    norm = manager().symmetric_l1_normalization(mat)
    assert np.all(np.isfinite(norm))
    np.testing.assert_array_equal(norm[2], 0)
    assert norm[0, 1] == pytest.approx(0.2)
    assert np.all(np.isfinite(manager().normalize_hic(mat)))
    with pytest.raises(ValueError, match="second"):
        manager().normalize_hic(np.zeros((6, 6)))


@pytest.mark.parametrize("device", ["CPU", "CUDA"])
def test_contacts_preserve_translations_and_real_box_sizes(tmp_path, device):
    if device == "CUDA":
        if os.environ.get("CHROMDYN_TEST_GPU") != "1":
            pytest.skip("optional CUDA")
        cp = pytest.importorskip("cupy")
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip("No CUDA device")
    hm = manager()
    path = tmp_path / "precision.cndb"
    with h5py.File(path, "w") as f:
        f["0"] = np.array([[1e8, 0., 0.], [1e8 + 2., 0., 0.]])
    options = dict(platform=device, parallel=False)
    assert hm.gen_hic_from_cndb(path, **options)[0, 1] == pytest.approx(0.5, abs=1e-12)
    with h5py.File(path, "r+") as f:
        f["0"][...] = [[0., 0., 0.], [999999.9, 0., 0.]]
    assert hm.gen_pbc_hic_from_cndb(path, **options)[0, 1] == pytest.approx(0.)
    with h5py.File(path, "r+") as f:
        f["0"].attrs["box"] = np.eye(3) * 1e6
    ref = 0.5 * (1 + np.tanh(2 * (2 - 0.1)))
    assert hm.gen_pbc_hic_from_cndb(path, **options)[0, 1] == pytest.approx(ref, abs=1e-6)


@pytest.mark.parametrize("seed,dtype,power", [(3, np.float32, None), (19, np.float64, 3.), (211, np.float64, None)])
@pytest.mark.parametrize("device", ["CPU", "CUDA"])
def test_contact_maps_match_independent_scalar_reference(tmp_path, seed, dtype, power, device):
    import math

    if device == "CUDA":
        if os.environ.get("CHROMDYN_TEST_GPU") != "1":
            pytest.skip("optional CUDA")
        cp = pytest.importorskip("cupy")
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip("No CUDA device")
    rng = np.random.default_rng(seed)
    frames = rng.uniform(-12, 12, size=(5, 6, 3)).astype(dtype)
    frames[0, 1] = frames[0, 0]
    periods = np.array([8., 10., 12.])
    path = tmp_path / "reference.cndb"
    with h5py.File(path, "w") as handle:
        for k, frame in enumerate(frames):
            handle[str(3*k)] = frame
            handle[str(3*k)].attrs["box"] = np.diag(periods) if k != 2 else np.zeros((3, 3))

    for periodic in (False, True):
        expected = np.zeros((6, 6))
        for k in (0, 2, 4):
            for i in range(6):
                for j in range(i):
                    delta = frames[k, i].astype(float) - frames[k, j]
                    if periodic and k != 2:
                        delta = (delta + periods / 2) % periods - periods / 2
                    r = math.hypot(*delta)
                    prob = (0.5 * (2/r)**power if power is not None and r > 2 else
                            0.5 * (1 + math.tanh(2 * (2-r))))
                    expected[i, j] += prob / 3
        expected += expected.T.copy()
        hm = manager()
        entry = hm.gen_pbc_hic_from_cndb if periodic else hm.gen_hic_from_cndb
        actual = entry(path, platform=device, parallel=False, skip_frames=2, p=power)
        if periodic and device == "CPU":
            # The public CPU PBC matrix is rounded to float32 once.
            expected = expected.astype(np.float32)
        if device == "CUDA":
            assert actual.dtype == np.float32
            np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=1e-6)
        else:
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)
        np.testing.assert_array_equal(np.diag(actual), 0)


def test_signed_neighbor_offset_is_symmetric():
    matrix = np.eye(3)
    result = manager().update_kth_neighbor(matrix, -1, 5.)
    np.testing.assert_array_equal(result, [[1, 5, 0], [5, 1, 5], [0, 5, 1]])
    np.testing.assert_array_equal(matrix, np.eye(3))


def test_random_hic_has_a_replayable_local_seed():
    a = manager().get_numpy_from_hic(8)
    np.testing.assert_array_equal(a, manager().get_numpy_from_hic(8))
    assert not np.array_equal(a, manager().get_numpy_from_hic(8, seed=847))

@pytest.mark.parametrize("periodic", [False, True])
def test_gpu_contact_function_validated_before_fallback(periodic):
    hm = manager()
    entry = hm.gen_pbc_hic_from_cndb if periodic else hm.gen_hic_from_cndb
    with pytest.raises(ValueError, match="gpu_contact_function"):
        entry("missing.cndb", platform="CUDA", gpu_contact_function="unknown")


def test_cuda_sigmoid_resolves_rare_contacts():
    if os.environ.get("CHROMDYN_TEST_GPU") != "1":
        pytest.skip("optional CUDA")
    cp = pytest.importorskip("cupy")
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip("No CUDA device")
    target = 1e-6
    distance = 2 + np.log(1 / target - 1) / 4
    # Symmetric coordinates isolate probability rounding from coordinate rounding.
    xyz = np.zeros((1, 4, 3))
    xyz[0, :, 0] = [-distance / 2, distance / 2, -1000., 1000.]
    calc = hic_utils._calc_HiC_from_traj_array_gpu
    default = calc(xyz, 2., 2.)
    np.testing.assert_array_equal(default, calc(xyz, 2., 2., gpu_contact_function="tanh"))
    stable = calc(xyz, 2., 2., gpu_contact_function="sigmoid")
    assert stable.dtype == np.float32
    assert stable[0, 1] == pytest.approx(target, rel=3e-6, abs=0)
    assert stable[0, 2] == 0
    np.testing.assert_array_equal(stable, stable.T)
    np.testing.assert_array_equal(np.diag(stable), 0)
