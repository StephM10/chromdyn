#  * --------------------------------------------------------------------------- *
#  *                                  chromdyn                                   *
#  * --------------------------------------------------------------------------- *
#  * This is part of the chromdyn simulation toolkit released under MIT License. *
#  *                                                                             *
#  * Author: Sumitabha Brahmachari                                               *
#  * --------------------------------------------------------------------------- *

import numpy as np
import os
from pathlib import Path
from openmm.app import Topology
from .utilities import LogManager
from .topology import _read_contour_table, _topology_contours
from .traj_utils import Trajectory, _sorted_frame_keys, _orthorhombic_lengths
from scipy.linalg import toeplitz
from scipy.ndimage import median_filter, uniform_filter

# from sklearn.preprocessing import normalize
from scipy.spatial.distance import pdist, squareform
import h5py
from typing import Optional

from ._backend import (
    CUPY_AVAILABLE,
    cp,
    free_cupy_memory_pool,
    resolve_array_backend,
)


def _contact_contours(size, topology, source):
    """Resolve an explicit topology or the topology associated with a source file."""
    if topology is None and source is None:
        return None
    if not isinstance(topology, Topology):
        path = Path(topology if topology is not None else source)
        if path.suffix.lower() in {".cndb", ".h5", ".hdf5"} or h5py.is_hdf5(path):
            with h5py.File(path, "r") as handle:
                embedded = Trajectory._load_topology_from_h5(handle)
            if topology is not None and embedded is None:
                raise ValueError(f"No embedded topology in {path}")
            topology = embedded
        elif topology is not None:
            return _read_contour_table(path, size)
        if topology is None:
            sidecar = path.with_name("topology.txt")
            return _read_contour_table(sidecar, size) if sidecar.is_file() else None
    if topology.getNumAtoms() != size:
        raise ValueError("Topology atom count must match the contact matrix")
    return _topology_contours(topology)


def _contact_neighbor_indices(size, contours):
    if contours is None:
        # Historical matrix-only convention: include the endpoint bond, but
        # calibrate on the unwrapped second diagonal to reproduce old maps.
        i = np.arange(size - 1)
        return (np.append(i, 0), np.append(i + 1, size - 1)), (i[:-1], i[:-1] + 2)

    first, second = set(), set()
    for beads, closed in contours:
        first.update(zip(beads, beads[1:]))
        second.update(zip(beads, beads[2:]))
        if closed and len(beads) > 2:
            first.add((beads[0], beads[-1]))
            second.add((beads[0], beads[-2]))
            second.add((beads[1], beads[-1]))
    # Ring triangles have no second neighbors; four-bead rings have two.
    second.difference_update(first)
    return [np.asarray(sorted(pairs), dtype=np.intp).reshape(-1, 2).T for pairs in (first, second)]


class HiCManager:
    def __init__(
        self,
        logger=None,
    ):
        """
        HiCManager to handle Hi-C contact maps from file, array, or generate random.

        Inputs are passed to get_numpy_from_hic. Random maps have values in
        [0, 1), are symmetric, and exclude self contacts on the diagonal.
        """
        self.logger = logger or LogManager().get_logger(__name__)
        self.hic_map = None

    def _remove_neighbor(self, hicmap, k):
        offsets = [k] if isinstance(k, (int, np.integer)) else k
        if not isinstance(offsets, list) or any(not isinstance(i, (int, np.integer)) for i in offsets):
            raise ValueError("k must be an integer or a list of integers")
        res = np.array(hicmap, copy=True)
        for offset in offsets:
            offset = abs(offset)
            if offset >= len(res):
                continue
            rows = np.arange(len(res)-offset)
            res[rows, rows+offset] = 0
            res[rows+offset, rows] = 0
        return np.triu(res) + np.triu(res, k=1).T

    def filter_matrix(self, matrix, window_size=3, method="median", padding="wrap"):
        """
        Apply a sliding window filter (median or mean) to a matrix, keeping the same dimensions.

        Args:
            matrix (np.ndarray): Input 2D matrix (array).
            window_size (int or tuple): Size of the filtering window (e.g., 3 or (3, 3)).
            method (str): 'median' or 'mean' (average).
            padding (str): Padding mode for boundaries ('reflect', 'constant', 'nearest', 'mirror', 'wrap').

        Returns:
            np.ndarray: Filtered matrix with same dimensions.
        """
        if isinstance(window_size, int):
            window_size = (window_size, window_size)

        if method == "median":
            result = median_filter(matrix, size=window_size, mode=padding)
        elif method == "mean" or method == "average":
            result = uniform_filter(matrix, size=window_size, mode=padding)
        else:
            raise ValueError("Unsupported method. Choose 'median' or 'mean'.")

        return result

    def symmetric_l1_normalization(self, A):
        """
        Perform symmetric L1 normalization on a square symmetric matrix.

        Args:
            A (numpy.ndarray): Input symmetric matrix (NxN).

        Returns:
            numpy.ndarray: Symmetrically normalized matrix.
        """
        if not np.allclose(A, A.T):
            raise ValueError("Input matrix must be symmetric.")

        # Compute absolute row and column sums (same since A is symmetric)
        row_sums = np.nansum(np.abs(A), axis=1)  # Sum along rows
        col_sums = np.nansum(np.abs(A), axis=0)  # Sum along columns

        # Compute the normalization factor using sqrt of row and column sums product
        normalization_factors = np.sqrt(np.outer(row_sums, col_sums))

        # Normalize each element
        A_normalized = np.divide(
            A, normalization_factors, out=np.zeros_like(normalization_factors, dtype=float),
            where=normalization_factors != 0,
        )

        return A_normalized

    def get_flat_matrix(self, mat):
        """
        Return a symmetric matrix of means by genomic separation.

        Each upper diagonal contributes its mean to both mirrored diagonals.
        Integer counts are promoted to preserve fractional means.

        Returns:
            np.ndarray: Averaged Hi-C contact matrix.
        """
        mat = np.asarray(mat)
        if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
            raise ValueError("Expected a square contact matrix")
        dtype = mat.dtype if np.issubdtype(mat.dtype, np.inexact) else np.float64
        means = np.array([np.nanmean(mat.diagonal(k)) for k in range(len(mat))], dtype=dtype)
        # Supply both axes so the lower triangle mirrors the upper exactly.
        return toeplitz(means, means)

    def update_kth_neighbor(self, matrix, k, val):
        res = matrix.copy()
        n = matrix.shape[0]
        k = abs(k)
        idx = np.arange(n - k)
        res[idx, idx + k] = val
        res[idx + k, idx] = val
        return res

    def normalize_by_kth_neighbors(self, matrix, k):
        res = matrix / np.nanmean(np.diag(matrix, k=k))
        return res

    def normalize_hic(self, matrix, p2=0.5, *, topology=None):
        """Set contour neighbors to one and mean second-neighbor contact to p2.

        Supply an OpenMM Topology, a chromdyn topology table or a CNDB with
        embedded topology in matrix bead order. A text contact-map path also
        discovers topology.txt beside it. An array alone uses legacy indexing.
        """
        source = None
        if isinstance(matrix, (str, os.PathLike)):
            source = matrix
            matrix = self.get_numpy_from_hic(matrix)
        return self._normalize_contacts(matrix, p2, topology, source)

    def _normalize_contacts(self, matrix, p2, topology, source):
        matrix = np.asarray(matrix)
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("Expected a square contact matrix")
        if len(matrix) < 3:
            raise ValueError("Need second-neighbor contacts to normalize Hi-C")
        contours = _contact_contours(len(matrix), topology, source)
        (i, j), (u, v) = _contact_neighbor_indices(len(matrix), contours)
        if not len(u):
            raise ValueError("Topology has no within-chain second-neighbor pairs")
        # As in the historical reader, the upper triangle represents the map.
        values = matrix if contours is None else matrix.astype(np.float64, copy=False)
        res = np.triu(values, k=1)
        res += res.T
        res[i, j] = res[j, i] = 0
        res = self.symmetric_l1_normalization(res)
        second_neighbor_counts = np.mean(res[u, v])
        if not np.isfinite(second_neighbor_counts) or second_neighbor_counts <= 0:
            raise ValueError("Mean second-neighbor contact must be finite and positive")
        res *= p2 / second_neighbor_counts
        res[i, j] = res[j, i] = 1.0
        return res

    def get_numpy_from_hic(self, hicmap, skiprows=0, skipcols=0, *, seed=42):
        """
        Attempts to load or generate Hi-C map based on the type of input.

        Args:
            hicmap (str, np.ndarray, int): Hi-C data source.
            seed: Local random seed for a synthetic matrix requested by size.
        """

        if isinstance(hicmap, (str, os.PathLike)):
            if not os.fspath(hicmap).lower().endswith(".txt"):
                raise ValueError("Expected a .txt Hi-C file")
            if not isinstance(skipcols, (int, np.integer)) or skipcols < 0:
                raise ValueError("skipcols must be a nonnegative integer")
            if skipcols:
                table = np.loadtxt(hicmap, skiprows=skiprows, dtype=str, ndmin=2)
                if skipcols >= table.shape[1]:
                    raise ValueError("skipcols must leave at least one contact column")
                hic = table[:, skipcols:].astype(float)
            else:
                hic = np.loadtxt(hicmap, skiprows=skiprows, ndmin=2)
        elif isinstance(hicmap, np.ndarray):
            if hicmap.ndim != 2:
                raise ValueError("Hi-C array must be two-dimensional")
            hic = hicmap
        elif isinstance(hicmap, (int, np.integer)):
            if hicmap <= 0:
                raise ValueError("Hi-C map size must be positive")
            random_map = np.random.default_rng(seed).random(size=(hicmap, hicmap))
            hic = (random_map + random_map.T) / 2
            np.fill_diagonal(hic, 0)
        else:
            raise TypeError("Expected a .txt path, two-dimensional array, or positive integer")
        self.hic_map = hic
        self.logger.info("Loaded Hi-C map of shape %s", hic.shape)
        return hic

    def get_hic_map(self):
        """Returns the loaded Hi-C map."""
        return self.hic_map

    def get_shape(self):
        """Returns shape of the Hi-C map."""
        return self.hic_map.shape if self.hic_map is not None else None

    def get_Ps(self, hic):
        Ps = []
        Ps_std = []
        for ii in range(hic.shape[0]):
            Ps.append(np.nanmean(np.diag(hic, k=ii)))
            Ps_std.append(np.nanstd(np.diag(hic, k=ii)))
        # ax.errorbar(list(range(len(Ps))), Ps, yerr=Ps_std, fmt='.')
        return Ps, Ps_std

    def condense_matrix(self, matrix):
        N = matrix.shape[0]  # Original matrix size
        if N % 2 != 0:
            # raise ValueError("Matrix size must be divisible by 2")
            matrix = matrix[:-1, :-1]
            N = matrix.shape[0]

        n = N // 2  # New matrix size
        # Reshape the matrix into blocks of 2x2
        reshaped = matrix.reshape(n, 2, n, 2).swapaxes(1, 2)
        # Average over the last two axes to condense the blocks
        condensed_matrix = reshaped.mean(axis=(2, 3))

        return condensed_matrix

    def check_symmetric(self, a, rtol=1e-05, atol=1e-08):
        return np.allclose(a, a.T, rtol=rtol, atol=atol)

    def cndb_to_numpy(self, traj_file, skip_frames=1):
        self.logger.info("Loading trajectory ...")
        with h5py.File(traj_file, "r") as pos:
            keys = self._selected_frame_keys(pos, skip_frames)
            xyz = np.array([pos[key][...] for key in keys])
        self.logger.info(f"Trajectory shape: {xyz.shape}")
        return xyz

    @staticmethod
    def _selected_frame_keys(handle, stride):
        if not isinstance(stride, (int, np.integer)) or stride < 1:
            raise ValueError("skip_frames must be a positive integer")
        keys = _sorted_frame_keys(handle)[::stride]
        if not keys:
            raise ValueError("No trajectory frames found in CNDB file")
        return keys

    @staticmethod
    def _divide_into_subtraj(xyz, num_proc):
        return [chunk for chunk in np.array_split(xyz, num_proc) if len(chunk)]

    def _resolve_platform(self, platform):
        use_gpu, _ = resolve_array_backend(
            platform,
            cupy_available=CUPY_AVAILABLE,
            cupy_module=cp,
            logger=self.logger,
            warn_on_fallback=False,
        )
        return "CUDA" if use_gpu else "CPU"

    def gen_hic_from_cndb(
        self,
        traj_file,
        mu = 2.0,
        rc = 2.0,
        p=None,
        platform="CPU",
        parallel: bool = True,
        skip_frames=1,
        batch_size: Optional[int] = None,
        *,
        normalize=False,
        topology=None,
        p2=0.5,
        gpu_contact_function="tanh",
    ):
        """
        Generate a nonperiodic contact map from numerically sorted CNDB frames.
        `skip_frames` is an ordinal stride. The CPU reader streams one frame
        at a time, including when the legacy `parallel` argument is True.
        CUDA transfers up to `batch_size` frames at once (default at most 256).
        CUDA uses FP32 after host-side centering. gpu_contact_function="tanh"
        preserves the original formula. "sigmoid" reduces cancellation for
        rare contacts. CPU and CPU fallback retain their FP64 calculation.
        The cutoff `rc` uses the trajectory's coordinate units.
        Set `normalize=True` to normalize using an explicit topology, then the
        embedded CNDB topology, then an adjacent topology.txt, in that order.
        With no topology, normalization uses the historical matrix convention.
        """
        _check_gpu_contact_function(gpu_contact_function)
        platform = self._resolve_platform(platform)
        if platform.upper() == "CPU" and batch_size is not None:
            self.logger.warning(
                "`batch_size` is specified but `platform` is 'CPU'. The batching parameter will be ignored."
            )

        if platform.upper() == "CPU":
            if parallel:
                self.logger.warning(
                    "CPU HiC now streams CNDB frames to avoid OOM; multiprocessing is disabled for this path."
                )

            self.logger.info("Computing HiC serially on CPU with streaming CNDB reads...")
            hic = self._gen_hic_from_cndb_streaming(
                traj_file=traj_file,
                mu=mu,
                rc=rc,
                p=p,
                skip_frames=skip_frames,
            )
        else:
            self.logger.info("Computing HiC on CUDA platform with streaming CNDB reads...")
            hic = self._gen_hic_from_cndb_gpu_streaming(
                traj_file=traj_file,
                mu=mu,
                rc=rc,
                p=p,
                skip_frames=skip_frames,
                batch_size=batch_size,
                gpu_contact_function=gpu_contact_function,
            )
        self.logger.info(f"Generated HiC matrix of shape: {hic.shape}")
        return self._normalize_contacts(hic, p2, topology, traj_file) if normalize else hic

    def _gen_hic_from_cndb_streaming(
        self,
        traj_file,
        mu=2.0,
        rc=2.0,
        p=None,
        skip_frames=1,
        progress_interval=50000,
    ):
        self.logger.info("Streaming trajectory from CNDB ...")
        with h5py.File(traj_file, "r") as pos:
            frame_keys = self._selected_frame_keys(pos, skip_frames)
            n_beads = pos[frame_keys[0]].shape[0]
            hic = np.zeros((n_beads, n_beads), dtype=np.float64)

            for frame_count, frame_key in enumerate(frame_keys, start=1):
                frame = pos[frame_key][...]
                hic += _calc_prob(frame, mu, rc, p)
                if progress_interval and frame_count % progress_interval == 0:
                    self.logger.info(
                        f"Streaming HiC progress: {frame_count}/{len(frame_keys)} frames"
                    )

        hic /= len(frame_keys)
        self.logger.info(f"Trajectory frames processed: {len(frame_keys)}")
        return hic

    def _gen_hic_from_cndb_gpu_streaming(
        self,
        traj_file,
        mu=2.0,
        rc=2.0,
        p=None,
        skip_frames=1,
        batch_size: Optional[int] = None,
        gpu_contact_function="tanh",
    ):
        """Stream CNDB frames in batches to GPU without loading full trajectory."""
        if batch_size is not None and (not isinstance(batch_size, (int, np.integer)) or batch_size < 1):
            raise ValueError("batch_size must be a positive integer")
        with h5py.File(traj_file, "r") as pos:
            frame_keys = self._selected_frame_keys(pos, skip_frames)
            n_frames = len(frame_keys)
            n_beads = pos[frame_keys[0]].shape[0]
            chunk_size = min(n_frames, 256) if batch_size is None else int(batch_size)
            cumulative_prob = cp.zeros((n_beads, n_beads), dtype=cp.float32)
            diag_idx = cp.arange(n_beads)
            try:
                for start in range(0, n_frames, chunk_size):
                    batch_keys = frame_keys[start : start + chunk_size]
                    batch_np = np.empty((len(batch_keys), n_beads, 3), dtype=np.float64)
                    for idx, frame_key in enumerate(batch_keys):
                        batch_np[idx] = pos[frame_key][...]
                    _accumulate_hic_gpu_batch(
                        cumulative_prob, batch_np, mu, rc, p, None, diag_idx, gpu_contact_function
                    )
                    del batch_np
                hic_matrix = cp.asnumpy(cumulative_prob / n_frames)
            finally:
                del cumulative_prob, diag_idx
                _free_cupy_memory_pool()
        return hic_matrix

    # =========================================================================
    # PBC Hi-C Generation (Fixed: GPU Summation & Precision)
    # =========================================================================
    def gen_pbc_hic_from_cndb(
        self,
        traj_file,
        mu=2.0,
        rc=2.0,
        p=None,
        platform="CPU",
        parallel=True,
        skip_frames=1,
        batch_size=None,
        *,
        normalize=False,
        topology=None,
        p2=0.5,
        gpu_contact_function="tanh",
    ):
        """
        Generates a Hi-C matrix from a CNDB trajectory file using PBC (Minimum Image Convention)
        and a smooth probability function (Sigmoid/Power-law).

        It uses the standard Trajectory class to load data and box vectors.

        Args:
            traj_file (str): Path to .cndb file.
            mu (float): Steepness parameter for the sigmoid function.
            rc (float): Cutoff distance (nm) for the sigmoid transition.
            p (float, optional): Power-law exponent for r > rc. If None, uses sigmoid everywhere.
            platform (str): 'CPU' or 'CUDA'.
            parallel (bool): Use multiprocessing for CPU.
            skip_frames (int): Stride for reading frames.
            batch_size (int): Batch size for GPU calculation.
            gpu_contact_function: CUDA only. "tanh" (default) or "sigmoid"
                for weak contacts. Both preserve any power-law tail.
            normalize (bool): Apply the same topology-aware normalization as gen_hic_from_cndb.
            topology: Optional OpenMM topology or topology file overriding the CNDB.
            p2 (float): Target mean contact between second neighbors if normalized.
        """
        from .traj_utils import Trajectory

        _check_gpu_contact_function(gpu_contact_function)
        platform = self._resolve_platform(platform)
        self.logger.info(f"Computing PBC Hi-C with mu={mu}, rc={rc}, p={p}...")
        # --- CUDA Platform ---
        if platform == "CUDA":
            hic = self._gen_pbc_hic_from_cndb_gpu_streaming(
                traj_file=traj_file,
                mu=mu,
                rc=rc,
                p=p,
                skip_frames=skip_frames,
                batch_size=batch_size,
                gpu_contact_function=gpu_contact_function,
            )
            self.logger.info(f"Generated PBC HiC matrix of shape: {hic.shape}")
            return self._normalize_contacts(hic, p2, topology, traj_file) if normalize else hic

        traj = Trajectory(traj_file)
        try:
            if normalize and topology is None:
                topology = traj.topology
            xyz = traj.xyz(frames=[0, None, skip_frames])
            if not len(xyz):
                raise ValueError("No trajectory frames selected")
            boxes = None if traj.box_vectors is None else traj.box_vectors[::skip_frames]
            boxes = _contact_box_lengths(boxes, len(xyz))
        finally:
            traj.close()

        self.logger.info("Trajectory shape: %s", xyz.shape)

        import multiprocessing
        workers = min(multiprocessing.cpu_count(), 32, max(1, len(xyz) // 10)) if parallel else 1
        if workers == 1:
            hic = _calc_pbc_hic_cpu_serial(xyz, boxes, mu, rc, p)
        else:
            chunks = self._divide_into_subtraj(xyz, workers)
            box_chunks = [None] * len(chunks) if boxes is None else self._divide_into_subtraj(boxes, workers)
            args = [(chunk, box, mu, rc, p) for chunk, box in zip(chunks, box_chunks)]
            try:
                pool = multiprocessing.get_context("spawn").Pool(processes=workers)
            except (OSError, RuntimeError) as exc:
                self.logger.warning("Multiprocessing failed: %s. Falling back to serial.", exc)
                hic = _calc_pbc_hic_cpu_serial(xyz, boxes, mu, rc, p)
            else:
                # Reduce float64 sums in partition order; round once at the public boundary.
                total = np.zeros((xyz.shape[1], xyz.shape[1]), dtype=np.float64)
                with pool:
                    for partial in pool.imap(_wrap_calc_pbc, args):
                        total += partial
                hic = (total / len(xyz)).astype(np.float32)

        self.logger.info(f"Generated PBC HiC matrix of shape: {hic.shape}")
        return self._normalize_contacts(hic, p2, topology, traj_file) if normalize else hic

    def _gen_pbc_hic_from_cndb_gpu_streaming(
        self,
        traj_file,
        mu=2.0,
        rc=2.0,
        p=None,
        skip_frames=1,
        batch_size: Optional[int] = None,
        gpu_contact_function="tanh",
    ):
        """Stream CNDB frames and boxes in batches to GPU for PBC Hi-C."""
        from .traj_utils import Trajectory

        if batch_size is not None and (not isinstance(batch_size, (int, np.integer)) or batch_size < 1):
            raise ValueError("batch_size must be a positive integer")

        traj = Trajectory(traj_file)
        try:
            frame_positions = list(traj._frame_positions([0, None, skip_frames]))
            if not frame_positions:
                raise ValueError("No trajectory frames selected")
            n_frames = len(frame_positions)
            n_beads = traj.n_beads
            boxes = None if traj.box_vectors is None else traj.box_vectors[frame_positions]
            boxes_diag = _contact_box_lengths(boxes, n_frames)
            chunk_size = min(n_frames, 256) if batch_size is None else int(batch_size)
            cumulative_prob = cp.zeros((n_beads, n_beads), dtype=cp.float32)
            diag_idx = cp.arange(n_beads)
            try:
                for start in range(0, n_frames, chunk_size):
                    end = min(start + chunk_size, n_frames)
                    batch_pos = np.empty((end - start, n_beads, 3), dtype=np.float64)
                    for idx, frame_idx in enumerate(frame_positions[start:end]):
                        batch_pos[idx] = traj.cndb[traj.frame_keys[frame_idx]][...]
                    batch_box = None if boxes_diag is None else boxes_diag[start:end]
                    _accumulate_hic_gpu_batch(
                        cumulative_prob, batch_pos, mu, rc, p, batch_box, diag_idx, gpu_contact_function
                    )
                    del batch_pos
                return cp.asnumpy(cumulative_prob / n_frames)
            finally:
                del cumulative_prob, diag_idx
                _free_cupy_memory_pool()
        finally:
            traj.close()


def _calc_prob(data, mu, rc, p=None):
    """
    Calculates a Hi-C like contact probability matrix from 3D coordinate data.

    This modified version supports two modes:
    1. If 'p' is provided, it uses a hybrid model: a sigmoid function for distances
    less than or equal to rc, and a power-law decay for distances greater than rc.
    2. If 'p' is None, it uses only the sigmoid function for all distances.

    Args:
        data (np.ndarray): The input coordinate data, shape (N, 3).
        mu (float): Steepness parameter for the sigmoid function.
        rc (float): Cutoff distance for the sigmoid function.
        p (float, optional): The exponent for the power-law decay. If None,
                            only the sigmoid function is used. Defaults to None.

    Returns:
        np.ndarray: An N x N symmetric matrix of contact probabilities.
    """
    # Compute condensed distance matrix (upper triangle of the distance matrix)
    r = pdist(data, metric="euclidean")

    return squareform(_contact_probability(r, mu, rc, p))


def _contact_probability(r, mu, rc, p):
    prob = 0.5 * (1 + np.tanh(mu * (rc - r)))
    if p is not None:
        tail = r > rc
        prob[tail] = 0.5 * (rc / r[tail]) ** p
    return prob


def _free_cupy_memory_pool() -> None:
    free_cupy_memory_pool(cupy_available=CUPY_AVAILABLE, cupy_module=cp)


def _check_gpu_contact_function(name):
    if name not in ("tanh", "sigmoid"):
        raise ValueError("gpu_contact_function must be 'tanh' or 'sigmoid'")


def _center_gpu_frames(positions, boxes):
    """Reduce offsets before rounding, without modifying caller-owned data."""
    coords = np.asarray(positions, dtype=np.float64)
    if boxes is not None:
        # Anchor each frame to a bead before wrapping, so nearby beads on
        # opposite sides of a large box stay close in the FP32 representation.
        coords = coords - coords[:, :1, :]
        for frame, lengths in zip(coords, boxes):
            if lengths[0] > 0:
                frame -= lengths * np.rint(frame / lengths)
    return (coords - coords.mean(axis=1, keepdims=True)).astype(np.float32)


def _accumulate_hic_gpu_batch(
    cumulative_prob,
    batch_pos_np,
    mu,
    rc,
    p,
    batch_boxes_diag_np,
    diag_idx,
    gpu_contact_function,
) -> None:
    batch_pos = cp.asarray(_center_gpu_frames(batch_pos_np, batch_boxes_diag_np))
    mu, rc = cp.float32(mu), cp.float32(rc)
    batch_box = (
        cp.asarray(batch_boxes_diag_np, dtype=cp.float32)
        if batch_boxes_diag_np is not None
        else None
    )
    try:
        for j in range(batch_pos.shape[0]):
            pos = batch_pos[j]
            diff = pos[:, cp.newaxis, :] - pos[cp.newaxis, :, :]
            if batch_box is not None and batch_boxes_diag_np[j, 0] > 0:
                box = batch_box[j]
                diff -= box * cp.round(diff / box)
            r = cp.linalg.norm(diff, axis=-1)
            del diff
            x = mu * (rc - r)
            if gpu_contact_function == "tanh":
                prob = 0.5 * (1 + cp.tanh(x))
            else:
                # sigmoid(2x) avoids cancellation near tanh(x) == -1.
                # The exponent is nonpositive for both signs of x.
                e = cp.exp(-2 * cp.abs(x))
                prob = cp.where(x >= 0, 1.0, e) / (1.0 + e)
                del e
            del x
            if p is not None:
                tail = r > rc
                denominator = cp.where(tail, r, 1.0)
                prob = cp.where(tail, 0.5 * (rc / denominator) ** cp.float32(p), prob)
                del tail, denominator
            prob[diag_idx, diag_idx] = 0.0
            cumulative_prob += prob
            del r, prob
    finally:
        del batch_pos, batch_box


def _calc_HiC_from_traj_array_gpu(
    traj, mu, rc, p=None, boxes=None, batch_size=None, *, gpu_contact_function="tanh"
):
    """
    Fully vectorized Hi-C calculation on GPU using CuPy.
    Transfers only ``batch_size`` frames at a time to GPU and accumulates in float32.
    Handles both PBC (if boxes provided) and Non-PBC (if boxes is None).
    """
    _check_gpu_contact_function(gpu_contact_function)
    n_frames, n_beads, _ = traj.shape
    if n_frames == 0:
        raise ValueError("Trajectory must contain at least one frame")
    if batch_size is not None and (not isinstance(batch_size, (int, np.integer)) or batch_size < 1):
        raise ValueError("batch_size must be a positive integer")

    boxes_diag = _contact_box_lengths(boxes, n_frames)

    chunk_size = min(n_frames, 256) if batch_size is None else int(batch_size)
    cumulative_prob = cp.zeros((n_beads, n_beads), dtype=cp.float32)
    diag_idx = cp.arange(n_beads)

    # --- 2. Computation Loop (stream batches from host to GPU) ---
    try:
        for i in range(0, n_frames, chunk_size):
            end = min(i + chunk_size, n_frames)
            batch_box = None if boxes_diag is None else boxes_diag[i:end]
            _accumulate_hic_gpu_batch(
                cumulative_prob, traj[i:end], mu, rc, p, batch_box, diag_idx, gpu_contact_function
            )
        hic_matrix = cp.asnumpy(cumulative_prob / n_frames)
    finally:
        del cumulative_prob, diag_idx
        _free_cupy_memory_pool()

    return hic_matrix


# Function to wrap single-call processing (needed for Pool.map)
def _wrap_calc(subtraj_mu_rc_p):
    subtraj, mu, rc, p = subtraj_mu_rc_p
    return _calc_HiC_from_traj_array(subtraj, mu, rc, p).astype(np.float32)


def _wrap_calc_pbc(args):
    sub_xyz, sub_box, mu, rc, p = args
    return _pbc_contact_sum(sub_xyz, sub_box, mu, rc, p)


def _calc_HiC_from_traj_array(traj, mu, rc, p):
    if not len(traj):
        raise ValueError("Trajectory must contain at least one frame")
    total = np.zeros((traj.shape[1], traj.shape[1]))
    for snapshot in traj:
        total += _calc_prob(snapshot, mu, rc, p)
    return total / len(traj)


# =============================================================================
# Helper Functions (Fixed Precision and Logic)
# =============================================================================


def _contact_box_lengths(boxes, n_frames):
    """All-zero matrices are historical markers for individual nonperiodic frames."""
    if boxes is None:
        return None
    boxes = np.asarray(boxes)
    if boxes.shape != (n_frames, 3, 3):
        raise ValueError("Expected one 3x3 periodic box per frame")
    periodic = np.any(boxes != 0, axis=(1, 2))
    if not np.any(periodic):
        return None
    lengths = np.zeros((n_frames, 3))
    lengths[periodic] = _orthorhombic_lengths(boxes[periodic])
    return lengths


def _mic_distance(pos, box):
    """
    Calculates Euclidean distance matrix using Minimum Image Convention.
    Uses float64 for intermediate calculation to avoid precision artifacts.
    """
    # Ensure float64
    pos = np.asarray(pos, dtype=np.float64)
    L = _orthorhombic_lengths(box)

    diff = pos[:, np.newaxis, :] - pos[np.newaxis, :, :]

    # MIC correction
    # diff / L can be sensitive if L is small and diff is large
    diff -= L * np.round(diff / L)

    return np.linalg.norm(diff, axis=-1)


def _calc_pbc_hic_cpu_serial(traj, boxes, mu, rc, p):
    return (_pbc_contact_sum(traj, boxes, mu, rc, p) / len(traj)).astype(np.float32)


def _pbc_contact_sum(traj, boxes, mu, rc, p):
    n_beads = traj.shape[1]
    total_prob = np.zeros((n_beads, n_beads), dtype=np.float64)  # Accumulate in double

    for i in range(traj.shape[0]):
        if boxes is None or not np.any(boxes[i]):
            total_prob += _calc_prob(traj[i], mu, rc, p)
            continue
        r = _mic_distance(traj[i], boxes[i])

        prob = _contact_probability(r, mu, rc, p)

        np.fill_diagonal(prob, 0.0)
        total_prob += prob

    return total_prob
