#  * --------------------------------------------------------------------------- *
#  *                                  chromdyn                                   *
#  * --------------------------------------------------------------------------- *
#  * This is part of the chromdyn simulation toolkit released under MIT License. *
#  *                                                                             *
#  * Author: Sumitabha Brahmachari                                               *
#  * --------------------------------------------------------------------------- *

from __future__ import annotations
import logging
from multiprocessing import Pool, cpu_count
from typing import Dict, Union, List, Optional, Tuple
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.fft import next_fast_len, rfft as sp_rfft, irfft as sp_irfft
import h5py
import os
import openmm.unit as unit
from openmm.app import Topology, Element
from collections import defaultdict
from itertools import combinations_with_replacement
from ._backend import (
    CUPY_AVAILABLE,
    cp,
    free_cupy_memory_pool,
    resolve_array_backend,
)

logger = logging.getLogger(__name__)


def _type_result_labels(labels):
    """Reserve the whole-system key only in flat per-type result dictionaries."""
    labels = np.asarray(labels)
    if any(label in ("general", b"general") for label in labels):
        raise ValueError(
            "'general' is reserved for whole-system results. "
            "Rename the bead type in the analysis input."
        )
    return labels


class Analyzer:
    """
    Analyzer for geometric/topological properties of curves:
    - Writhe of a single curve
    - Writhe between two curves
    - Writhe along a trajectory
    - Radius of gyration (RG)
    """

    @staticmethod
    def _empty_persistent_length_fit(fit_space="log") -> dict:
        """Return a consistent payload for fits without valid uncertainty."""
        return {
            'fit_space': fit_space,
            'fit_valid': False,
            'Lp': np.nan,
            'Lp_se': np.nan,
            'Lp_ci95': (np.nan, np.nan),
            'fit_slope': np.nan,
            'fit_slope_se': np.nan,
            'fit_cov': np.array([[np.nan]]),
            'fit_n_points': 0,
            'fit_separations': np.empty(0, dtype=int),
            'first_zero_s': np.nan,
            'first_zero_length': np.nan,
            'r_squared': np.nan,
        }

    @staticmethod
    def _fit_persistent_length_from_corr(
        tangent_corr: np.ndarray,
        mean_bond_length: float,
        min_fit_points: int = 10,
        corr_threshold: float = 0.01,
        *,
        fit_space: str = "log",
        fit_max_s: Optional[int] = None,
    ) -> dict:
        """
        Fit persistent length from tangent correlation and propagate fit uncertainty.

        Fit exp(slope * s) at consecutive initial separations above
        corr_threshold. Minimize residuals in log(C) or C itself. The
        optional fit_max_s limits the regression only. Keep the historical
        min_fit_points argument for callers that supplied it positionally.

        Independently interpolate the first zero of C(s) on its original
        scale. Return NaN if the measured curve ends or has a gap before then.
        """
        corr = np.asarray(tangent_corr, dtype=float)
        if corr.ndim != 1:
            raise ValueError("Expected a one-dimensional tangent correlation.")
        if not np.isfinite(corr_threshold) or corr_threshold < 0:
            raise ValueError("corr_threshold must be finite and nonnegative.")

        if fit_space not in ("log", "raw"):
            raise ValueError("fit_space must be 'log' or 'raw'")
        if fit_max_s is not None and (
            not isinstance(fit_max_s, (int, np.integer)) or fit_max_s < 2
        ):
            raise ValueError("fit_max_s must be an integer >= 2 or None")

        result = Analyzer._empty_persistent_length_fit(fit_space)
        if not corr.size or not np.isfinite(corr[0]) or corr[0] <= 0:
            return result

        # A subthreshold but still positive sample is valid for finding a zero.
        # Never interpolate across missing samples.
        gaps = np.flatnonzero(~np.isfinite(corr))
        if gaps.size:
            corr = corr[:gaps[0]]
        crossings = np.flatnonzero(corr <= 0)
        if crossings.size:
            j = crossings[0]
            s0 = (j - 1) + corr[j - 1] / (corr[j - 1] - corr[j])
            result['first_zero_s'] = float(s0)
            result['first_zero_length'] = float(s0 * mean_bond_length)

        stop = np.flatnonzero(corr[1:] <= corr_threshold)
        n_fit = int(stop[0]) if stop.size else corr.size - 1
        if fit_max_s is not None:
            n_fit = min(n_fit, int(fit_max_s))
        s_fit = np.arange(1, n_fit + 1)
        result['fit_separations'] = s_fit
        result['fit_n_points'] = n_fit
        if n_fit < 2 or not np.isfinite(mean_bond_length) or mean_bond_length <= 0:
            return result

        values = corr[1:n_fit + 1]
        if fit_space == "log":
            target = np.log(values)
            slope = np.dot(s_fit, target) / np.dot(s_fit, s_fit)
            predicted = slope * s_fit
            jac = s_fit
        else:
            target = values

            # Solve d(SSE)/da = 0 for C(s) = exp(a*s). At the lower
            # bracket every prediction is below the smallest observation.
            def gradient(a):
                model = np.exp(a * s_fit)
                return np.dot(s_fit * model, model - target)

            if gradient(0.) <= 0:
                return result
            slope = brentq(gradient, np.log(target.min()) - 1., 0., xtol=1e-15)
            predicted = np.exp(slope * s_fit)
            jac = s_fit * predicted

        result['fit_slope'] = slope
        if not np.isfinite(slope) or slope >= 0:
            return result
        Lp = -mean_bond_length / slope
        if not np.isfinite(Lp) or Lp <= 0:
            return result

        ss_res = np.sum((target - predicted)**2)
        ss_tot = np.sum((target - target.mean())**2)
        r_squared = 1 - ss_res / ss_tot if np.ptp(target) > 0 and ss_tot > 0 else np.nan

        # One fitted parameter. This local covariance describes residual
        # scatter, not the uncertainty between independent trajectories.
        slope_var = ss_res / (n_fit - 1) / np.dot(jac, jac)
        slope_se = np.sqrt(slope_var)
        Lp_se = Lp * slope_se / abs(slope)
        Lp_ci95 = (Lp - 1.96 * Lp_se, Lp + 1.96 * Lp_se)

        result.update(
            {
                'fit_valid': True,
                'Lp': Lp,
                'Lp_se': Lp_se,
                'Lp_ci95': Lp_ci95,
                'fit_slope_se': slope_se,
                'fit_cov': np.array([[slope_var]]),
                'r_squared': r_squared,
            }
        )
        return result

    @staticmethod
    def _segment_solid_angle(
        p1: np.ndarray,
        p2: np.ndarray,
        q1: np.ndarray,
        q2: np.ndarray,
    ) -> float:
        r13, r14 = q1 - p1, q2 - p1
        r23, r24 = q1 - p2, q2 - p2

        n1 = np.cross(r13, r14)
        n2 = np.cross(r14, r24)
        n3 = np.cross(r24, r23)
        n4 = np.cross(r23, r13)

        n1 /= np.linalg.norm(n1)
        n2 /= np.linalg.norm(n2)
        n3 /= np.linalg.norm(n3)
        n4 /= np.linalg.norm(n4)

        angles = np.arcsin(
            [
                np.clip(np.dot(n1, n2), -1, 1),
                np.clip(np.dot(n2, n3), -1, 1),
                np.clip(np.dot(n3, n4), -1, 1),
                np.clip(np.dot(n4, n1), -1, 1),
            ]
        )

        omega_star = np.sum(angles)
        sign = np.sign(np.dot(np.cross(q2 - q1, p2 - p1), r13))

        return float((omega_star / (4 * np.pi)) * sign)

    @staticmethod
    def _segment_solid_angle_batch(
        p1: np.ndarray,
        p2: np.ndarray,
        q1: np.ndarray,
        q2: np.ndarray,
    ) -> np.ndarray:
        """Vectorized Gauss linking solid angle for batches of segment pairs."""
        r13 = q1 - p1
        r14 = q2 - p1
        r23 = q1 - p2
        r24 = q2 - p2

        n1 = np.cross(r13, r14)
        n2 = np.cross(r14, r24)
        n3 = np.cross(r24, r23)
        n4 = np.cross(r23, r13)

        norm1 = np.linalg.norm(n1, axis=-1, keepdims=True)
        norm2 = np.linalg.norm(n2, axis=-1, keepdims=True)
        norm3 = np.linalg.norm(n3, axis=-1, keepdims=True)
        norm4 = np.linalg.norm(n4, axis=-1, keepdims=True)

        valid = (
            (norm1[..., 0] > 0)
            & (norm2[..., 0] > 0)
            & (norm3[..., 0] > 0)
            & (norm4[..., 0] > 0)
        )

        n1_u = np.divide(n1, norm1, out=np.zeros_like(n1), where=norm1 > 0)
        n2_u = np.divide(n2, norm2, out=np.zeros_like(n2), where=norm2 > 0)
        n3_u = np.divide(n3, norm3, out=np.zeros_like(n3), where=norm3 > 0)
        n4_u = np.divide(n4, norm4, out=np.zeros_like(n4), where=norm4 > 0)

        d12 = np.clip(np.einsum("...i,...i->...", n1_u, n2_u), -1.0, 1.0)
        d23 = np.clip(np.einsum("...i,...i->...", n2_u, n3_u), -1.0, 1.0)
        d34 = np.clip(np.einsum("...i,...i->...", n3_u, n4_u), -1.0, 1.0)
        d41 = np.clip(np.einsum("...i,...i->...", n4_u, n1_u), -1.0, 1.0)

        omega_star = (
            np.arcsin(d12) + np.arcsin(d23) + np.arcsin(d34) + np.arcsin(d41)
        )
        sign = np.sign(np.einsum("...i,...i->...", np.cross(q2 - q1, p2 - p1), r13))
        result = (omega_star / (4.0 * np.pi)) * sign
        return np.where(valid, result, 0.0)

    @staticmethod
    def _finite_writhe_coordinates(coords):
        coords = np.asarray(coords)
        if not np.all(np.isfinite(coords)):
            raise ValueError("Writhe coordinates must be finite")
        if np.issubdtype(coords.dtype, np.integer):
            coords = coords.astype(np.float64)
        return coords

    @classmethod
    def _compute_writhe_single_curve_legacy(
        cls,
        coords: np.ndarray,
        closed: bool = True,
    ) -> float:
        N = len(coords)
        if N == 0:
            return 0.0
        if closed:
            coords = np.vstack((coords, coords[0]))  # Close the loop
        n_seg = N if closed else max(N - 1, 0)

        writhe = 0.0
        for i in range(n_seg):
            for j in range(i + 1, n_seg):
                if abs(i - j) > 1 and not (closed and {i, j} == {0, n_seg - 1}):
                    writhe += cls._segment_solid_angle(
                        coords[i], coords[i + 1], coords[j], coords[j + 1]
                    )
        return float(writhe)

    @classmethod
    def _compute_writhe_single_curve_vectorized(
        cls,
        coords: np.ndarray,
        closed: bool = True,
        block_size: int = 128,
    ) -> float:
        coords = np.asarray(coords, dtype=np.float64)
        N = len(coords)
        n_seg = N if closed else max(N - 1, 0)
        if n_seg < 3:
            return 0.0

        p1 = coords[:n_seg]
        p2 = np.roll(coords, -1, axis=0)[:n_seg] if closed else coords[1 : n_seg + 1]

        writhe = 0.0
        for i0 in range(0, n_seg, block_size):
            i1 = min(i0 + block_size, n_seg)
            i_idx = np.arange(i0, i1)[:, None]
            for j0 in range(i0, n_seg, block_size):
                j1 = min(j0 + block_size, n_seg)
                j_idx = np.arange(j0, j1)[None, :]
                mask = (j_idx - i_idx) > 1
                if closed:
                    mask &= ~((i_idx == 0) & (j_idx == n_seg - 1))
                ii, jj = np.nonzero(mask)
                if ii.size == 0:
                    continue
                pair_vals = cls._segment_solid_angle_batch(
                    p1[i0 + ii], p2[i0 + ii], p1[j0 + jj], p2[j0 + jj]
                )
                writhe += float(np.sum(pair_vals))
        return float(writhe)

    @classmethod
    def compute_writhe_single_curve(
        cls,
        coords: np.ndarray,
        closed: bool = True,
        method: str = "vectorized",
    ) -> float:
        coords = cls._finite_writhe_coordinates(coords)
        if method == "vectorized":
            return cls._compute_writhe_single_curve_vectorized(coords, closed=closed)
        if method == "legacy":
            return cls._compute_writhe_single_curve_legacy(coords, closed=closed)
        raise ValueError("method must be 'vectorized' or 'legacy'")

    @classmethod
    def _compute_writhe_between_curves_legacy(
        cls,
        curve1: np.ndarray,
        curve2: np.ndarray,
    ) -> float:
        N, M = len(curve1), len(curve2)
        if not N or not M:
            return 0.0
        curve1_closed = np.vstack([curve1, curve1[0]])
        curve2_closed = np.vstack([curve2, curve2[0]])

        writhe = 0.0
        for i in range(N):
            for j in range(M):
                writhe += cls._segment_solid_angle(
                    curve1_closed[i],
                    curve1_closed[i + 1],
                    curve2_closed[j],
                    curve2_closed[j + 1],
                )

        return float(writhe)

    @classmethod
    def _compute_writhe_between_curves_vectorized(
        cls,
        curve1: np.ndarray,
        curve2: np.ndarray,
        block_size: int = 128,
    ) -> float:
        curve1 = np.asarray(curve1, dtype=np.float64)
        curve2 = np.asarray(curve2, dtype=np.float64)
        N, M = len(curve1), len(curve2)
        if N == 0 or M == 0:
            return 0.0

        p1 = curve1
        p2 = np.roll(curve1, -1, axis=0)
        q1 = curve2
        q2 = np.roll(curve2, -1, axis=0)

        writhe = 0.0
        for i0 in range(0, N, block_size):
            i1 = min(i0 + block_size, N)
            for j0 in range(0, M, block_size):
                j1 = min(j0 + block_size, M)
                pair_vals = cls._segment_solid_angle_batch(
                    p1[i0:i1][:, None, :],
                    p2[i0:i1][:, None, :],
                    q1[j0:j1][None, :, :],
                    q2[j0:j1][None, :, :],
                )
                writhe += float(np.sum(pair_vals))
        return float(writhe)

    @classmethod
    def compute_writhe_between_curves(
        cls,
        curve1: np.ndarray,
        curve2: np.ndarray,
        method: str = "vectorized",
    ) -> float:
        """
        Computes the writhe between two closed curves (curve1 and curve2).

        Parameters
        ----------
        curve1, curve2 : ndarray of shape (N, 3) and (M, 3)
            Points defining the closed curves C1 and C2.
        method : {'vectorized', 'legacy'}, default 'vectorized'
            Computation implementation to use.

        Returns
        -------
        float
            The computed writhe between the two curves.
        """
        curve1 = cls._finite_writhe_coordinates(curve1)
        curve2 = cls._finite_writhe_coordinates(curve2)
        if method == "vectorized":
            return cls._compute_writhe_between_curves_vectorized(curve1, curve2)
        if method == "legacy":
            return cls._compute_writhe_between_curves_legacy(curve1, curve2)
        raise ValueError("method must be 'vectorized' or 'legacy'")

    @classmethod
    def compute_writhe_trajectory(
        cls,
        trajectory: np.ndarray,
        closed: bool = True,
        processes: Optional[int] = None,
        method: str = "vectorized",
    ) -> List[float]:
        if method not in {"vectorized", "legacy"}:
            raise ValueError("method must be 'vectorized' or 'legacy'")
        trajectory = cls._finite_writhe_coordinates(trajectory)
        if processes is None:
            processes = max(cpu_count() - 1, 1)
        if not isinstance(processes, (int, np.integer)) or processes < 1:
            raise ValueError("processes must be a positive integer")
        workers = min(processes, len(trajectory))
        if workers <= 1:
            return [cls.compute_writhe_single_curve(frame, closed, method) for frame in trajectory]
        with Pool(workers) as pool:
            return pool.starmap(cls.compute_writhe_single_curve,
                                ((frame, closed, method) for frame in trajectory))

    @staticmethod
    def compute_RG(
        positions: np.ndarray, 
        return_components: bool = False,
        bead_masses: Optional[np.ndarray] = None,
        print_choice: bool = False,
    ) -> Union[float, np.ndarray, Tuple]:
        """
        Calculates the Radius of Gyration (Rg).

        Args:
            positions: Coordinates array of shape (N, 3) or (T, N, 3).
            return_components: If True, returns a tuple (rg_total, rg_xyz).
                               rg_xyz will contain [rg_x, rg_y, rg_z].
            bead_masses: Optional array of bead masses for mass-weighted Rg.
        """
        # receive traj.xyz() as positions
        positions = np.asarray(positions)

        # 1. Handle masses and log choice
        if bead_masses is not None:
            masses = np.asarray(bead_masses)
            if print_choice:
                logger.info("Computing mass-weighted Radius of Gyration")
        else:
            masses = np.ones(positions.shape[-2])
            if print_choice:
                logger.info("Computing geometric Radius of Gyration (uniform mass)")

        # ---------------------------------------------------------
        # Case 1: Single Frame (N, 3)
        # ---------------------------------------------------------
        if positions.ndim == 2:
            # 1. Calculate Center of Mass
            center_of_mass = np.average(positions, axis=0, weights=masses)

            # 2. Calculate squared deviations for each dimension (x, y, z) separately
            # Shape remains (N, 3) here
            sq_deviations = (positions - center_of_mass) ** 2

            # 3. Average over particles (N) to get squared Rg components
            # Shape becomes (3,) -> [Rgx^2, Rgy^2, Rgz^2]
            rg_sq_components = np.average(sq_deviations, axis=0, weights=masses)

            # 4. Calculate Total Rg
            # Rg = sqrt(Rgx^2 + Rgy^2 + Rgz^2)
            rg_total = float(np.sqrt(np.sum(rg_sq_components)))

            if return_components:
                rg_xyz = np.sqrt(rg_sq_components)  # Shape (3,)
                return rg_total, rg_xyz
            else:
                return rg_total

        # ---------------------------------------------------------
        # Case 2: Trajectory (T, N, 3)
        # ---------------------------------------------------------
        elif positions.ndim == 3:
            # 1. Calculate Centers of Mass
            # Shape (T, 3)
            centers_of_mass = np.average(positions, axis=1, weights=masses)

            # 2. Calculate squared deviations
            # Use broadcasting: (T, N, 3) - (T, 1, 3)
            sq_deviations = (positions - centers_of_mass[:, None, :]) ** 2

            # 3. Average over particles (axis 1) to get squared Rg components
            # Shape becomes (T, 3)
            rg_sq_components = np.average(sq_deviations, axis=1, weights=masses)

            # 4. Calculate Total Rg per frame
            # Sum over xyz (axis 1 of the component array), then sqrt
            # Shape (T,)
            rg_total = np.sqrt(np.sum(rg_sq_components, axis=1))

            if return_components:
                rg_xyz = np.sqrt(rg_sq_components)  # Shape (T, 3)
                return rg_total, rg_xyz
            else:
                return rg_total

        else:
            raise ValueError(
                f"positions must have shape (N, 3) or (T, N, 3), got {positions.shape}"
            )

    @staticmethod
    def compute_tangent_correlation(
        positions: np.ndarray,
        max_s: Optional[int] = None,
        bond_indices: Optional[np.ndarray] = None,
        device: str = 'auto',
        box_vectors: Optional[np.ndarray] = None,
        *,
        fit_space: str = "log",
        fit_max_s: Optional[int] = None,
    ) -> dict:
        R"""
        Compute the tangent-tangent correlation function and estimate persistent length.

        The tangent correlation function is defined as:
            C(s) = <û_i · û_{i+s}>
        where û_i is the unit tangent (bond) vector between bead i and i+1,
        and s is the bond index separation.

        For a Worm-Like Chain (WLC) model, C(s) = exp(-s·b / Lp),
        where b is the mean bond length and Lp is the persistent length.

        Parameters
        ----------
        positions : np.ndarray
            Coordinates array of shape (N, 3) for a single frame,
            or (T, N, 3) for a trajectory.
        max_s : int, optional
            Maximum measured separation. Default to half the bond count
            (at most 200). Explicit values cannot exceed n_bonds - 1.
        fit_space : {"log", "raw"}
            Minimize squared residuals of log(C) (default) or C. Both use
            C(s) = exp(slope*s) and the same initial positive window.
        fit_max_s : int, optional
            Inclusive upper limit on fitted steps, at least two. The full
            measured range remains available for the first zero.
        bond_indices : np.ndarray, optional
            If provided, only these bond indices (into the full bond array)
            are used. This allows computing tangent correlations for a
            *subset* of bonds (e.g., within a contiguous type segment).
            Bond index i corresponds to the vector r_{i+1} - r_i.
        device : str, default ``'auto'``
            Auto selects CuPy when a CUDA device is available, otherwise NumPy.
            The final Lp fit is always performed on CPU.
        box_vectors : np.ndarray, optional
            Periodic box vectors to apply Minimum Image Convention (MIC)
            for bond vectors. Shape ``(3,)``, ``(3, 3)``, or ``(T, 3, 3)``.

        Returns
        -------
        dict
            'tangent_corr'    : np.ndarray of shape (max_s + 1,)
                                C(s) for s = 0, 1, ..., max_s.  C(0) = 1.
            'contour_length'  : np.ndarray of shape (max_s + 1,)
                                Cumulative contour distance = s * mean_bond_length.
            'Lp'              : float or np.nan
                                Local exponential length in position units.
            'first_zero_s'    : float or np.nan
                                First zero in bond steps, linearly interpolated
                                before any gap. NaN if no zero is observed.
            'first_zero_length': float or np.nan
                                first_zero_s times the mean bond length.
            'Lp_se'           : float or np.nan
                                Fit-based standard error of ``Lp`` from
                                covariance propagation.
            'Lp_ci95'         : tuple of float
                                Approximate 95% confidence interval for ``Lp``.
            'mean_bond_length': float
                                Average bond length over all selected bonds/frames.
            'fit_valid'       : bool
                                A finite positive length from at least two points.
                                Use this flag for the distribution of estimates.
            'fit_reliable'    : bool
                                Diagnostic only. False for invalid or flagged fits.
            'fit_warnings'    : tuple
                                Two points, low R-squared (<0.8), or undefined score.
            'fit_space'       : str
                                Space used to compute residuals, R-squared and covariance.
            'r_squared'       : float or np.nan
                                Centered coefficient of determination in fit_space.
            'fit_slope'       : float or np.nan
                                Exponential rate per bond step, -b/Lp.
            'fit_slope_se'    : float or np.nan
                                Standard error of ``fit_slope``.
            'fit_cov'         : np.ndarray
                                One-by-one covariance matrix for ``fit_slope``.
            'fit_n_points'    : int
                                Number of consecutive initial fit points.
            'fit_separations' : np.ndarray
                                Bond steps starting at 1, stopping before the
                                first C(s) <= 0.01 or non-finite value.
            'fit_details'     : str
                                Detailed reason for the reliability status.
        """
        positions = np.asarray(positions)

        # ---- Unify to (T, N, 3) ----
        if positions.ndim == 2:
            positions = positions[np.newaxis, :, :]  # (1, N, 3)
        elif positions.ndim != 3:
            raise ValueError(
                f"positions must have shape (N, 3) or (T, N, 3), got {positions.shape}"
            )

        # ---- Select compute backend ----
        use_gpu, xp = resolve_array_backend(
            device,
            cupy_available=CUPY_AVAILABLE,
            cupy_module=cp,
            logger=logger,
            warn_on_fallback=False,
        )

        # Transfer to device
        positions_d = xp.asarray(positions)

        # ---- Bond vectors & unit tangents ----
        # bond_vectors[:, i, :] = positions[:, i+1, :] - positions[:, i, :]
        all_bond_vectors = positions_d[:, 1:, :] - positions_d[:, :-1, :]  # (T, N-1, 3)

        # ---- Apply Minimum Image Convention (MIC) if box provided ----
        if box_vectors is not None:
            lengths = _orthorhombic_lengths(box_vectors)
            if lengths.ndim == 2:
                if len(lengths) != len(positions):
                    raise ValueError("Supply box_vectors matching the selected frame count")
                lengths = lengths[:, None, :]
            box = xp.asarray(lengths)
            all_bond_vectors = all_bond_vectors - box * xp.rint(all_bond_vectors / box)

        all_bond_lengths = xp.linalg.norm(
            all_bond_vectors, axis=-1, keepdims=True
        )  # (T, N-1, 1)

        # Avoid division by zero for degenerate bonds
        safe_lengths = xp.where(all_bond_lengths > 0, all_bond_lengths, 1.0)
        all_unit_tangents = all_bond_vectors / safe_lengths  # (T, N-1, 3)

        # ---- Subset selection ----
        if bond_indices is not None:
            bond_indices_np = np.asarray(bond_indices)
            # For segment-based computation, bond_indices must be *contiguous*
            # so that index separations still correspond to chain separations.
            if use_gpu:
                bi = cp.asarray(bond_indices_np)
            else:
                bi = bond_indices_np
            unit_tangents = all_unit_tangents[:, bi, :]       # (T, M, 3)
            bond_lengths_sel = all_bond_lengths[:, bi, 0]     # (T, M)
        else:
            unit_tangents = all_unit_tangents
            bond_lengths_sel = all_bond_lengths[:, :, 0]

        n_bonds = unit_tangents.shape[1]  # M

        # Limit measured lags independently of the fit window.
        NOISE_FRAC = 0.5
        GLOBAL_CAP = 200  # absolute cap for computational cost

        max_s_from_noise = max(1, int(n_bonds * NOISE_FRAC))

        if max_s is None:
            max_s = min(max_s_from_noise, GLOBAL_CAP, n_bonds - 1)
        else:
            # User-specified: only apply the hard physical limit
            max_s = min(max_s, n_bonds - 1)

        if max_s < 1:
            # Not enough bonds to compute any correlation
            mean_bl = float(xp.mean(bond_lengths_sel)) if bond_lengths_sel.size else np.nan
            if use_gpu:
                del positions_d, all_bond_vectors, all_bond_lengths
                del safe_lengths, all_unit_tangents, unit_tangents, bond_lengths_sel
                free_cupy_memory_pool(cupy_available=CUPY_AVAILABLE, cupy_module=cp)
            return Analyzer._summarize_tangent_correlation(
                np.array([1.]), mean_bl, fit_space=fit_space, fit_max_s=fit_max_s
            )

        mean_bond_length = float(xp.mean(bond_lengths_sel))

        # ---- Tangent correlation C(s) ----
        tangent_corr_d = xp.zeros(max_s + 1)
        tangent_corr_d[0] = 1.0  # C(0) = <û · û> = 1

        for s in range(1, max_s + 1):
            # Dot products for all valid pairs and all frames
            dots = xp.sum(
                unit_tangents[:, :n_bonds - s, :] * unit_tangents[:, s:, :],
                axis=-1,
            )  # (T, n_bonds - s)
            tangent_corr_d[s] = xp.mean(dots)

        # ---- Transfer result to CPU for fitting ----
        if use_gpu:
            tangent_corr = cp.asnumpy(tangent_corr_d)
            # Free GPU memory
            del positions_d, all_bond_vectors, all_bond_lengths
            del safe_lengths, all_unit_tangents, unit_tangents
            del bond_lengths_sel, tangent_corr_d
            free_cupy_memory_pool(cupy_available=CUPY_AVAILABLE, cupy_module=cp)
        else:
            tangent_corr = np.asarray(tangent_corr_d)

        return Analyzer._summarize_tangent_correlation(
            tangent_corr, mean_bond_length, fit_space=fit_space, fit_max_s=fit_max_s
        )

    @staticmethod
    def _summarize_tangent_correlation(tangent_corr, mean_bond_length, *,
                                       fit_space="log", fit_max_s=None):
        fit = Analyzer._fit_persistent_length_from_corr(
            tangent_corr, mean_bond_length, fit_space=fit_space, fit_max_s=fit_max_s,
        )
        warnings = []
        if fit["fit_n_points"] < 2:
            details = "Fewer than two consecutive initial correlations above threshold."
        elif not fit["fit_valid"]:
            details = "Expected positive mean bond length and a finite decaying fit."
        else:
            if fit["fit_n_points"] == 2:
                warnings.append("Only two fit points.")
            score = fit["r_squared"]
            if not np.isfinite(score):
                warnings.append("R-squared is undefined for constant data.")
            elif score < 0.8:
                warnings.append(f"Low {fit_space}-space R-squared ({score:.5g}).")
            details = " ".join(warnings) or "Fit passed curve diagnostics."

        return {
            'tangent_corr': tangent_corr,
            'contour_length': np.arange(len(tangent_corr)) * mean_bond_length,
            'mean_bond_length': mean_bond_length,
            'fit_reliable': fit["fit_valid"] and not warnings,
            'fit_warnings': tuple(warnings),
            'fit_details': details,
            **fit,
        }

    @staticmethod
    def wrap_coordinates(positions: np.ndarray, box_vectors: np.ndarray) -> np.ndarray:
        """
        Convert Unwrapped coordinates to Wrapped coordinates (inside the box).

        Args:
            positions: (..., 3) array
            box_vectors: (3, 3) array or (3,) array of box lengths

        Returns:
            positions_wrapped: Coordinates within [0, box_length]
        """
        return np.asarray(positions) % _orthorhombic_lengths(box_vectors)

    # =========================================================================
    # Public Interface: VACF
    # =========================================================================
    @staticmethod
    def calculate_vacf(
        velocities: np.ndarray,
        bead_types: np.ndarray,
        sampling_step: int = 1,
        platform: str = "auto",
    ) -> Dict[str, np.ndarray]:
        """
        Calculate Velocity Autocorrelation Function (VACF).

        Parameters
        ----------
        velocities : np.ndarray
            Shape (n_frames, n_beads, 3)
        bead_types : np.ndarray
            Shape (n_beads,)
        sampling_step : int
            Step size for sampling frames.
        platform : str
            'auto', 'CPU', or 'CUDA'.
            'auto' will use GPU if available, else CPU.

        Returns
        -------
        Dict[str, np.ndarray]
            VACF curves for 'general' and each bead type.
        """
        use_gpu = Analyzer._check_platform(platform)
        return Analyzer._calculate_vacf_impl(
            velocities, bead_types, sampling_step, use_gpu=use_gpu
        )

    # =========================================================================
    # Public Interface: Spatial Velocity Correlation
    # =========================================================================
    @staticmethod
    def calculate_spatial_vel_corr(
        coords: np.ndarray,
        velocities: np.ndarray,
        bead_types: np.ndarray,
        dist_range: float,
        sampling_step: int = 1,
        num_bins: int = 100,
        platform: str = "auto",
        chunk_size: Optional[int] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Calculate spatial velocity correlation C(r) = <v_i . v_j>.

        Parameters
        ----------
        coords : np.ndarray
            Shape (n_frames, n_beads, 3)
        velocities : np.ndarray
            Shape (n_frames, n_beads, 3)
        bead_types : np.ndarray
            Shape (n_beads,)
        dist_range : float
            Maximum distance for correlation.
        sampling_step : int
            Step size for sampling frames.
        num_bins : int
            Number of bins for distance.
        platform : str
            'auto', 'CPU', or 'CUDA'.
        chunk_size : int, optional
            Number of beads to process simultaneously to cap memory usage.

        Returns
        -------
        Dict[str, np.ndarray]
            Correlation curves and 'bin_centers'.
        """
        use_gpu = Analyzer._check_platform(platform)
        return Analyzer._calculate_spatial_vel_corr_impl(
            coords,
            velocities,
            bead_types,
            dist_range,
            sampling_step=sampling_step,
            num_bins=num_bins,
            chunk_size=chunk_size,
            use_gpu=use_gpu,
        )

    # =========================================================================
    # Helper: Platform Check
    # =========================================================================
    @staticmethod
    def _check_platform(platform: str) -> bool:
        """Return True if CuPy/CUDA should be used, False otherwise."""
        use_gpu, _ = resolve_array_backend(
            platform,
            cupy_available=CUPY_AVAILABLE,
            cupy_module=cp,
            logger=logger,
            warn_on_fallback=True,
        )
        return use_gpu

    # =========================================================================
    # Unified Backend Implementation: VACF (CPU / GPU)
    # =========================================================================

    @staticmethod
    def _autocorr_fft(x_multi_dim, use_gpu: bool = False):
        """FFT-based autocorrelation helper shared by CPU and GPU backends."""
        N = x_multi_dim.shape[0]
        if N == 0:
            return x_multi_dim.copy()
        xp = cp if use_gpu else np
        is_complex = bool(xp.iscomplexobj(x_multi_dim))

        if use_gpu:
            n_fft = next_fast_len(2 * N)
            if is_complex:
                F = cp.fft.fft(x_multi_dim, n=n_fft, axis=0)
                res = cp.fft.ifft(F * F.conjugate(), axis=0)[:N, ...].real
            else:
                F = cp.fft.rfft(x_multi_dim, n=n_fft, axis=0)
                res = cp.fft.irfft(F.real**2 + F.imag**2, n=n_fft, axis=0)[:N, ...]
        else:
            n_fft = next_fast_len(2 * N, real=not is_complex)
            if is_complex:
                F = np.fft.fft(x_multi_dim, n=n_fft, axis=0)
                res = np.fft.ifft(F * F.conjugate(), axis=0)[:N, ...].real
            else:
                F = sp_rfft(x_multi_dim, n=n_fft, axis=0, workers=-1)
                res = sp_irfft(
                    F.real**2 + F.imag**2, n=n_fft, axis=0, workers=-1
                )[:N, ...]

        norm_shape = [N] + [1] * (x_multi_dim.ndim - 1)
        norm = (N - xp.arange(0, N)).reshape(norm_shape)
        return res / norm

    @staticmethod
    def _autocorrFFT_gpu(x_multi_dim: "cp.ndarray") -> "cp.ndarray":
        """(GPU) FFT-based autocorrelation helper."""
        return Analyzer._autocorr_fft(x_multi_dim, use_gpu=True)

    @staticmethod
    def _autocorrFFT_cpu(x_multi_dim: np.ndarray) -> np.ndarray:
        """(CPU) FFT-based autocorrelation helper."""
        return Analyzer._autocorr_fft(x_multi_dim, use_gpu=False)

    @staticmethod
    def _calculate_vacf_impl(
        velocities: np.ndarray,
        bead_types: np.ndarray,
        sampling_step: int,
        use_gpu: bool = False,
    ) -> Dict[str, np.ndarray]:
        """Shared CPU/GPU implementation of VACF."""
        logger.info("Calculating VACF on %s...", "GPU" if use_gpu else "CPU")
        xp = cp if use_gpu else np
        bead_types_arr = _type_result_labels(bead_types)
        type_indices = {
            utype: np.where(bead_types_arr == utype)[0]
            for utype in np.unique(bead_types_arr)
        }

        # Single-precision FFT roundoff accumulates over the trajectory, while
        # the last lag has only one contributing pair.
        dtype = np.result_type(velocities.dtype, np.float64)
        sampled_vels = xp.asarray(velocities[::sampling_step], dtype=dtype)
        N = sampled_vels.shape[0]
        if N == 0:
            vacf_all_beads = xp.empty((sampled_vels.shape[1], 0), dtype=xp.float64)
        elif xp.iscomplexobj(sampled_vels):
            vacf_components = Analyzer._autocorr_fft(sampled_vels, use_gpu=use_gpu)
            vacf_all_beads = xp.sum(vacf_components, axis=2).T
        else:
            if use_gpu:
                n_fft = next_fast_len(2 * N)
                F = cp.fft.rfft(sampled_vels, n=n_fft, axis=0)
                power_sum = cp.sum(F.real**2 + F.imag**2, axis=2)
                vacf_sum = cp.fft.irfft(power_sum, n=n_fft, axis=0)[:N, :]
            else:
                n_fft = next_fast_len(2 * N, real=True)
                F = sp_rfft(sampled_vels, n=n_fft, axis=0, workers=-1)
                power_sum = np.sum(F.real**2 + F.imag**2, axis=2)
                vacf_sum = sp_irfft(power_sum, n=n_fft, axis=0, workers=-1)[:N, :]
            norm = (N - xp.arange(0, N))[:, None]
            vacf_all_beads = (vacf_sum / norm).T

        results_xp = {"general": xp.mean(vacf_all_beads, axis=0)}
        for btype, indices in type_indices.items():
            if len(indices) > 0:
                idx_xp = xp.asarray(indices) if use_gpu else indices
                results_xp[btype] = xp.mean(vacf_all_beads[idx_xp, :], axis=0)

        if use_gpu:
            results = {k: cp.asnumpy(v) for k, v in results_xp.items()}
            del sampled_vels, vacf_all_beads, results_xp
            free_cupy_memory_pool(cupy_available=CUPY_AVAILABLE, cupy_module=cp)
            return results
        return results_xp

    @staticmethod
    def _calculate_vacf_gpu(velocities, bead_types, sampling_step):
        """(GPU) Implementation of VACF."""
        return Analyzer._calculate_vacf_impl(
            velocities, bead_types, sampling_step, use_gpu=True
        )

    @staticmethod
    def _calculate_vacf_cpu(velocities, bead_types, sampling_step):
        """(CPU) Implementation of VACF."""
        return Analyzer._calculate_vacf_impl(
            velocities, bead_types, sampling_step, use_gpu=False
        )

    # =========================================================================
    # Unified Backend Implementation: Spatial Velocity Correlation (CPU / GPU)
    # =========================================================================

    @staticmethod
    def _calculate_spatial_vel_corr_impl(
        coords: np.ndarray,
        velocities: np.ndarray,
        bead_types: np.ndarray,
        dist_range: float,
        sampling_step: int = 1,
        num_bins: int = 100,
        chunk_size: Optional[int] = None,
        use_gpu: bool = False,
    ) -> Dict[str, np.ndarray]:
        """Vectorized CPU/GPU spatial velocity correlation without inner Python pair loops."""
        logger.info(
            "Calculating Spatial Velocity Correlation on %s...",
            "GPU" if use_gpu else "CPU",
        )
        xp = cp if use_gpu else np

        n_frames, n_beads, _ = coords.shape
        bins = np.linspace(0, dist_range, num_bins + 1, dtype=np.float32)
        bin_centers = (bins[:-1] + bins[1:]) / 2.0

        bead_types_arr = np.asarray(bead_types)
        if bead_types_arr.shape[0] != n_beads:
            raise ValueError(
                f"bead_types length ({bead_types_arr.shape[0]}) must match number of beads ({n_beads})."
            )

        unique_types, type_ids = np.unique(bead_types_arr, return_inverse=True)
        type_ids = type_ids.ravel().astype(np.int32)
        type_strs = [str(t) for t in unique_types]
        n_types = len(type_strs)
        type_pairs = sorted("-".join(sorted((type_strs[a], type_strs[b])))
                            for a in range(n_types) for b in range(a, n_types))
        if len(set(type_pairs)) != len(type_pairs):
            raise ValueError("Type labels produce ambiguous pair names joined with '-'")
        n_pairs = len(type_pairs)
        pair_to_id = {key: idx for idx, key in enumerate(type_pairs)}
        pair_lut = np.empty((n_types, n_types), dtype=np.int32)
        for a in range(n_types):
            for b in range(n_types):
                pair_lut[a, b] = pair_to_id["-".join(sorted((type_strs[a], type_strs[b])))]

        if chunk_size is None:
            chunk_size = n_beads
        elif not isinstance(chunk_size, (int, np.integer)) or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer.")

        bins_xp = xp.asarray(bins)
        bin_edges_right = bins_xp[1:]
        type_ids_xp = xp.asarray(type_ids)
        pair_lut_xp = xp.asarray(pair_lut)
        pair_corr = xp.zeros((n_pairs, num_bins), dtype=xp.float64)
        pair_counts = xp.zeros((n_pairs, num_bins), dtype=xp.int64)
        total_buckets = n_pairs * num_bins

        if n_beads >= 2 and n_pairs > 0 and dist_range > 0:
            for frame_idx in range(0, n_frames, sampling_step):
                # Keep the same precision on both backends: a float32 downcast
                # can move a float64 separation across an exact bin edge.
                frame_coords = xp.asarray(coords[frame_idx], dtype=xp.float64)
                frame_vels = xp.asarray(velocities[frame_idx], dtype=xp.float64)

                for start_i in range(0, n_beads, chunk_size):
                    end_i = min(start_i + chunk_size, n_beads)
                    coords_i = frame_coords[start_i:end_i]
                    vels_i = frame_vels[start_i:end_i]
                    row_global_base = xp.arange(start_i, end_i)[:, None]

                    for start_j in range(start_i, n_beads, chunk_size):
                        end_j = min(start_j + chunk_size, n_beads)
                        coords_j = frame_coords[start_j:end_j]
                        vels_j = frame_vels[start_j:end_j]

                        dists = xp.linalg.norm(
                            coords_i[:, None, :] - coords_j[None, :, :], axis=2
                        )
                        dots = vels_i @ vels_j.T
                        valid = dists < bins_xp[-1]
                        if start_j == start_i:
                            col_global_base = xp.arange(start_j, end_j)[None, :]
                            valid &= row_global_base < col_global_base

                        rows, cols = xp.nonzero(valid)
                        if rows.size == 0:
                            continue

                        d_val = dists[rows, cols]
                        v_val = dots[rows, cols]
                        b_idx = xp.searchsorted(bin_edges_right, d_val, side="right")
                        in_range = b_idx < num_bins
                        rows = rows[in_range]
                        cols = cols[in_range]
                        b_idx = b_idx[in_range]
                        v_val = v_val[in_range]
                        if rows.size == 0:
                            continue

                        p_idx = pair_lut_xp[
                            type_ids_xp[start_i + rows], type_ids_xp[start_j + cols]
                        ]
                        flat_idx = p_idx * num_bins + b_idx
                        pair_corr += xp.bincount(
                            flat_idx,
                            weights=v_val.astype(xp.float64),
                            minlength=total_buckets,
                        ).reshape(n_pairs, num_bins)
                        pair_counts += xp.bincount(
                            flat_idx, minlength=total_buckets
                        ).reshape(n_pairs, num_bins)

        if use_gpu:
            pair_corr_np = cp.asnumpy(pair_corr)
            pair_counts_np = cp.asnumpy(pair_counts)
            del bins_xp, type_ids_xp, pair_lut_xp, pair_corr, pair_counts
            free_cupy_memory_pool(cupy_available=CUPY_AVAILABLE, cupy_module=cp)
        else:
            pair_corr_np = pair_corr
            pair_counts_np = pair_counts

        general_corr = np.sum(pair_corr_np, axis=0)
        general_counts = np.sum(pair_counts_np, axis=0)

        results: Dict[str, np.ndarray] = {}
        with np.errstate(divide="ignore", invalid="ignore"):
            gen = general_corr / general_counts
        gen[general_counts == 0] = np.nan
        results["general"] = gen

        for idx, key in enumerate(type_pairs):
            cnt = pair_counts_np[idx]
            with np.errstate(divide="ignore", invalid="ignore"):
                corr = pair_corr_np[idx] / cnt
            corr[cnt == 0] = np.nan
            results[key] = corr

        results["bin_centers"] = bin_centers
        return results

    @staticmethod
    def _calculate_spatial_vel_corr_gpu(
        coords: np.ndarray,
        velocities: np.ndarray,
        bead_types: np.ndarray,
        dist_range: float,
        sampling_step: int = 1,
        num_bins: int = 50,
        chunk_size: Optional[int] = None,
    ) -> Dict[str, np.ndarray]:
        """(GPU) Spatial velocity correlation wrapper."""
        return Analyzer._calculate_spatial_vel_corr_impl(
            coords,
            velocities,
            bead_types,
            dist_range,
            sampling_step=sampling_step,
            num_bins=num_bins,
            chunk_size=chunk_size,
            use_gpu=True,
        )

    @staticmethod
    def _calculate_spatial_vel_corr_cpu(
        coords, velocities, bead_types, dist_range, sampling_step, num_bins, chunk_size=None
    ):
        """(CPU) Spatial velocity correlation wrapper."""
        return Analyzer._calculate_spatial_vel_corr_impl(
            coords,
            velocities,
            bead_types,
            dist_range,
            sampling_step=sampling_step,
            num_bins=num_bins,
            chunk_size=chunk_size,
            use_gpu=False,
        )

    @staticmethod
    def _msd_fft_batch(
        coords: np.ndarray,
        batch_size: int,
        use_gpu: bool = False,
        free_gpu_pool: bool = True,
    ) -> np.ndarray:
        """
        Shared CPU/GPU FFT-based MSD computation.

        Subtracts each bead's initial position in float64 before FFT/prefix-sum
        evaluation and accumulates S1 in float64 to avoid catastrophic cancellation
        on trajectories with large coordinate offsets or long runs.
        """
        M, B_total, D = coords.shape
        out_dtype = np.result_type(coords.dtype, np.float32)
        if M == 0 or B_total == 0:
            return np.empty((M, B_total), dtype=out_dtype)

        msd_result = np.zeros((M, B_total), dtype=out_dtype)
        if M == 1:
            return msd_result

        xp = cp if use_gpu else np
        n_fft = next_fast_len(2 * M) if use_gpu else next_fast_len(2 * M, real=True)
        den = (M - np.arange(M, dtype=np.float64))[:, None]
        den_xp = xp.asarray(den) if use_gpu else den
        zero_pad = xp.zeros((1, 1), dtype=xp.float64)

        try:
            for start_idx in range(0, B_total, batch_size):
                end_idx = min(start_idx + batch_size, B_total)
                r_batch_f64 = np.asarray(
                    coords[:, start_idx:end_idx, :], dtype=np.float64
                )
                # Shift by frame 0 in float64 so large global offsets do not cancel displacements.
                r_shifted_np = r_batch_f64 - r_batch_f64[0:1, :, :]
                B_current = r_shifted_np.shape[1]

                if use_gpu:
                    # S1-S2 subtracts O(position^2) terms to recover small
                    # displacements. Single-precision spectra can yield negative
                    # MSD even after removing a global coordinate offset.
                    r_shifted_gpu = cp.asarray(r_shifted_np, dtype=cp.float64)
                    power_sum = cp.zeros(
                        (n_fft // 2 + 1, B_current), dtype=cp.float64
                    )
                    for dim in range(D):
                        F = cp.fft.rfft(r_shifted_gpu[:, :, dim], n=n_fft, axis=0)
                        power_sum += F.real**2 + F.imag**2
                    S2 = (
                        cp.fft.irfft(power_sum, n=n_fft, axis=0)[:M, :].astype(
                            cp.float64
                        )
                        / den_xp
                    )
                    D_sq = cp.sum(r_shifted_gpu**2, axis=2)
                else:
                    F = sp_rfft(r_shifted_np, n=n_fft, axis=0, workers=-1)
                    power_sum = np.sum(F.real**2 + F.imag**2, axis=2)
                    S2 = sp_irfft(power_sum, n=n_fft, axis=0, workers=-1)[:M, :] / den_xp
                    D_sq = np.sum(r_shifted_np**2, axis=2)

                Q_0 = 2.0 * xp.sum(D_sq, axis=0)
                sub_terms = D_sq[:-1, :] + D_sq[M - 1 : 0 : -1, :]
                cum_sub = xp.cumsum(sub_terms, axis=0)
                pad = xp.broadcast_to(zero_pad, (1, B_current))
                Q_m = Q_0 - xp.concatenate((pad, cum_sub), axis=0)
                S1 = Q_m / den_xp

                msd_batch = S1 - 2.0 * S2
                msd_batch[0, :] = 0.0
                if use_gpu:
                    msd_result[:, start_idx:end_idx] = cp.asnumpy(msd_batch).astype(
                        out_dtype, copy=False
                    )
                    del (
                        r_shifted_gpu,
                        power_sum,
                        F,
                        S2,
                        D_sq,
                        sub_terms,
                        cum_sub,
                        Q_m,
                        S1,
                        msd_batch,
                    )
                else:
                    msd_result[:, start_idx:end_idx] = msd_batch.astype(
                        out_dtype, copy=False
                    )
        finally:
            if use_gpu:
                del den_xp, zero_pad
                if free_gpu_pool:
                    free_cupy_memory_pool(cupy_available=CUPY_AVAILABLE, cupy_module=cp)

        return msd_result

    @staticmethod
    def _msd_fft_cpu_batch(coords: np.ndarray, batch_size: int) -> np.ndarray:
        """(Internal) CPU implementation of MSD using SciPy rFFT."""
        return Analyzer._msd_fft_batch(coords, batch_size, use_gpu=False)

    @staticmethod
    def _msd_fft_gpu_batch(coords: np.ndarray, batch_size: int) -> np.ndarray:
        """(Internal) GPU implementation of MSD using CuPy rFFT."""
        return Analyzer._msd_fft_batch(coords, batch_size, use_gpu=True)

    @staticmethod
    def compute_msd(
        positions: np.ndarray,
        batch_size: int = 1000,
        platform: str = "auto",
        sampling_step: int = 1,
    ) -> np.ndarray:
        """
        Computes the Mean-Squared Displacement (MSD) for a trajectory.

        Args:
            positions (np.ndarray): Array of coordinates with shape (n_frames, n_beads, 3).
            batch_size (int): Number of beads to process per batch. Balances RAM/VRAM usage.
            platform (str): 'auto', 'cpu', or 'gpu'. If 'auto', uses GPU if available.

        Returns:
            np.ndarray: Computed MSD array of shape (n_frames, n_beads).
        """
        # 1. Input Validation
        if not isinstance(positions, np.ndarray):
            raise TypeError("Input positions must be a numpy.ndarray.")
        if positions.ndim != 3 or positions.shape[2] != 3:
            raise ValueError(
                f"Expected positions shape (n_frames, n_beads, 3), got {positions.shape}"
            )

        if not isinstance(sampling_step, int) or sampling_step < 1:
            raise ValueError("sampling_step must be a positive integer.")

        # 2. Platform Routing Logic
        use_gpu = Analyzer._check_platform(platform)

        positions = positions[::sampling_step, :, :]

        # 3. Execution
        logger.info(
            "Computing MSD on %s (Batch size: %d)...",
            "GPU" if use_gpu else "CPU",
            batch_size,
        )
        return Analyzer._msd_fft_batch(positions, batch_size, use_gpu=use_gpu)

    @staticmethod
    def compute_msd_average(
        positions: np.ndarray,
        bead_types: Optional[np.ndarray] = None,
        batch_size: int = 100,
        platform: str = "auto",
        sampling_step: int = 1,
    ) -> Dict[str, Union[np.ndarray, Dict[str, np.ndarray], Dict[str, int]]]:
        """
        Computes full-lag MSD averages without materializing the full bead-resolved
        MSD matrix for all beads at once.

        Args:
            positions: Coordinates with shape (n_frames, n_beads, 3). This may be a
                normal ndarray or a disk-backed np.memmap returned by Trajectory.xyz.
            bead_types: Optional 1-D labels with length n_beads. If provided, the
                return payload includes per-type MSD averages.
            batch_size: Number of beads to process per FFT batch.
            platform: 'auto', 'cpu', or 'gpu'.
            sampling_step: Optional stride along the frame axis.

        Returns:
            Dictionary with keys:
                'msd': 1-D average MSD over all beads.
                'type_msd': dict mapping bead type to 1-D average MSD.
                'type_counts': dict mapping bead type to bead count.
        """
        if not isinstance(positions, np.ndarray):
            raise TypeError("Input positions must be a numpy.ndarray.")
        if positions.ndim != 3 or positions.shape[2] != 3:
            raise ValueError(
                f"Expected positions shape (n_frames, n_beads, 3), got {positions.shape}"
            )
        if not isinstance(sampling_step, int) or sampling_step < 1:
            raise ValueError("sampling_step must be a positive integer.")
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")

        use_gpu = Analyzer._check_platform(platform)

        positions_sliced = positions[::sampling_step, :, :]
        n_frames, n_beads, _ = positions_sliced.shape

        if bead_types is not None:
            bead_types = np.asarray(bead_types)
            if bead_types.shape[0] != n_beads:
                raise ValueError(
                    f"bead_types length ({bead_types.shape[0]}) does not match "
                    f"number of beads ({n_beads})."
                )

        total_sum = np.zeros(n_frames, dtype=np.float64)
        total_count = 0
        type_sums: Dict[str, np.ndarray] = {}
        type_counts: Dict[str, int] = {}

        logger.info(
            "Computing averaged MSD on %s (Bead batch size: %d)...",
            "GPU" if use_gpu else "CPU",
            batch_size,
        )

        try:
            for start_idx in range(0, n_beads, batch_size):
                end_idx = min(start_idx + batch_size, n_beads)
                coords_batch = positions_sliced[:, start_idx:end_idx, :]
                msd_batch = Analyzer._msd_fft_batch(
                    coords_batch, batch_size, use_gpu=use_gpu, free_gpu_pool=False
                )

                total_sum += np.sum(msd_batch, axis=1, dtype=np.float64)
                total_count += msd_batch.shape[1]

                if bead_types is not None:
                    batch_types = bead_types[start_idx:end_idx]
                    for bead_type in np.unique(batch_types):
                        label = str(bead_type)
                        mask = batch_types == bead_type
                        if label not in type_sums:
                            type_sums[label] = np.zeros(n_frames, dtype=np.float64)
                            type_counts[label] = 0
                        type_sums[label] += np.sum(
                            msd_batch[:, mask], axis=1, dtype=np.float64
                        )
                        type_counts[label] += int(np.sum(mask))

                del msd_batch
        finally:
            if use_gpu:
                free_cupy_memory_pool(cupy_available=CUPY_AVAILABLE, cupy_module=cp)

        type_msd = {
            label: type_sum / type_counts[label]
            for label, type_sum in type_sums.items()
        }

        return {
            "msd": total_sum / total_count,
            "type_msd": type_msd,
            "type_counts": type_counts,
        }

    @staticmethod
    def compute_anomalous_dynamics(
        lag_times: np.ndarray, msd: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Computes the anomalous exponent alpha(t) and apparent diffusivity D_app(t)
        simultaneously. Fully vectorized to support both 1D and 2D MSD arrays.

        Motivation:
        1. Slicing [1:] safely bypasses the t=0 singularity without breaking 2D shapes.
        2. Calculating alpha and D_app together avoids redundant log/gradient operations.

        Args:
            lag_times (np.ndarray): 1D array of time lags, shape (M,).
            msd (np.ndarray): 1D array (M,) or 2D array (M, B) of Mean Squared Displacements.

        Returns:
            alpha (np.ndarray): Exponent alpha(t), same shape as msd.
            D_app (np.ndarray): Apparent diffusivity D_app(t), same shape as msd.
        """
        # 1. Validation & Shape Consistency
        if lag_times.ndim != 1:
            raise ValueError("lag_times must be a 1D array.")
        if msd.shape[0] != lag_times.shape[0]:
            raise ValueError(
                f"Time axis mismatch: lag_times {lag_times.shape}, msd {msd.shape}"
            )

        # Initialize full arrays with NaNs (t=0 will remain NaN)
        alpha_full = np.full_like(msd, np.nan, dtype=np.float64)
        D_app_full = np.full_like(msd, np.nan, dtype=np.float64)

        # 2. Slice off t=0 to avoid log(0) = -inf
        t_valid = lag_times[1:]
        msd_valid = msd[1:]

        # Suppress warnings for any zero or negative values in specific beads
        with np.errstate(divide="ignore", invalid="ignore"):
            log_t = np.log(t_valid)
            log_msd = np.log(msd_valid)

        # 3. Calculate alpha(t) via gradient
        # Motivation: np.gradient accurately computes the derivative on irregularly
        # spaced grids (like log_t) along the time axis (axis=0).
        alpha_valid = np.gradient(log_msd, log_t, axis=0)

        # 4. Calculate D_app(t)
        # Motivation: Reshape t_valid for broadcasting if msd is a 2D matrix (M, B)
        if msd.ndim == 2:
            t_bcast = t_valid[:, np.newaxis]
        else:
            t_bcast = t_valid

        D_app_valid = msd_valid / (t_bcast**alpha_valid)

        # 5. Populate the full arrays (leaving index 0 as NaN)
        alpha_full[1:] = alpha_valid
        D_app_full[1:] = D_app_valid

        return alpha_full, D_app_full

    @staticmethod
    def collect_distances_from_center_unified(
            coords_trajectory: np.ndarray,
            bead_types: np.ndarray,
            sampling_rate: int = 1,
            batch_size: int = 1000,
            device: str = 'cpu',
            center: np.ndarray = None,
        ) -> Dict[str, np.ndarray]:
        R"""
        Unified version for collecting distances from a specified fixed center with batching support.
        
        Changes from COM version:
        - Calculates distance from a fixed coordinate (default: origin) instead of Center of Mass.
        - Removed bead_masses argument.
        
        Args:
            coords_trajectory: (n_frames, n_beads, 3) array of coordinates.
            bead_types: (n_beads,) array of bead types.
            sampling_rate: Interval for frame sampling.
            batch_size: Number of frames to process per batch.
            device: 'cpu' or 'gpu'.
            center: (n_dims,) array specifying the center coordinate. Defaults to origin.
            
        Returns:
            Dict mapping bead_type -> flattened array of distances.
        """
        # --- 1. Preparation ---
        coords_sliced = coords_trajectory[::sampling_rate]
        
        # Validate shape and get dimensions
        if coords_sliced.ndim != 3:
            raise ValueError(f"coords_trajectory must be 3D (frames, beads, dims), got {coords_sliced.ndim}D")
        
        n_frames, n_beads, n_dims = coords_sliced.shape
        
        # Select backend
        use_gpu, xp = resolve_array_backend(
            device,
            cupy_available=CUPY_AVAILABLE,
            cupy_module=cp,
            logger=logger,
            warn_on_fallback=False,
        )

        # Handle Center Coordinate
        if center is None:
            center = np.zeros(n_dims)
        else:
            center = np.asarray(center)
            # Ensure center matches the spatial dimension of the trajectory
            if center.shape[-1] != n_dims:
                raise ValueError(
                    f"Center dimension ({center.shape[-1]}) does not match "
                    f"trajectory spatial dimension ({n_dims})"
                )
        
        # Move center to correct device (cpu/gpu)
        center_xp = xp.asarray(center, dtype=coords_sliced.dtype)
        
        # Prepare bead type indices (always on CPU for dictionary keys)
        bead_types = np.asarray(bead_types)
        if bead_types.shape[0] != coords_sliced.shape[1]:
            raise ValueError(f"bead_types length ({bead_types.shape[0]}) must match "
                        f"number of beads in trajectory ({coords_sliced.shape[1]})")

        unique_types = np.unique(bead_types)
        type_indices = {t: np.where(bead_types == t)[0] for t in unique_types}
        
        # accumulator
        distances_by_type_accumulator = defaultdict(list)

        logger.info(
            "Starting %s analysis (Fixed Center) with batch_size=%d...",
            "GPU" if use_gpu else "CPU",
            batch_size,
        )
        logger.info("Center coordinate: %s (dims=%d)", center, n_dims)

        # --- 2. Batch Processing Loop ---
        try:
            for start in range(0, n_frames, batch_size):
                end = min(start + batch_size, n_frames)
                
                # Load batch to device
                batch_coords = xp.asarray(coords_sliced[start:end])

                # A. Relative Coordinates using broadcasting
                # batch_coords shape: (batch_size, n_beads, n_dims)
                # center_xp shape: (n_dims,)
                # Result shape: (batch_size, n_beads, n_dims)
                centered_batch = batch_coords - center_xp

                # B. L2 Norm along the last axis (spatial dimension)
                # result shape: (batch_size, n_beads)
                dist_batch = xp.linalg.norm(centered_batch, axis=-1)

                # C. Collect data
                for btype, indices in type_indices.items():
                    # Select distances for specific bead types and flatten
                    selected_dist = dist_batch[:, indices].ravel()

                    if use_gpu:
                        distances_by_type_accumulator[btype].append(cp.asnumpy(selected_dist))
                    else:
                        distances_by_type_accumulator[btype].append(selected_dist)

                if use_gpu:
                    del batch_coords, centered_batch, dist_batch
        finally:
            if use_gpu:
                free_cupy_memory_pool(cupy_available=CUPY_AVAILABLE, cupy_module=cp)

        # --- 3. Final Consolidation ---
        final_distributions = {}
        for btype, list_of_arrays in distances_by_type_accumulator.items():
            final_distributions[btype] = np.concatenate(list_of_arrays)

        return final_distributions

    @staticmethod
    def collect_distances_from_com_unified(
        coords_trajectory: np.ndarray,
        bead_types: np.ndarray,
        bead_masses: Optional[np.ndarray] = None,
        sampling_rate: int = 1,
        batch_size: int = 1000,
        device: str = 'cpu'
    ) -> Dict[str, np.ndarray]:
        R"""
        Unified version for collecting distances from COM with batching support for CPU/GPU.
        """
        # --- 1. Preparation ---
        coords_sliced = coords_trajectory[::sampling_rate]
        if coords_sliced.size == 0:
            raise ValueError(f"coords_trajectory is empty after slicing with sampling_rate={sampling_rate}")

        n_frames, n_beads, _ = coords_sliced.shape
        use_gpu, xp = resolve_array_backend(
            device,
            cupy_available=CUPY_AVAILABLE,
            cupy_module=cp,
            logger=logger,
            warn_on_fallback=False,
        )

        if len(bead_types) != n_beads:
            raise ValueError(
                f"Dimension mismatch: bead_types length ({len(bead_types)}) "
                f"does not match trajectory n_beads ({n_beads})"
            )

        if bead_masses is None:
            masses = xp.ones(n_beads)
        else:
            masses = xp.asarray(bead_masses)

        bead_types = np.asarray(bead_types)
        if bead_types.shape[0] != coords_sliced.shape[1]:
            raise ValueError(f"bead_types length ({bead_types.shape[0]}) must match "
                        f"number of beads in trajectory ({coords_sliced.shape[1]})")

        unique_types = np.unique(bead_types)
        type_indices = {t: np.where(bead_types == t)[0] for t in unique_types}
        
        # accumulator
        distances_by_type_accumulator = defaultdict(list)

        logger.info(
            "Starting %s analysis with batch_size=%d...",
            "GPU" if use_gpu else "CPU",
            batch_size,
        )

        # --- 2. Batch Processing Loop ---
        try:
            for start in range(0, n_frames, batch_size):
                end = min(start + batch_size, n_frames)
                # load batch to device
                batch_coords = xp.asarray(coords_sliced[start:end])

                # A. Calculate COM for each batch
                # result shape: (batch_size, 3)
                com_batch = xp.average(batch_coords, axis=1, weights=masses)

                # B. Relative Coordinates using broadcasting
                # Motivation: com_batch[:, None, :] using broadcasting: (N, 3) -> (N, 1, 3)
                centered_batch = batch_coords - com_batch[:, xp.newaxis, :]

                # C. L2 Norm
                # result shape: (batch_size, n_beads)
                dist_batch = xp.linalg.norm(centered_batch, axis=2)

                # D. collect data
                for btype, indices in type_indices.items():
                    selected_dist = dist_batch[:, indices].ravel()
                    if use_gpu:
                        distances_by_type_accumulator[btype].append(cp.asnumpy(selected_dist))
                    else:
                        distances_by_type_accumulator[btype].append(selected_dist)

                if use_gpu:
                    del batch_coords, com_batch, centered_batch, dist_batch
        finally:
            if use_gpu:
                free_cupy_memory_pool(cupy_available=CUPY_AVAILABLE, cupy_module=cp)

        # --- 3. Final Consolidation ---
        final_distributions = {}
        for btype, list_of_arrays in distances_by_type_accumulator.items():
            final_distributions[btype] = np.concatenate(list_of_arrays)

        return final_distributions


def _sorted_frame_keys(h5_file):
    """Return original integer frame keys in numerical order, excluding metadata."""
    keys = []
    for key in h5_file.keys():
        try:
            int(key)
        except ValueError:
            continue
        keys.append(key)
    return sorted(keys, key=int)


def _orthorhombic_lengths(boxes):
    """Validate the box convention shared by trajectory and Hi-C MIC paths."""
    boxes = np.asarray(boxes, dtype=float)
    if boxes.shape == (3,):
        if np.any(boxes <= 0) or not np.all(np.isfinite(boxes)):
            raise ValueError("Orthorhombic box lengths must be finite and positive")
        return boxes
    if boxes.shape[-2:] != (3, 3) or not np.all(np.isfinite(boxes)):
        raise ValueError("Box vectors must be finite 3x3 matrices")
    lengths = np.diagonal(boxes, axis1=-2, axis2=-1)
    diagonal = np.zeros_like(boxes)
    diagonal[..., np.arange(3), np.arange(3)] = lengths
    if np.any(lengths <= 0) or not np.allclose(boxes, diagonal, rtol=0, atol=1e-12):
        raise ValueError("MIC requires orthorhombic boxes with positive lengths")
    return lengths


class TrajectoryLoader:
    """
    Loader for HDF5 trajectories .
    """

    @staticmethod
    def load(traj_file: Union[str, Path], d: int = 1) -> np.ndarray:
        """
        Load trajectory from an HDF5 file.

        Parameters
        ----------
        traj_file : str or Path
            Path to the HDF5 trajectory file.

        Returns
        -------
        np.ndarray
            Array of positions with shape (T, N, 3) for T frames.
        """
        if not isinstance(d, (int, np.integer)) or d < 1:
            raise ValueError("d must be a positive integer frame-ID divisor")
        pos: list[np.ndarray] = []
        with h5py.File(str(traj_file), "r") as f:
            for key in _sorted_frame_keys(f):
                if int(key) % d == 0:
                    pos.append(np.array(f[key]))

        return np.array(pos)


# For using as independent functions
# self should be the object of the class Trajectory


_UNREAD_BOXES = object()


class Trajectory:
    """
    Trajectory class for processing cndb/xyz/pdb formats.
    """

    def __init__(self, filename: str = None):
        # initialize attributes (Snake Case applied)
        self.cndb = None
        self.filename = filename
        self.n_beads = 0  # renamed from Nbeads
        self.n_frames = 0  # renamed from Nframes
        self.frame_keys = []
        self.chrom_seq = []
        self.unique_chrom_seq = set()
        self.dict_chrom_seq = {}
        self.topology = None
        self.box_vectors = None

        # if filename is provided, load the trajectory
        if filename:
            self.load(filename)

    def load(self, filename: str):
        """
        Load frame keys, types and topology. Read box attributes only on demand.
        """
        handle = h5py.File(filename, "r")
        try:
            keys = _sorted_frame_keys(handle)
            n_beads = 0
            types = []
            topology = None
            if keys:
                first = handle[keys[0]]
                if first.ndim != 2 or first.shape[1] != 3:
                    raise ValueError(f"CNDB frame {keys[0]} must have shape (beads, 3)")
                n_beads = first.shape[0]
                if "types" in handle:
                    raw = handle["types"]
                    if raw.shape != (n_beads,):
                        raise ValueError("CNDB types must have one label per bead")
                    types = [t.decode("utf-8") if isinstance(t, bytes) else t for t in raw[...]]
                else:
                    logger.warning("'types' dataset not found. Assuming uniform bead types.")
                    types = ["U"] * n_beads
                topology = self._load_topology_from_h5(handle, types if "types" in handle else None)
                if topology is not None and topology.getNumAtoms() != n_beads:
                    raise ValueError("Embedded CNDB topology must have one atom per bead")
            by_type = defaultdict(list)
            for i, label in enumerate(types):
                by_type[label].append(i)
        except BaseException:
            handle.close()
            raise

        self.close()
        self.cndb = handle
        self.filename = filename
        self.frame_keys, self.n_frames, self.n_beads = keys, len(keys), n_beads
        self.chrom_seq = types
        self.unique_chrom_seq, self.dict_chrom_seq = set(by_type), dict(by_type)
        self.topology = topology
        self.box_vectors = _UNREAD_BOXES
        logger.info("Loaded %s: %d frames, %d beads.", filename, len(keys), n_beads)
        return self

    @property
    def box_vectors(self):
        """All frame boxes on demand. Zero matrices mark nonperiodic frames."""
        if self._boxes is _UNREAD_BOXES:
            if self.cndb is None:
                raise RuntimeError("Read box_vectors before closing the trajectory")
            boxes = np.zeros((self.n_frames, 3, 3))
            found = False
            for i in range(self.n_frames):
                box = self._box_at(i)
                if box is not None:
                    boxes[i] = box
                    found = True
            self.box_vectors = boxes if found else None
        return self._boxes

    @box_vectors.setter
    def box_vectors(self, boxes):
        self._boxes = boxes
        self._last_box_index = -1
        self._last_box = None

    def _box_at(self, index, dataset=None):
        """Resolve the nearest record at or before index, including skipped frames."""
        if self._boxes is not _UNREAD_BOXES:
            if self._boxes is None or np.ndim(self._boxes) == 2:
                return self._boxes
            return self._boxes[index]

        # A forward traversal examines each gap at most once. A backward
        # seek must never inherit a later frame's box.
        stop = self._last_box_index if self._last_box_index <= index else -1
        box = self._last_box if stop >= 0 else None
        for i in range(index, stop, -1):
            key = self.frame_keys[i]
            ds = dataset if i == index and dataset is not None else self.cndb[key]
            value = ds.attrs.get("box")
            if value is not None:
                box = np.asarray(value, dtype=float)
                if box.shape != (3, 3) or not np.isfinite(box).all():
                    raise ValueError(f"Expected a finite 3x3 box at CNDB frame {key}")
                break  # An explicit zero matrix cancels the previous box.
        self._last_box_index, self._last_box = index, box
        return box

    def _require_boxes(self, boxes, frames):
        positions = self._frame_positions(frames)
        missing = [0] if boxes is None else np.flatnonzero(~np.any(boxes, axis=(1, 2)))
        if len(missing):
            key = self.frame_keys[positions[missing[0]]]
            raise ValueError(f"Missing periodic box vectors at CNDB frame {key}")

    def xyz(
        self,
        frames=(0, None, 1),
        bead_selection=None,
        xyz_cols=(0, 1, 2),
        frame_batch_size: Optional[int] = None,
        dtype=None,
        storage: str = "memory",
        memmap_path: Optional[str] = None,
        return_boxes: bool = False,
    ):
        """
        Get the selected beads' 3D position from a **cndb** file for multiple frames.

        Args:
            frames: [start, end, step] ordinal positions in numerically sorted frames.
            bead_selection: Optional bead indices to retrieve.
            xyz_cols: Coordinate columns to retrieve.
            frame_batch_size: Optional upper bound on frames read together. The
                reader now fills the final array one frame at a time in all modes.
            dtype: Optional output dtype, e.g. np.float32 to reduce memory.
                By default, use the common dtype of the selected frames. For
                disk-backed output, specifying a dtype skips the metadata pass.
            storage: 'memory' for a normal ndarray or 'memmap' for a disk-backed
                array.
            memmap_path: Required output path when storage='memmap'.
            return_boxes: Return (coordinates, boxes) for the selection. Missing
                records inherit the latest box. Before the first record and
                after an explicit zero, use nonperiodic distances. If no record
                applies to any selected frame, boxes is None.
        """
        if self.cndb is None:
            raise RuntimeError("No file loaded. Call load() first.")

        storage = storage.lower()
        if storage not in {"memory", "memmap"}:
            raise ValueError("storage must be 'memory' or 'memmap'.")
        if frame_batch_size is not None and (
            not isinstance(frame_batch_size, (int, np.integer)) or frame_batch_size < 1
        ):
            raise ValueError("frame_batch_size must be a positive integer.")
        if storage == "memmap":
            if memmap_path is None:
                raise ValueError("memmap_path is required when storage='memmap'.")
            if os.path.exists(memmap_path) and os.path.samefile(memmap_path, self.filename):
                raise ValueError("memmap_path must differ from the source CNDB file")

        indices = self._frame_positions(frames)
        selection = None if bead_selection is None else np.asarray(bead_selection)
        columns = tuple(xyz_cols)
        count = self.n_beads if selection is None else len(selection)
        shape = (len(indices), count, len(columns))
        if not len(indices):
            empty = np.empty(shape, dtype=dtype)
            return (empty, None) if return_boxes else empty
        if selection is not None and not count:
            selection = np.empty(0, dtype=np.intp)

        boxes = np.zeros((len(indices), 3, 3)) if return_boxes else None
        found_box = False

        def read_frame(offset, i):
            nonlocal found_box
            key = self.frame_keys[i]
            dataset = self.cndb[key]
            if return_boxes:
                box = self._box_at(i, dataset)
                if box is not None:
                    boxes[offset] = box
                    found_box = True
            frame = dataset[...]
            if frame.shape != (self.n_beads, 3):
                raise ValueError(f"CNDB frame {key} has inconsistent coordinate shape {frame.shape}")
            if selection is not None:
                frame = np.take(frame, selection, axis=0)
            if columns != (0, 1, 2):
                frame = np.take(frame, columns, axis=1)
            return frame

        first = read_frame(0, indices[0])
        out_dtype = first.dtype if dtype is None else dtype
        if storage == "memmap":
            if dtype is None:
                # A memory map needs its final element size before any writes.
                for i in indices[1:]:
                    out_dtype = np.promote_types(out_dtype, self.cndb[self.frame_keys[i]].dtype)
            output = np.memmap(memmap_path, dtype=out_dtype, mode="w+", shape=shape)
        else:
            output = np.empty(shape, dtype=out_dtype)
        output[0] = first
        for offset, i in enumerate(indices[1:], start=1):
            frame = read_frame(offset, i)
            if dtype is None and storage == "memory" and frame.dtype != output.dtype:
                # Match np.stack's promotion on mixed-precision files.
                promoted = np.result_type(output.dtype, frame.dtype)
                if promoted != output.dtype:
                    wider = np.empty(shape, dtype=promoted)
                    wider[:offset] = output[:offset]
                    output = wider
            output[offset] = frame
        if isinstance(output, np.memmap):
            output.flush()
        if return_boxes:
            return output, boxes if found_box else None
        return output

    def _frame_positions(self, frames):
        """Select ordinal frame positions, independently of stored frame IDs."""
        start, end, step = frames
        if not isinstance(step, (int, np.integer)) or step < 1:
            raise ValueError("Frame stride must be a positive integer")
        start = max(0, start)
        end = self.n_frames if end is None else min(end, self.n_frames)
        return range(start, end, step)

    def close(self):
        """Close the HDF5 file handle."""
        if hasattr(self, "cndb") and self.cndb:
            self.cndb.close()
        self.cndb = None

    def __del__(self):
        self.close()

    @staticmethod
    def _load_topology_from_h5(h5_file, labels=None):
        """
        Reconstructs an OpenMM Topology object from HDF5 datasets.
        """

        if "topology" not in h5_file:
            return None

        grp = h5_file["topology"]
        atoms_arr = grp["atoms"][:]
        chain_ids = grp["chain_ids"][:]
        res_names = grp["res_names"][:]
        bonds_arr = grp["bonds"][:] if "bonds" in grp else []

        new_top = Topology()

        # 1. create Chains
        created_chains = [
            new_top.addChain(cid.decode("utf-8") if isinstance(cid, bytes) else cid)
            for cid in chain_ids
        ]

        # 2. create Residues and Atoms
        res_objs = {}
        atom_objs = []
        for i, atom_data in enumerate(atoms_arr):
            # Old fixed-width fields could split a UTF-8 character. The separate
            # types dataset contains the full label even in those files.
            name = atom_data["name"].decode("utf-8", errors="replace")
            elem_sym = (str(labels[i]) if labels is not None
                        else atom_data["element"].decode("utf-8", errors="replace"))
            res_idx = atom_data["res_idx"]
            chain_idx = atom_data["chain_idx"]

            # create Residue
            if res_idx not in res_objs:
                rname = res_names[res_idx]
                rname_str = rname.decode("utf-8") if isinstance(rname, bytes) else rname
                res_objs[res_idx] = new_top.addResidue(
                    rname_str, created_chains[chain_idx]
                )

            # create Atom
            try:
                elem_obj = Element.getBySymbol(elem_sym)
                if elem_obj.symbol != elem_sym:
                    elem_obj = elem_sym
            except KeyError:
                elem_obj = elem_sym
            atom_objs.append(new_top.addAtom(name, elem_obj, res_objs[res_idx]))

        # 3. create Bonds
        for idx1, idx2 in bonds_arr:
            new_top.addBond(atom_objs[idx1], atom_objs[idx2])

        return new_top

    @property
    def chain_info(self):
        """
        Returns a summary list of tuples: [(ChainID, NumAtoms), ...]
        """
        if self.topology is None:
            return []
        info = []
        for chain in self.topology.chains():
            n_atoms = sum(1 for _ in chain.atoms())
            info.append((chain.id, n_atoms))
        return info

    # As requested, this function is added to the Trajectory class
    def compute_rg_type(
        self, get_components: bool = False, custom_types: Optional[List] = None
    ):
        """
        Function to compute Radius of Gyration (Rg) classified by particle type.

        Parameters:
            get_components (bool): If True, returns both total Rg and its XYZ components.
                                Default is False.
            custom_types (list, optional): A list of custom bead types. If provided,
                                this will be used instead of self.chrom_seq.

        Returns:
            results (dict): A dictionary containing Rg data.
                - If get_components is False:
                    key: 'general' and each type name (e.g., 'A', 'B')
                    value: Corresponding Rg numpy array of shape (T,)
                - If get_components is True:
                    key: 'general' and each type name
                    value: A dictionary with:
                        - 'total': np.ndarray of shape (T,)
                        - 'components': np.ndarray of shape (T, 3)
        """

        bead_types = _type_result_labels(self.chrom_seq if custom_types is None else custom_types)
        # 1. Get coordinates and sequence from SELF
        # Dimension: (T, N, 3)
        all_positions = np.asarray(self.xyz(frames=[0, None, 1], bead_selection=None))

        if bead_types.shape[0] != all_positions.shape[1]:
            raise ValueError(
                f"bead_types length ({bead_types.shape[0]}) must match "
                f"number of beads in trajectory ({all_positions.shape[1]})"
            )

        def rg(positions):
            result = Analyzer.compute_RG(positions, return_components=get_components)
            if get_components:
                total, components = result
                return {"total": total, "components": components}
            return result

        results = {"general": rg(all_positions)}
        unique_types = np.unique(bead_types)
        if len(unique_types) > 1:
            for label in unique_types:
                results[str(label)] = rg(all_positions[:, bead_types == label, :])
        return results

    def compute_persistent_length_type(
        self,
        custom_types: Optional[List] = None,
        max_bond_sep: Optional[int] = None,
        boundary_mode: str = 'segment',
        device: str = 'auto',
        use_pbc: bool = True,
        positions: Optional[np.ndarray] = None,
        box_vectors: Optional[np.ndarray] = None,
        *,
        fit_space: str = "log",
        fit_max_s: Optional[int] = None,
    ):
        R"""
        Compute persistent length (Lp) classified by particle type.

        Compute bonds within each topology chain. At separation s, each
        segment with B bonds contributes B-s tangent pairs to the pooled
        correlation when s is within its computed range. Fit Lp after pooling.
        Without topology the bead sequence is treated as one chain.

        Persistent length is extracted from the tangent-tangent correlation:
            C(s) = <û_i · û_{i+s}>  ≈  exp(-s·b / Lp)
        where b is the mean bond length.

        Parameters
        ----------
        custom_types : list, optional
            A list of custom bead types.  If provided, used instead of
            ``self.chrom_seq``.
        max_bond_sep : int, optional
            Maximum measured separation. Defaults to half the number
            of bonds in each segment, capped at 200.
        fit_space : {"log", "raw"}
            Residual space for the exponential fit. Default is "log".
        fit_max_s : int, optional
            Inclusive upper limit for fitted steps, independent of max_bond_sep.
        device : str, default ``'auto'``
            Compute backend passed to ``Analyzer.compute_tangent_correlation``.
            ``'gpu'`` uses CuPy for acceleration (requires CuPy).
        use_pbc : bool, default ``True``
            If ``True`` and box vectors are available, apply the Minimum Image
            Convention (MIC) when calculating bond vectors.
        positions : np.ndarray, optional
            Pre-loaded positions array of shape ``(T, N, 3)``. If ``None``, calls
            ``self.xyz()``. Useful for providing concatenated coordinates from
            multiple replicas.
        box_vectors : np.ndarray, optional
            A constant orthorhombic box or one box per selected frame.
            For a subset or permutation, pass boxes in the same order as
            positions. The default is the full trajectory's box array.
        boundary_mode : str, default ``'segment'``
            How to handle type boundaries when computing per-type Lp.

            ``'segment'`` (default)
                For each type, find *contiguous* segments of that type along
                the chain.  Tangent correlations are computed strictly within
                each segment.  Bonds at the segment boundaries are included.

            ``'exclude_boundary'``
                Same as ``'segment'``, but additionally **removes** the first
                and last bond of each segment if the segment does not sit at
                the chain terminus.  This avoids any influence from the
                junction between different types.

            ``'include_boundary'``
                A bond is assigned to type X if **at least one** of its two
                endpoint beads has type X.  Tangent correlations for type X
                are then computed only between bonds that are both assigned to
                X **and** form a contiguous sub-sequence.

        Returns
        -------
        results : dict
            Keys are ``'general'`` and each unique type name (e.g. ``'A'``,
            ``'B'``).  Each value is a dict containing:

            - ``'tangent_corr'``    : np.ndarray, shape (max_s+1,) — C(s)
            - ``'contour_length'``  : np.ndarray, shape (max_s+1,) — s × ⟨b⟩
            - ``'Lp'``              : float — initial exponential length
            - ``'first_zero_s'``    : float — interpolated first zero in bond steps
            - ``'first_zero_length'``: float — first zero in contour units
            - ``'fit_separations'`` : array — initial consecutive steps with C(s) > 0.01
            - ``'Lp_se'``           : float — fit-based standard error of Lp
            - ``'Lp_ci95'``         : tuple — approximate 95% confidence interval
            - ``'mean_bond_length'``: float — average bond length for that subset
            - ``'fit_valid'``       : bool — finite positive estimate, usable for statistics
            - ``'fit_reliable'``    : bool — diagnostic for this curve alone
            - ``'fit_warnings'``    : tuple — diagnostic messages for finite estimates
            - ``'segment_diagnostics'`` : list — individual checks with zero-based,
              half-open bead bounds, independent of the pooled diagnostics
            - ``'fit_space'``       : str — residual space used for fit and score
            - ``'r_squared'``       : float — R^2 value of the fit
            - ``'fit_slope'``       : float — exponential rate per bond step
            - ``'fit_slope_se'``    : float — standard error of ``fit_slope``
            - ``'fit_cov'``         : np.ndarray — covariance matrix for slope
            - ``'fit_n_points'``    : int — number of points used in the fit
            - ``'fit_details'``     : str — details of fit reliability

        Notes
        -----
        For heterogeneous chains (e.g. A-B copolymer), the *general* result
        uses ALL bonds regardless of type, while each type entry only uses
        the bonds *within* contiguous segments of that type (subject to
        ``boundary_mode``). Each segment contributes its available pairs,
        even if it has too few separations for a standalone estimate.
        """

        bead_types = _type_result_labels(self.chrom_seq if custom_types is None else custom_types)
        box_to_use = box_vectors if use_pbc else None
        if positions is not None:
            all_positions = np.asarray(positions)
            if use_pbc and box_vectors is None:
                box_to_use = self.box_vectors
        elif use_pbc and box_vectors is None:
            all_positions, box_to_use = self.xyz(return_boxes=True)
        else:
            all_positions = self.xyz()

        if box_to_use is not None and np.ndim(box_to_use) == 3 and len(box_to_use) != len(all_positions):
            raise ValueError("Supply box_vectors for the selected frames or set use_pbc=False")

        n_beads = all_positions.shape[1]
        if bead_types.shape[0] != n_beads:
            raise ValueError(
                f"bead_types length ({bead_types.shape[0]}) must match "
                f"number of beads in trajectory ({n_beads})"
            )

        if use_pbc and box_vectors is None and box_to_use is not None and np.ndim(box_to_use) == 3:
            self._require_boxes(box_to_use, (0, None, 1))

        if boundary_mode not in {"segment", "exclude_boundary", "include_boundary"}:
            raise ValueError(f"Unknown boundary_mode {boundary_mode!r}")
        chains = self._chain_ranges(n_beads)

        def pooled(segments):
            curves = []
            diagnostics = []
            for start, stop in segments:
                bonds = stop - start - 1
                if bonds < 1:
                    continue
                result = Analyzer.compute_tangent_correlation(
                    all_positions[:, start:stop], max_s=max_bond_sep,
                    device=device, box_vectors=box_to_use,
                    fit_space=fit_space, fit_max_s=fit_max_s,
                )
                curves.append((bonds, result))
                diagnostics.append({
                    "start": start, "stop": stop,
                    "fit_valid": result["fit_valid"], "fit_reliable": result["fit_reliable"],
                    "fit_n_points": result["fit_n_points"], "r_squared": result["r_squared"],
                    "Lp": result["Lp"], "fit_details": result["fit_details"],
                })
            if not curves:
                result = Analyzer._summarize_tangent_correlation(
                    np.array([1.]), np.nan, fit_space=fit_space, fit_max_s=fit_max_s
                )
                result["fit_details"] = "No segments with bonds."
            elif len(curves) == 1:
                result = curves[0][1]
            else:
                size = max(len(r["tangent_corr"]) for _, r in curves)
                sums, counts = np.zeros(size), np.zeros(size, dtype=int)
                for bonds, curve in curves:
                    corr = curve["tangent_corr"]
                    pairs = bonds - np.arange(len(corr))
                    sums[:len(corr)] += corr * pairs
                    counts[:len(corr)] += pairs
                mean_length = sum(n * r["mean_bond_length"] for n, r in curves) / counts[0]
                result = Analyzer._summarize_tangent_correlation(
                    sums / counts, mean_length, fit_space=fit_space, fit_max_s=fit_max_s,
                )
            result["segment_diagnostics"] = diagnostics
            return result

        results = {"general": pooled(chains)}
        labels = np.unique(bead_types)
        if len(labels) > 1:
            for label in labels:
                segments = []
                for lo, hi in chains:
                    for start, stop in self._find_contiguous_segments(bead_types[lo:hi], label):
                        if stop - start < 2:
                            continue
                        start, stop = lo + start, lo + stop
                        if boundary_mode == "exclude_boundary":
                            start, stop = start + int(start > lo), stop - int(stop < hi)
                        elif boundary_mode == "include_boundary":
                            start, stop = max(lo, start - 1), min(hi, stop + 1)
                        segments.append((start, stop))
                results[str(label)] = pooled(segments)
        return results

    @staticmethod
    def _find_contiguous_segments(
        bead_types: np.ndarray, target_type
    ) -> List[Tuple[int, int]]:
        """
        Find contiguous runs of *target_type* in a 1-D type array.

        Parameters
        ----------
        bead_types : np.ndarray
            1-D array of bead type labels.
        target_type : str or comparable
            The type to search for.

        Returns
        -------
        list of (start, end)
            Each tuple gives the **bead** index range [start, end) of a
            contiguous segment of *target_type*.
        """
        mask = (bead_types == target_type)
        segments = []
        in_seg = False
        start = 0
        for i, val in enumerate(mask):
            if val and not in_seg:
                start = i
                in_seg = True
            elif not val and in_seg:
                segments.append((start, i))
                in_seg = False
        if in_seg:
            segments.append((start, len(mask)))
        return segments

    def xyz_wrapped(self, frames=(0, None, 1), bead_selection=None, xyz_cols=(0, 1, 2)):
        """
        Get the *WRAPPED* coordinates (inside the simulation box) for selected beads.

        This acts as a wrapper around self.xyz() but applies the periodic wrapping
        operation using self.box_vectors.

        Args:
            frames (list): [start, end, step]
            bead_selection (list/array): Indices of beads to retrieve.
            xyz_cols (list): Indices of dimensions to retrieve.

        Returns:
            np.ndarray: Wrapped coordinates with shape (T, N, 3).
        """
        coords_unwrapped, subset_boxes = self.xyz(
            frames=frames, bead_selection=bead_selection, xyz_cols=xyz_cols, return_boxes=True
        )
        if subset_boxes is None:
            logger.warning("No box vectors found. Returning unwrapped coordinates.")
            return coords_unwrapped
        self._require_boxes(subset_boxes, frames)
        box_lengths = _orthorhombic_lengths(subset_boxes)[:, np.asarray(xyz_cols)]
        return coords_unwrapped % box_lengths[:, np.newaxis, :]

    def _chain_ranges(self, n_beads):
        """Return half-open chain ranges in OpenMM topology order."""
        if self.topology is None:
            return [(0, n_beads)]
        if self.topology.getNumAtoms() != n_beads:
            raise ValueError("Topology particle count must match trajectory")
        ends = np.cumsum([0] + [length for _, length in self.chain_info])
        return list(zip(ends[:-1], ends[1:]))

    def check_if_wrapped(self):
        """Warn if a bond in the first frame crosses a minimum-image boundary."""
        box = self._box_at(0) if self.n_frames else self.box_vectors
        if box is not None and np.ndim(box) == 3:
            box = box[0] if len(box) else None
        if box is None or not np.any(box):
            logger.info("Cannot check wrapping without periodic box vectors.")
            return
        coords = self.xyz(frames=[0, 1, 1])[0]
        half_box = _orthorhombic_lengths(box) / 2
        for lo, hi in self._chain_ranges(len(coords)):
            if np.any(np.abs(np.diff(coords[lo:hi], axis=0)) > half_box):
                logger.warning("A bond exceeds half the box along an axis. Data may be wrapped.")
                return

    def get_distance_distribution_by_separation_and_type(
        self, 
        s: int = 1, 
        bead_types: Optional[np.ndarray] = None,
        start_frame: int = 0, 
        end_frame: Optional[int] = None, 
        sampling_step: int = 1,
        batch_size: int = 1000,
        wrapped: bool = False,
        device: str = 'auto'
    ) -> Dict[str, np.ndarray]:
        """Distances at contour separation s, within each topology chain.

        Frame bounds select ordinal positions once. With wrapped=True, distances
        use the minimum image of the selected orthorhombic boxes. Without native
        topology the particle array is treated as one linear chain. Rings use
        chain order without the shortest-ring-distance convention.
        """
        frames = [start_frame, end_frame, sampling_step]
        _, xp = resolve_array_backend(
            device,
            cupy_available=CUPY_AVAILABLE,
            cupy_module=cp,
            logger=logger,
            warn_on_fallback=False,
        )
        if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        boxes = None
        if wrapped:
            xyz, selected = self.xyz(frames=frames, return_boxes=True)
            if len(xyz):
                self._require_boxes(selected, frames)
                boxes = _orthorhombic_lengths(selected)
        else:
            xyz = self.xyz(frames=frames)
        bead_types = np.asarray(self.chrom_seq if bead_types is None else bead_types)
        if bead_types.dtype.kind == 'S':
            bead_types = np.char.decode(bead_types, 'utf-8')
        if bead_types.shape != (self.n_beads,):
            raise ValueError("bead_types must have one label per particle")
        if not isinstance(s, (int, np.integer)) or not 0 < s < self.n_beads:
            raise ValueError(f"Separation s must be between 1 and {self.n_beads-1}")
        if not len(xyz):
            return {}
        pairs = [(np.arange(lo, hi - s), np.arange(lo + s, hi))
                 for lo, hi in self._chain_ranges(self.n_beads) if hi - lo > s]
        if not pairs:
            return {}
        i = np.concatenate([pair[0] for pair in pairs])
        j = np.concatenate([pair[1] for pair in pairs])
        return self._calc_distances_worker(xyz, bead_types, i, j, batch_size, boxes, xp)

    @staticmethod
    def _calc_distances_worker(xyz, bead_types, i, j, batch_size, boxes, xp):
        # One pair/MIC implementation for both NumPy and CuPy backends.
        unique_types = np.unique(bead_types)
        masks = {}
        for t1, t2 in combinations_with_replacement(unique_types, 2):
            mask = ((bead_types[i] == t1) & (bead_types[j] == t2))
            if t1 != t2:
                mask |= ((bead_types[i] == t2) & (bead_types[j] == t1))
            if np.any(mask):
                key = f"{t1}-{t2}"
                if key in masks:
                    raise ValueError(f"Type labels produce ambiguous pair name {key!r}")
                masks[key] = xp.asarray(mask)
        results = {key: [] for key in masks}
        idx_i, idx_j = xp.asarray(i), xp.asarray(j)
        for start in range(0, len(xyz), batch_size):
            stop = min(start + batch_size, len(xyz))
            coords = xp.asarray(xyz[start:stop])
            dr = coords[:, idx_j, :] - coords[:, idx_i, :]
            if boxes is not None:
                lengths = xp.asarray(boxes[start:stop])[:, None, :]
                dr -= lengths * xp.rint(dr / lengths)
            distances = xp.linalg.norm(dr, axis=2)
            for key, mask in masks.items():
                values = distances[:, mask].ravel()
                results[key].append(values if xp is np else cp.asnumpy(values))
        return {key: np.concatenate(values) for key, values in results.items()}


# --- External Wrappers (For Backward Compatibility / Functional Style) ---
def load_trajectory(traj_instance, filename):
    return traj_instance.load(filename)


def get_xyz(
    traj_instance, frames=(0, None, 1), bead_selection=None, xyz_cols=(0, 1, 2)
):
    return traj_instance.xyz(frames, bead_selection, xyz_cols)


def close_trajectory(traj_instance):
    traj_instance.close()


def save_pdb(chrom_dyn_obj, **kwargs):

    filename = kwargs.get(
        "filename",
        os.path.join(
            chrom_dyn_obj.output_dir,
            f"{chrom_dyn_obj.name}_{chrom_dyn_obj.simulation.currentStep}.pdb",
        ),
    )

    PBC = kwargs.get("PBC", False)

    # Unique residue names for different chains
    residue_names_by_chain = [
        "GLY",
        "ALA",
        "SER",
        "VAL",
        "THR",
        "LEU",
        "ILE",
        "ASN",
        "GLN",
        "ASP",
        "GLU",
        "PHE",
        "TYR",
        "TRP",
        "CYS",
        "MET",
        "HIS",
        "ARG",
        "LYS",
        "PRO",
    ]

    # Get atomic positions
    state = chrom_dyn_obj.simulation.context.getState(
        getPositions=True, enforcePeriodicBox=PBC
    )
    positions = state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
    topology = chrom_dyn_obj.topology  # OpenMM Topology

    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    with open(filename, "w") as pdb_file:
        pdb_file.write(f"TITLE     {chrom_dyn_obj.name}\n")
        if PBC:
            # get box vectors
            box = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom)
            a, b, c = _orthorhombic_lengths(box)
            # PDB CRYST1 format: lenA lenB lenC alpha beta gamma SpaceGroup
            pdb_file.write(
                f"CRYST1{a:9.3f}{b:9.3f}{c:9.3f}  90.00  90.00  90.00 P 1           1\n"
            )

        pdb_file.write(f"MODEL     {chrom_dyn_obj.simulation.currentStep}\n")

        atom_index = 0
        chain_index = -1
        for chain in topology.chains():
            chain_index += 1
            if chain_index > 9:
                chain_id = "9"  # Reuse chainID
            else:
                chain_id = str(chain_index)

            # Assign unique residue name per chain
            res_name = residue_names_by_chain[chain_index % len(residue_names_by_chain)]

            for residue in chain.residues():
                for atom in residue.atoms():
                    pos = positions[atom_index]
                    atom_serial = atom_index + 1
                    atom_name = "CA"  # placeholder
                    res_seq = residue.index + 1  # constant or can be residue.index + 1
                    element = "C"  # consistent with 'CA'

                    pdb_line = (
                        f"ATOM  {atom_serial:5d} {atom_name:^4s} {res_name:>3s} {chain_id:1s}"
                        f"{res_seq:4d}    {pos[0]:8.3f}{pos[1]:8.3f}{pos[2]:8.3f}  "
                        f"1.00  0.00           {element:>2s}\n"
                    )
                    pdb_file.write(pdb_line)
                    atom_index += 1

        pdb_file.write("ENDMDL\n")
    chrom_dyn_obj.logger.info(f"PDB saved to {filename}")
