"""Profile chromdyn on local CNDB trajectories. Run from the repository root.

python -m scripts.profile_analysis RUN.cndb --pbc PERIODIC.cndb --out RESULTS
"""

import argparse
import cProfile
import json
import logging
import os
from pathlib import Path
import platform
import statistics
import tempfile
import time

import h5py
import numpy as np
import scipy

from chromdyn.hic_utils import HiCManager
from chromdyn.traj_utils import Analyzer, Trajectory, _sorted_frame_keys


class ProfileLogger(logging.Logger):
    def warning(self, msg, *args, **kwargs):
        if "Multiprocessing failed" in str(msg):
            raise RuntimeError(msg)
        super().warning(msg, *args, **kwargs)


def periodic_window(source, target):
    """Copy 24 evenly spaced original snapshots with their boxes, IDs and topology."""
    with h5py.File(source, "r") as src, h5py.File(target, "x") as dst:
        keys = _sorted_frame_keys(src)
        if len(keys) < 20:
            raise ValueError("Use a periodic input with at least 20 frames to exercise two workers")
        for name in ("types", "topology"):
            if name in src:
                src.copy(name, dst)
        indices = np.linspace(0, len(keys) - 1, min(24, len(keys)), dtype=int)
        for i in indices:
            key = keys[i]
            if "box" not in src[key].attrs:
                raise ValueError(f"Periodic frame {key} has no box")
            src.copy(key, dst)
        return {"source_frames": len(keys), "beads": src[keys[0]].shape[0],
                "frame_ids": [keys[i] for i in indices]}


def persistence_replicas(paths):
    """Run a separate type-resolved fit on up to 32 frames of each real replica."""
    for path in paths:
        traj = Trajectory(path)
        try:
            if not traj.n_frames:
                raise ValueError(f"Empty persistence input: {path}")
            stride = (traj.n_frames + 31) // 32
            positions = traj.xyz(frames=(0, None, stride))
            boxes = None if traj.box_vectors is None else traj.box_vectors[::stride]
            traj.compute_persistent_length_type(
                positions=positions, box_vectors=boxes, max_bond_sep=64, device="cpu"
            )
        finally:
            traj.close()


def benchmark(args, tempdir):
    report = {
        "python": platform.python_version(), "os": platform.platform(),
        "numpy": np.__version__, "scipy": scipy.__version__, "h5py": h5py.__version__,
        "hdf5": h5py.version.hdf5_version, "cpu_count": os.cpu_count(), "stages": {},
    }
    def measure(name, operation):
        samples = []
        for _ in range(args.repeat):
            start = time.perf_counter()
            result = operation()
            samples.append(time.perf_counter() - start)
            del result
        report["stages"][name] = {"wall_s": samples, "median_s": statistics.median(samples)}
        if args.cprofile:
            profiler = cProfile.Profile()
            profiler.runcall(operation)
            profiler.dump_stats(str(args.out / (name + ".prof")))
        print(name, report["stages"][name], flush=True)

    def open_close():
        traj = Trajectory(args.cndb)
        traj.close()

    hic = HiCManager(logger=ProfileLogger("chromdyn.profile", logging.WARNING))
    measure("open_cndb", open_close)
    traj = Trajectory(args.cndb)
    try:
        report.update(frames=traj.n_frames, beads=traj.n_beads,
                      dtype=str(traj.cndb[traj.frame_keys[0]].dtype),
                      compression=traj.cndb[traj.frame_keys[0]].compression)
        measure("read_xyz", traj.xyz)
        stride = max(1, (traj.n_frames + 1023) // 1024)
        xyz = traj.xyz(frames=(0, None, stride))
        types = np.asarray(traj.chrom_seq)
        report["resident_frames"] = len(xyz)
        measure("msd_cpu", lambda: Analyzer.compute_msd_average(xyz, types, platform="cpu"))
        measure("tangent_cpu", lambda: Analyzer.compute_tangent_correlation(
            xyz[:32], max_s=64, device="cpu"))
        measure("writhe_vectorized", lambda: Analyzer.compute_writhe_single_curve(
            xyz[0], closed=False))
    finally:
        traj.close()
    stride = max(1, (report["frames"] + 63) // 64)
    report["hic_stride"] = stride
    measure("hic_cpu", lambda: hic.gen_hic_from_cndb(
        args.cndb, skip_frames=stride, platform="CPU", parallel=False))
    if args.pbc:
        sample = Path(tempdir) / "pbc_window.cndb"
        report["periodic_window"] = periodic_window(args.pbc, sample)
        previous = None
        for name, parallel in (("pbc_serial", False), ("pbc_pool", True)):
            def contacts():
                return hic.gen_pbc_hic_from_cndb(sample, parallel=parallel, platform="CPU")
            measure(name, contacts)
            current = contacts()
            if previous is not None:
                report["pbc_max_abs_difference"] = float(np.max(np.abs(current - previous)))
                np.testing.assert_allclose(current, previous, rtol=2e-6, atol=2e-7)
            previous = current
    if args.persistence_replicas:
        report["persistence_replicas"] = len(args.persistence_replicas)
        measure("persistence_replicas_cpu", lambda: persistence_replicas(args.persistence_replicas))
    (args.out / "timings.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cndb", type=Path)
    parser.add_argument("--pbc", type=Path)
    parser.add_argument("--persistence-replicas", type=Path, nargs="+", metavar="CNDB",
                        help="also time type-resolved persistence for these replicas")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--cprofile", action="store_true")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out) as tempdir:
        benchmark(args, tempdir)


if __name__ == "__main__":
    main()
