"""Compare reopening a CNDB against sharing one read across MSD and persistence.

Run from the repository root.
    python -m scripts.compare_replica_reads REP1.cndb REP2.cndb REP3.cndb --out paired.json
"""
import argparse
import cProfile
from contextlib import closing
import json
from pathlib import Path
import statistics
import time

import numpy as np
from chromdyn.traj_utils import Analyzer, Trajectory


def analyze(paths, shared):
    output = []
    groups = [("msd", "lp")] if shared else [("msd",), ("lp",)]
    for path in paths:
        replica = {}
        for group in groups:
            with closing(Trajectory(path)) as traj:
                stride = (traj.n_frames + 31) // 32
                xyz = traj.xyz(frames=(0, None, stride))
                boxes = None if traj.box_vectors is None else traj.box_vectors[::stride]
                if "msd" in group:
                    replica["msd"] = Analyzer.compute_msd_average(xyz, np.asarray(traj.chrom_seq), platform="cpu")
                if "lp" in group:
                    replica["lp"] = traj.compute_persistent_length_type(
                        positions=xyz, box_vectors=boxes, max_bond_sep=64, device="cpu")
        output.append(replica)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replicas", type=Path, nargs="+")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    modes = {"reopen": False, "reuse": True}
    times = {name: [] for name in modes}
    for i in range(8):
        values = {}
        for name in (list(modes) if i % 2 == 0 else reversed(modes)):
            start = time.perf_counter()
            values[name] = analyze(args.replicas, modes[name])
            dt = time.perf_counter() - start
            if i:
                times[name].append(dt)
        np.testing.assert_equal(values["reopen"], values["reuse"])
    medians = {k: statistics.median(v) for k, v in times.items()}
    report = dict(replicas=len(args.replicas), frames_per_replica=32, warmup_pairs=1,
                  alternating_pairs=7, identical_complete_results=True, wall_s=times, median_s=medians)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name, shared in modes.items():
        profiler = cProfile.Profile()
        profiler.runcall(analyze, args.replicas, shared)
        profiler.dump_stats(str(args.out.with_suffix("." + name + ".prof")))
    print(json.dumps(report))
