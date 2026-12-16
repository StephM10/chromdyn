# 15 December 2026 · PR #3 review

[Review](https://github.com/s-brahmachari/chromdyn/pull/3#issuecomment-7750318310) · [Previous maintenance report](UPDATE_REPORT_2026-12-02.md)

## What changes for existing runs

- **Equilibration.** `run(report=False)` and `pause_reporters()` silence coordinate and energy output. Stability checks continue at the configured interval. `save_forcefield` controls the parameter snapshot. Use `force_reinitialize=False` to record outliers without resetting velocities. Integrators without a known thermal scale require `stability_reference_energy` or `stability_check=False` at setup.
- **Optimization.** `method="sgd"` retains the upstream full-gradient step `lambda_t - eta * grad`. The experiment mask still excludes filtered or zero contacts. There is no stochastic subsampling in this update. The default optimizer remains Adam.
- **Potential.** The type interaction defaults changed from `mu=5.0, rc=1.5` to `mu=2.0, rc=2.0`. Pin the old values to reproduce earlier potentials. The integration test explicitly uses `mu=2.0, rc=1.75`.
- **Randomness.** Synthetic Hi-C maps and velocity resets have separate local random generators seeded with 42 by default. Use distinct seeds across replicas. Initial structures and integrator noise keep their existing seed policies.

## Analysis and compatibility

- Tangent correlations pool within-chain pairs before fitting persistence length. Wrapping diagnostics compare each within-chain bond component with half the corresponding box length. Pass matching boxes when subsetting or reordering frames.
- Integer Hi-C counts retain fractional diagonal means. Either sign of a neighbor offset addresses both mirrored diagonals. Single-type gyration results expose the same fields as mixed-type results. Analysis selects a usable CPU or CUDA backend automatically.
- Positional force-group arguments, OpenMM mass quantities and per-bead radii are supported. Force-field reports include particle parameters and cutoff distances. PDB export creates missing directories.
- Animation accepts named colors, hex codes, RGBA arrays and per-bead radii. Coordinate wrapping requires both `PBC=True` and `wrap=True`. Save failures and unsupported extensions raise exceptions.

## Verification

The animation checks render a full frame on an Agg canvas before comparing per-bead RGB values and marker sizes. This avoids reading an unprojected 3D collection after pyplot closes the figure. The ten visualization checks pass on Matplotlib 3.10.9 and 3.11.2.

Run the same subset from the repository root with the test dependencies installed.

```bash
python -m pytest -q tests/test_hetero_analysis_viz.py tests/test_trajectory_frame_selection.py -k "animation or visualization"
```

The Windows suite passed all 304 tests with GPU comparisons enabled. A two-bead OpenMM Reference case detected both injected outliers across six combinations of reporting mode and force-field file output. A five-frame CNDB test verifies the contact average and full parameter update.

| Local comparison | Earlier implementation | Selected implementation | Check |
|---|---:|---:|---|
| Read 20,000 frames × 800 beads | 2.559 s | 2.053 s | Identical float64 buffer hashes |
| Peak process memory during that read | 1,091 MiB | 682 MiB | Median across five runs per version |
| Build an 800 × 800 matrix of diagonal means, float64 | 22.11 ms | 12.66 ms | Equal arrays |
| Same operation on int32 counts | 14.49 ms | 5.74 ms | Equal float64 arrays |

Read timings compare the review branch with the merged reader in alternating fresh processes after warm-up. Matrix timings compare indexed diagonal writes with SciPy Toeplitz construction over 21 interleaved runs per method. The contact map uses 40 evenly spaced frames from the same trajectory. These timings apply to this workload and machine.
