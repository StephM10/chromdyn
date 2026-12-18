# Changelog

## Unreleased

### Changes that affect existing runs

- Persistence length fits now stop at the first missing correlation or
  `C(s) <= 0.01` and report the first zero separately. Use `fit_space="raw"`
  for direct exponential regression or keep the default `"log"`. Set
  `fit_max_s` to limit the fit without truncating the measured curve.
- Use `fit_valid` to collect finite positive estimates. `fit_reliable` flags
  curve quality. Individual segment checks appear in `segment_diagnostics`
  and no longer veto a pooled fit. Short segments contribute available pairs.
- Type-to-type interactions now default to `mu=2.0, rc=2.0`. Pass
  `mu=5.0, rc=1.5` to reproduce the previous potential.
- Active Brownian dynamics stores its active force separately from velocity.
  Use `ActiveBrownianIntegratorLegacy` to compare with older runs. Active
  Langevin half-steps now follow changes to the time step.
- `run(report=False)` and `pause_reporters()` suppress trajectory and energy
  output while stability checks continue. Use `stability_check=False` to opt
  out. An integrator without a known thermal scale needs an explicit
  `stability_reference_energy` when monitoring is enabled. Nonfinite monitored
  energies stop the run. Overdamped dynamics skips velocity resets.
- `method="sgd"` retains the original full-gradient update. Nadam applies
  Dozat's constant-momentum correction. Record the version when continuing
  from a checkpoint. Switching to an optimizer with missing moments now
  requires an explicit restart after the first update.
- CUDA Hi-C uses FP32 geometry and accumulation after FP64 centering on the
  host. The default remains `gpu_contact_function="tanh"`. Use `"sigmoid"`
  for small probabilities. See [precision and examples](docs/NUMERICAL_NOTES.md#cuda-hi-c-precision).
- Energy reports write one column per force group. Force-field reports
  include per-particle parameters and cutoff distances. Synthetic contact
  maps and velocity resets use independent local seeds, both defaulting to 42.
- Animations accept per-bead radii and Matplotlib colors. Wrapping requires
  both `PBC=True` and `wrap=True`. Invalid extensions and save failures
  raise exceptions. PDB coordinates and box lengths now both use angstroms.

### Which results to revisit

| Earlier workflow | Recommended action |
|---|---|
| Frame keys ordered as text, nonconsecutive frame IDs or distance distributions with nonzero start or stride | Recompute time-dependent quantities and distributions from the original CNDB using numeric frame order and a single selection. |
| Wrapped distances or pairs crossing a chain boundary | Recompute with matching orthorhombic boxes and topology. Check the physical choice between ordinary and minimum-image contacts. |
| PBC Hi-C with uneven worker partitions or nonzero self contacts | Regenerate maps with all selected frames and a zero diagonal. Recompute downstream normalization. |
| Multi-chain Hi-C or linear ends treated as neighbors | Renormalize the raw contact map with the correct topology. Matrix-only calls retain legacy indexing. Recompute fractional diagonal means from integer counts if truncated. |
| Multiple chains or unequal type segments in persistence fits | Recompute the tangent correlation and fit using within-chain pair counts at each separation. |
| Later positive lobes, excluded short segments or persistence distributions filtered by fit quality | Recompute local lengths and report the fit space, retained separations and number of invalid estimates. |
| Large absolute coordinates rounded before computing distances | Recompute contacts from the highest-precision trajectory available. Centering cannot recover digits already lost in the file. |
| Long-lag velocity correlations, negative short-lag GPU MSD or spatial bins near boundaries | Recompute the affected curves using the corrected precision paths. |
| PDB exported with inconsistent coordinate and box scales | Export again from the original positions and box. |
| Dynamics affected by an outdated time step, invalid force gradient, unintended force removal or an incorrect confinement potential | Check the actual forces and integrator settings. Rerun affected simulations before comparing derived observables. |
| Optimization runs affected by a biased input map or the earlier Nadam formula | Rebuild affected targets and resume from the last valid checkpoint or restart the fit. |

### Additional capabilities

The package supports heterogeneous masses and radii, periodic metadata,
type-resolved structure and dynamics, batched trajectory analysis, vectorized
writhe and oscillatory harmonic traps. The scalar writhe path remains available
as `method="legacy"`.

See the [numerical conventions](docs/NUMERICAL_NOTES.md) and
[contribution history](docs/CONTRIBUTIONS.md).
