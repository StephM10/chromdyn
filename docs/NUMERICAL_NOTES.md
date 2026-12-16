# Numerical conventions and corrected behavior

## Friction and thermal energy

OpenMM's builtin Brownian integrator uses the inverse-time friction parameter
gamma. Its displacement has deterministic mobility `1/(m*gamma)` and thermal
variance per component `2*RT*dt/(m*gamma)`.

`ActiveBrownianIntegrator` uses physical drag `g` directly:

```text
dx = (f+p)*dt/g + sqrt(2*RT*dt/g)*xi
```

Consequently `g=m*gamma` is needed to compare the two models at a given mass.
The active-Brownian displacement does not depend on particle mass. The public
`friction` argument supplies `g` for `active-brownian`, and supplies `gamma` for
builtin Brownian, builtin Langevin, and `active-langevin`. No per-particle drag
extension is introduced by these fixes. See the [OpenMM equations](https://docs.openmm.org/latest/userguide/theory/04_integrators.html#brownianintegrator).

The existing active-integrator numerical constant `RT=0.008314*T` is retained.
Active Langevin recomputes its half-step from the current step size each step.
Its OU variance uses an algebraically equivalent expression that avoids
cancellation for small time-step ratios; its integration ordering is unchanged.

## Frames, contour pairs, and periodic distances

CNDB numeric frame keys are sorted numerically while preserving their original
strings, including zero padding. `Trajectory.xyz(frames=[start,end,stride])`
selects ordinal positions in that sequence; `end` is exclusive. Coordinates and
box vectors use the same positions. Memory, batched, and memmap reads share this
selection rule. The legacy `TrajectoryLoader.load(...,d=...)` keeps its existing
frame-ID divisibility rule (`int(key) % d == 0`).

For type-resolved distances at contour separation `s`, pairs are constructed
within each topology chain. For chains `[A0,A1]` and `[B0,B1]`, `s=1` includes
`A0-A1` and `B0-B1`; it excludes `A1-B0`. Without topology, the array is treated
as one linear chain. Ring chains retain chain-order separation, without a
shortest-ring-contour convention.

`wrapped=True` requests minimum-image distances and requires recorded box data.
For an orthorhombic box with positive lengths L, the displacement is
`dr -= L*round(dr/L)`. This differs from merely placing each coordinate inside
the box. The wrapping/MIC and PDB paths validate the orthorhombic-box convention;
tilted boxes require a separate implementation. CPU and GPU distance workers
use the same pairing and displacement calculation.

Hi-C excludes self contacts on all backends. PBC multiprocessing includes every
selected frame and weights each partition by its actual frame count. CUDA
unavailability routes nonperiodic calculations to the CPU streaming reader.

With topology, Hi-C normalization fixes first neighbors along each ordered chain
to 1 and calibrates the mean of unique within-chain second neighbors to `p2`.
A recorded end-to-end bond closes a ring. Interchain contacts retain their
normalized values. For two linear chains (0, 1, 2) and (3, 4, 5), only
(0, 2) and (3, 5) set the second-neighbor scale. Pair (2, 3) is interchain.
Pass an OpenMM topology, a topology table or a CNDB with matching bead
order to `normalize_hic(raw_contacts, topology=...)`.

## Lengths and PDB export

CNDB coordinates are retained as recorded. Contact cutoffs and other analysis
length parameters must use the same numerical length scale as those coordinates.
Reduced-unit simulations do not acquire a physical calibration from this reader.

PDB is a separate export boundary: OpenMM positions and box vectors are both
converted to angstroms before writing. Thus a context coordinate of 1 nm is
written as 10 angstroms, and a context box length of 10 nm as 100 angstroms.
The coordinate-to-box ratio is preserved. See the [wwPDB coordinate specification](https://www.wwpdb.org/documentation/file-format-content/format33/sect9.html#ATOM).

## Nadam

`method="nadam"` implements Dozat's Algorithm 8 with constant momentum
`mu_t=beta1`, without a warm-up schedule:

```text
m_t = beta1*m_(t-1) + (1-beta1)*gradient_t
v_t = beta2*v_(t-1) + (1-beta2)*gradient_t^2
direction_t = beta1*m_t/(1-beta1^(t+1))
              + (1-beta1)*gradient_t/(1-beta1^t)
vhat_t = v_t/(1-beta2^t)
w_t = w_(t-1) - eta_t*direction_t/(sqrt(vhat_t)+epsilon)
```

Reference: Timothy Dozat, *Incorporating Nesterov Momentum into Adam* (2015),
[Algorithm 8](https://cs229.stanford.edu/proj2015/054_report.pdf). The source
comment records the same reference. This corrects the previous update rule;
continuing from old moment arrays applies the corrected rule on subsequent steps.
When loading moment arrays, supply the next iteration through the existing `it`
constructor argument.

RMSProp retains `rho=beta1`. Cosine learning rates retain their periodic
continuation after the first minimum at `scheduler_T_max`. Neither convention
is changed by this bug-fix set. Optimizer calls leave caller-owned contact
matrices unchanged, including read-only arrays.

## Stability and output ownership

Stability checks read the current active-integrator `kbT`, or the builtin
integrator's current temperature. Dimensionless thresholds normally use energy
per particle divided by `1.5*RT`. At zero temperature, only finiteness is checked
unless a positive `stability_reference_energy` is supplied to `simulation_setup`
(or `reference_energy` to `StabilityReporter`), in kJ/mol per particle.

Overdamped integrators use potential-energy diagnostics and do not reset
velocities or apply kinetic-temperature thresholds. For the current active
Brownian model, context velocities do not enter its position update. An unknown
custom integrator needs an explicit reference energy. Non-finite monitored
energies are written to the stability report and raise `FloatingPointError`.

`write_logs=False` disables the log file; it allows trajectory, energy, stability,
and force-field outputs. A run with every output disabled creates no output
directory. Each simulation owns independent logging handlers.

`run(..., report=False)` temporarily detaches trajectory and energy output and
restores the original reporter list on success or failure. Both this mode and
`pause_reporters()` leave stability checks and third-party reporters active.
`save_forcefield` controls only the setup snapshot. Disable stability checks
explicitly with `stability_check=False`. Use `force_reinitialize=False` to
record outliers without resetting velocities. `stability_seed=42` controls
the velocity reset sequence independently of the integrator's noise.

`run()` returns `None`. `save_reports()` finalizes and detaches owned report files;
external reporters remain attached and open. `close()` also closes owned log
handlers. Both finalization methods are safe to call repeatedly.


## Analysis acceleration, writhe, and GPU batching

MSD (`Analyzer.compute_msd` and `Analyzer.compute_msd_average`) shifts each bead
trajectory by its initial frame in `float64` before FFT and prefix-sum
evaluation, accumulates `S1` in `float64`, enforces `msd[0] = 0`, and pads
transforms with `scipy.fft.next_fast_len` while combining all three spatial power
spectra before a single inverse rFFT. GPU shifted coordinates and spectra also
use `float64`; downcasting those terms can make small-lag MSD negative on long
ballistic trajectories even after removing a coordinate offset. Spatial velocity correlation
(`Analyzer.calculate_spatial_vel_corr`) shares a single vectorized CPU/GPU
implementation with `float64` geometry/velocity products on both backends,
using `searchsorted` against the exact `float32` bin edges and
flattened `bincount` accumulation, preserving identical `NaN` behavior for empty
bins.

`Analyzer.compute_writhe_single_curve`, `Analyzer.compute_writhe_between_curves`,
and `Analyzer.compute_writhe_trajectory` default to `method="vectorized"` with
degenerate zero-normal guards and open-curve (`closed=False`) segment bounds;
all public writhe entry points reject NaN/Inf coordinates with `ValueError`,
keeping invalid trajectories distinct from finite degenerate geometry;
passing `method="legacy"` selects the original pairwise scalar implementation.

## CUDA Hi-C precision

```python
from chromdyn import HiCManager

hm = HiCManager()
contacts = hm.gen_hic_from_cndb("run.cndb", platform="CUDA")
weak = hm.gen_hic_from_cndb(
    "run.cndb", platform="CUDA", gpu_contact_function="sigmoid"
)
```

The same keyword works with `gen_pbc_hic_from_cndb`. CPU calls and automatic
CPU fallback keep the original double-precision calculation. The CPU PBC
result is rounded to FP32 at the output boundary. CUDA produces an FP32 raw
map. Topology-aware normalization can subsequently promote the result.

The host computes each frame's arithmetic centroid and subtracts it in FP64.
For periodic frames it first expresses positions relative to the first bead
and maps those displacements to the nearest orthorhombic image. The GPU
still applies the minimum-image convention to each pair. Zero box matrices
denote nonperiodic frames. The input file and caller's arrays remain unchanged.

This preserves small separations near large common offsets. For example,
rounding 100000000 and 100000002 directly to FP32 makes their separation
zero. Centering first gives −1 and +1. A separation across a box of length
1000000 from 0 to 999999.9 should be 0.1. Centering alone can give 0.125,
while mapping the displacement first gives approximately 0.100000001.
Very large spatial extents and coordinates already rounded in the input file
can still limit distance accuracy.

Coordinates, box lengths, pair differences and the running sum use FP32 on
CUDA. This halves storage for these arrays relative to FP64. At 20,000 beads,
the dense difference tensor and sum alone require 4.8 GB and 1.6 GB in FP32.
Other temporaries require additional memory. Frame batching limits input
transfers but does not remove the quadratic cost of a dense map.

### Why sigmoid can preserve weak contacts

For `x = mu * (rc - r)`, both options evaluate the same mathematical function.

- `"tanh"` (default) evaluates `0.5 * (1 + tanh(x))`. For negative x of large
  magnitude, tanh rounds close to −1. Adding 1 cancels leading digits and
  can return zero for a nonzero probability.
- `"sigmoid"` evaluates `sigmoid(2*x)`. Set `e = exp(-2*abs(x))` and use
  `e/(1+e)` for negative x or `1/(1+e)` otherwise. This avoids cancellation
  and overflow in the exponential. Extremely small probabilities can still
  underflow.

For a single contact with `mu=rc=2` and `r=2+log(999999)/4`, the exact
probability is 1e-6. A local CUDA FP32 calculation gave approximately
1.013279e-6 with tanh and 9.999998e-7 with sigmoid. The relative errors
were about 1.33% and 0.00002%, respectively. The advantage concerns the
evaluation of weak contacts. Coordinate rounding and accumulation over
many frames contribute separate errors. When `p` is supplied, the original
power law overrides both functions for `r > rc`.

### CUDA validation example

For a reproducible input, use `np.random.default_rng(42).normal(0, 2, (300, 600, 3))`,
`mu=rc=2`, no power-law tail and no periodic box. Timings below are medians
of five interleaved runs after warm-up on one GPU, including host centering
and transfers, excluding file I/O. Errors compare raw maps with the previous
FP64 CUDA implementation on the same frames.

| Implementation | Time | Maximum absolute difference |
| --- | ---: | ---: |
| FP64 tanh | 320 ms | reference |
| FP32 tanh | 121 ms | 1.20e-7 |
| FP32 sigmoid | 131 ms | 1.17e-7 |

Translating every coordinate by 1e8 changed the FP32 tanh map by at most
5.22e-8. A separate 20,000-frame, six-bead test showed a maximum absolute
difference of 1.53e-6 or less for both FP32 paths against a CPU FP64
reference. These examples describe the tested cases, not a general error bound.

## Distribution scope

Package discovery includes only `chromdyn` and its subpackages. CI validates the
wheel with `scripts/check_wheel_contents.py`, rejecting local experiments or
build directories. Build from a clean source tree: stale `build/lib` contents
from an older discovery configuration can otherwise survive a local rebuild.


## Analysis array backend and oscillatory trap group

Analysis methods (`Analyzer` and `Trajectory`, and `HiCManager`) resolve their
NumPy/CuPy compute backend through `chromdyn._backend.resolve_array_backend`,
accepting `'auto'`, `'cpu'`, `'gpu'`, and `'cuda'` (case-insensitive) and
checking `cupy.cuda.runtime.getDeviceCount() > 0` with safe CPU fallback when no
CUDA device or driver is available. OpenMM simulation execution remains managed
separately by `PlatformManager`.

`ForceFieldManager.apply_oscillatory_tweezer` now defaults to force group `10`
to avoid sharing default group `8` with `constrain_monomer_pos`.
