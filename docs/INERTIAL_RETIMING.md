# Inertia-aware phase timing proposal — experimental stage 2a

Run the existing CLI:
```sh
python solver.py retime body.json solved.json options.json timing_plan.json
```
The body must contain a rigid rig and explicit mass, center of mass and inertia tensors. The target must be an FK-consistent `sam.skeletal.solved.v1` with matching rig and original author keys. All inputs are read-only; the output path must be new.

Example options (frame numbers are illustrative):
```json
{
  "schema": "kineforge.retime.v1",
  "movableKeys": [{"frame": 30, "minFrame": 25, "maxFrame": 35}],
  "protectedRanges": [{"start": 60, "end": 70}],
  "maxEvaluations": 32,
  "minimumTimeRate": 0.15,
  "maxPeakIncreaseFraction": 0.05,
  "staticContactOptions": {"anchorToleranceM": 0.002, "speedToleranceMps": 0.1}
}
```

Only listed interior author keys may change frame numbers, within inclusive integer bounds containing their original time. All unlisted keys, endpoints, FPS and total duration remain fixed. Protect contact/impact/release timing and authored holds explicitly. Protected ranges retain identity at every included sample and the adjacent samples. Existing positional contact ranges are protected by default. Explicit staticContactOptions allow retiming within legacy stationary joint-anchor contact ranges, while pinning their boundary samples and neighbors and checking source and candidate anchor gap and speed against both supplied tolerances. This is sampled geometric support, not contact dynamics. Kinematic contact ranges remain protected. Physical contact schedules, external kinematic translations/options and prescribed local offsets are rejected, not silently resampled.

## Algorithm and gates

For each candidate, construct a piecewise quintic displacement map from output time to source time. It is C2, with unit rate and zero second derivative at the knots; analytically reject any interval whose minimum derivative is below minimumTimeRate. A pinned key is not a stop. A genuine stop can remain a stop because this planner does not invent a new geometric trajectory. Reconstruct the path between source samples with SO(3) and root splines and rigid FK. Source geometry at original samples is the baseline; fractional-sample reconstruction is approximate.

The existing Newton–Euler evaluator calculates gravity-free inertial segment forces and subtree moments. Optimize the mean of baseline-normalized peak/RMS torque, peak/RMS force and RMS torque rate. These are engineering screening metrics, not actuator effort or an energy optimality criterion. Gravity is disabled deliberately to isolate inertia. Candidate peak force, moment and world angular step must not increase beyond the configured fraction (default 5%); 170-degree world steps are rejected. The original timing is always a candidate. Search is deterministic bounded coordinate search (two sweeps, up to 128 distinct attempts, default 32), not global optimization.

Output `kineforge.retime.plan.v1` includes the original and proposed author keys (only frame numbers change), source-frame map, candidate diagnostics, static-support results, input SHA-256 hashes from the CLI, and `UNCHANGED` or `TIMING_CANDIDATE`. A plan is not a solved clip. Do not feed it to the editor or engine as an animation. Apply the timing proposal only with an explicit re-solve and revalidate keys, passage/stop speed, hold intervals, geometry, joint/actuator limits, contacts, mesh and engine behavior. Private estimated mass properties do not become calibrated physical models.

## Verification

Run `python -m unittest discover -s tests -p test_retiming.py -v`. The two-joint synthetic fixture uses a short large swing followed by a smaller return. The local offline run (8 tests) moved the interior key from frame 26 to 37 with fixed endpoints 1 and 101. Peak gravity-free subtree moment decreased from 91.043 to 62.896 N·m; the overall normalized score decreased from 1 to 0.655. The fixture is synthetic and is not game or actuator validation. Tests also cover stationary support, protected ranges, monotonic-map rejection, invalid FK, unsupported contact mode, missing mass data, and no-movable-key behavior.

The initial RED test failed on the missing module. A subsequent analytic test used a mistaken 0.1 minimum-rate threshold for a map whose actual minimum is 0.11184; corrected the test to 0.15 and reran. No acceptance gate was relaxed. Local dependencies: Python 3.13, NumPy 2.3.5, SciPy 1.17.0, Torch 2.10.0+cpu. Full branch CI and independent CLI regression are separate from the local module tests.

## Remaining stages

Add angular passage/reversal/hold windows to the solver, including torque-rate and speed continuity gates; the present timing planner does not change the path to fix a peak that is pinned by a contact/impact event. Then integrate bounded phase timing with actual coupled forward dynamics, calibrated mass/COM/inertia, declared loads and support, and actuator torque limits. Validate momentum transfer and braking against analytic models. The existing small-rig horizon limits remain unchanged.
