# Unified physical animation pipeline — experimental stage 4a

Run:
```sh
python solver.py pipeline keys.json body.json reference.json options.json result.json
```

This bounded orchestrator calls the existing KineForge solve, retime and track modules. No alternative numerical solver, no global optimal control and no automatic RTM/engine export.

## Input
- Original `sam.keyposes.v1`, matching rigid body with explicit physical mass/COM/inertia and a positive torque cap for every actuated joint, and matching reference.
- 4–1000 frames, 2–64 bones (input bounds, not a large-rig performance guarantee).
- Explicit tracking options, torque-rate limit, and numerical acceptance tolerances. The kinematic key error budget must not exceed the tracking budget. 1–16 coarse tracking substeps, doubled for verification; 1–300 solve iterations.
- Contacts must be explicitly converted to physical tracking support schedules. Legacy position/contact hints, sampled local offsets, unconverted kinematic support and legacy sticking contact inputs are rejected rather than ignored. Static fixture and floating-base semantics follow TRACKING and SUPPORT.
- Optional bounded retime options authorize only specified key frame changes; original poses are retained. The plan protects physical support activation/release samples (and adjacent samples), declared stops, angular windows and explicit protected ranges. The same schedule is checked on replay; no contact discovery.

Example for an explicitly fixed-base fixture (illustrative tolerances, not anatomy):
```json
{
 "schema":"kineforge.pipeline.v1",
 "solveOptions":{"iterations":120,"strength":0.6,"maxKeyErrorMm":5},
 "trackingOptions":{"schema":"kineforge.tracking.v1","fixedBase":true,"substeps":4,
 "kp":60,"kd":12,"maxKeyErrorMm":5,"maxTargetAngleDeg":3,"maxTorqueRateNmPerS":15},
 "refinementLimits":{"positionM":0.001,"angleDeg":0.1,"jointVelocityRadS":0.1,"rootVelocityMps":0.01}
}
```
For a freely standing body, supply fixedBase:false and explicit physically meaningful supports. Optional retimeOptions follows INERTIAL_RETIMING.md. Author waypointOptions and angularWindows remain explicit semantic constraints; the pipeline opts into the continuous rotation seed even when waypointOptions is absent.

## Stages and acceptance
1. Solve the original sparse keys using the continuous rotation seed and existing gates. A rejected kinematic solve cannot enter physical acceptance.
2. If requested, propose at most one alternate timing using retime; preserve the original schedule/author keys in provenance, validate authorized frame changes, remap pass-through declarations to the new key times and re-solve with the time-warped reference and initial rotations. Failed retiming is diagnostic, not permission to move unlisted events. Original timing is always considered.
3. For each kinematically acceptable target, run actual coupled tracking at the coarse step. Repeat a passing replay with twice the substeps and identical limits. The tracker rechecks both angular windows and linear passage/stop speed on the actual replay.
4. Require both tracking reports to pass, original candidate keys and timeline to survive, zero floating-root actuation, and agreement under explicit refinement limits. Compare maximum position norm, local rotation geodesic distance, joint generalized angular-rate component difference, floating-root linear velocity norm and root angular velocity norm (the latter uses the jointVelocityRadS tolerance). Do not relax any tolerance when a candidate fails.
5. Among passing candidates choose the lowest actual world angular jerk RMS, then local angular jerk RMS, then target RMS position error. This ranking is heuristic, sampled and not an energy optimum. No optimization of controller gains or contact schedule. Rejecting a numerical candidate is not proof of global infeasibility.

The output schema `kineforge.pipeline.result.v1` contains original author keys, timeline, attempted stage reports, optional timing plan, chosen candidate and input SHA-256 hashes. Only a passing PIPELINE_CANDIDATE contains a solved object. If no candidate passes, REVIEW_REQUIRED has solved:null; no rejected animation is exposed as the selected output. For a retimed candidate, solved.originalAuthorKeys uses the explicitly authorized new frame numbers; solved.pipelineOriginalAuthorKeys and the outer originalAuthorKeys retain the immutable pre-retiming keys. The editor-compatible solved object is still a numerical candidate, not an accepted game asset. Invalid input or a base solve exception may raise an error instead of a result. Output file creation is exclusive.

## Verification
- Previous stage 3b CI at 59923a34c11506a3b8303778f87ec3bca9d16bf8 passed, run 46749440576.
- Local RED: missing pipeline module. GREEN: 8/8 new tests, 23/23 combined pipeline/retiming/tracking-slew tests. Local test scope: actual existing physical replay and retime adapter, not full original-key solve (the exact solver checkout was not available locally). New CLI end-to-end test is for full branch CI.
- Tested Git blobs: pipeline.py f801e15e51c54e11c7cf5c4357357fa8d6663a8e; tracking.py c2d5286db25708462609ba855833835137b184d2; tests/test_pipeline.py edb9ff30123efae1ba6524b572de6b9466e8c93e; retiming.py f36732599b6f361a2f4d5d6bce1973850c821319; waypoints.py 3e2709ef0ababc49184392e62cbce2f50e805a0a.
- Synthetic supported two-bone 6 kg fixture, 21 frames, gravity 9.81, torque slew limit 3 Nm/s: both 2- and 4-substep replays passed; maximum refinement angle 0.0118548 deg, joint rate difference 0.00404687 rad/s. With identical tolerances and a tighter 2 Nm/s limit, coarse target deviation exceeds the allowed 10 degrees (11.6358 deg), so REVIEW_REQUIRED and solved:null. Separate tests check invalid caps, impossible passage, refinement rejection, immutable input, support-event protection and bounded author-time remapping. No private assets or parameters committed.

## Remaining
Independent full CI, nontrivial end-to-end moving-key retime tests, real-body calibration, scaling and physical support conversion for large rigs, full mesh collision and game/editor review. Physical contact-aware trajectory optimization is not equivalent to this orchestration; the existing small-horizon solver limits remain unchanged. No automatic main merge.
