# Coupled tracking with torque slew limits — experimental stage 3b

This extends the existing `track` command, not the isolated `brake` experiment or the kinematic `solve` path. It uses the current coupled inverse-dynamics feedback and scheduled contact allocator, including gravity, passive spring/damping and explicit external loads.

Opt in by adding a positive finite `maxTorqueRateNmPerS` to `kineforge.tracking.v1` options. For example, with the existing body/target/support contracts:
```json
{"schema":"kineforge.tracking.v1","fixedBase":false,"substeps":4,
 "kp":60,"kd":12,"maxKeyErrorMm":1,"maxTargetAngleDeg":10,
 "maxTorqueRateNmPerS":3,"supportSchedule":[...]}
```
The ellipsis denotes the caller's explicit support schedule; the example is not a complete JSON input. No rate limit is assumed when the option is absent. The limit is a single caller-supplied bound on the norm of the change in each joint's generalized torque vector per second, in the existing neutral-parent basis. It is not a measured biological parameter. Legacy positional contact hints must be explicitly converted before slew-limited physical replay.

## Controller

At consecutive endpoint and midpoint evaluations with elapsed time dt, each actuated joint obeys
`||tau_new - tau_previous|| <= maxTorqueRateNmPerS * dt`.
The first command comes from the existing tracking/contact allocation; no pre-roll torque trajectory or initial zero-torque constraint is invented.

- Without support, interpolate within the convex intersection of the previous-command ball and the desired capped command. Recompute the physical acceleration using the limited torque.
- With support, put the slew limits directly into the same constrained allocation as the coupled equations, nonnegative friction rays and actuator limits. Scalar joints use interval intersection; multi-axis joints use a norm-ball inequality. Independently check the resulting torque difference. Do not clip torques after allocating contact forces.
- The floating root remains unactuated. The previous torque command is carried across support transitions. Numerical or constraint failure stops integration; it is not proof of global physical infeasibility.
- If the completed replay violates declared angularWindows, evaluate the actual local/world rotations at output frames and report REVIEW_REQUIRED. The existing positional key, target orientation, actuator saturation, support and export collision gates remain. Original author keys and timeline are preserved.

The report's `torqueSlew` section contains the requested limit, measured peak across successful control evaluations, their count, free-control clipping count, initial command semantics and sampled scope. No automatic time retiming or torque-limit tuning is done here. Waypoint linear speed windows still require separate replay validation. Rate bounds are sampled controller-command constraints, not proof of continuous actuator dynamics between samples or at impacts. The isolated stage 3a dissipative controller is not substituted for the tracking controller; tracking may perform positive work to follow the target against gravity. This stage does not solve whole-horizon optimal control.

## Verification

Local RED: missing torque_slew module. GREEN: 10/10 tests passed with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -s tests -v` in an isolated checkout of the relevant sources (Python 3.13, NumPy 2.3.5, SciPy 1.17.0, Torch 2.10.0+cpu). Source/test Git blobs verified after upload:
- torque_slew.py f2857ec22a2c863cd3179ff48bdc760bd293f210
- support.py 71932d3982ed7ef7601968e053a343aaf17caabc
- tracking.py ac3a89735c7807f95d239ddf10ad006ef8c5da74
- tests/test_torque_slew.py c7a902ec99dabd07ebc62f6e5d5dea243499724e
- tests/test_tracking_slew.py 8d6f1fe4467f92cca893ffebc43159b0d9c2ee52

The synthetic floating two-bone, 6 kg fixture uses three prescribed root contact points, gravity 9.81 m/s², an axial hinge, spring/damping and 21 samples at 40 FPS. A 3 Nm/s active limit yields TRACKING_CANDIDATE under the fixture's explicit 10 degree target tolerance. Measured peak 3 Nm/s, max target angle deviation 3.705966 deg, max support gap 9.04e-15 m, equation residual 1.67e-14 (mixed units), final total normal reaction 58.86 N, root torque exactly zero. Halving the integration step changes orientations by at most 0.011855 deg. A 2 Nm/s bound is respected but target deviation is 11.635828 deg, so REVIEW_REQUIRED. A separate nonaxial fixed-base test verifies nonzero gravity torque; a multi-axis allocation test verifies the vector norm bound. The axial fixture's ideal contact geometry is synthetic, not a standing-character demonstration.

Full CI is separate from local tests. No private assets or parameters committed. No real-rig, full-mesh, large-rig performance or game certification. Next: replay waypoint and stop constraints, add bounded phase/effort optimization and calibrated large-rig support, then run the private reference clip with explicit contact/actuator data and visual acceptance.
