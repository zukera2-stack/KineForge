# Angular motion windows — experimental stage 2b

Opt-in in existing solve/analyze:
```json
{"solverHints":{"angularWindows":{"weight":1.0,"windows":[
 {"bone":"hand","start":20,"end":40,"space":"local","minSpeedDegS":20,"maxAccelerationDegS2":800,"maxJerkDegS3":5000},
 {"bone":"hand","start":80,"end":100,"space":"world","maxSpeedDegS":3,"maxDriftDeg":1}
]}}}
```
Bounds are illustrative numerical inputs, not biological limits. Inclusive frame windows, named bones, local (parent-reference coordinates) or world (fixed world axes), one or more bounds per window. Minimum passage speed is positive; other bounds may be zero. A speed limit requires at least two samples, acceleration three and jerk four. Hold drift is the maximum geodesic distance from the window's initial orientation; a hold should specify both drift and speed. Windows may overlap; incompatible constraints are not silently relaxed. A reversal can be declared by omitting the minimum speed and bounding acceleration and jerk. No semantic classification is inferred.

Use sampled SO(3) logarithms of consecutive relative rotations and vector finite differences in the chosen coordinate space. Minimum speed includes centered vectors so abrupt opposite rotations do not appear to be a passage. Speed, acceleration, jerk and drift are measured in deg/s, deg/s², deg/s³ and degrees. Near-pi sample increments (>=170 degrees) are flagged as undersampled. Angular rate/acceleration/jerk samples are evaluated only within each declared window: pad windows to cover boundaries where needed.

The opt-in mode uses the continuous rotation spline seed and adds differentiable limit-violation penalties to the existing optimizer. Normalize the penalty to radians using a fixed characteristic time of 0.1 seconds to the derivative order, not the sample interval; weight is heuristic. The explicit measured gates remain in physical time units. Original author keys, rig, timeline, existing contact, collision, joint and boundary gates are retained. The candidate ranking prioritizes existing hard gates, then angular/waypoint violations. A violation produces REVIEW_REQUIRED. Analyze independently checks FK consistency and remeasures the angular windows. Retime pins declared angular windows plus adjacent samples; no hidden shift of protected phases. Legacy behavior is unchanged if hints are absent.

This is sampled kinematic angular control, not a physical torque constraint or a guarantee of intersample continuity. Global angular motion includes parent rotations, but measuring it is not dynamic momentum transfer. No inference of external forces, calibrated actuator limits, or continuous physical feasibility.

## Evidence
Local RED: missing angular_windows module. Local GREEN: eight unit tests including constant rotation, reversal, sudden braking (500 deg/s² analytic fixture), drift, local/world distinction, finite gradients, undersampling and invalid windows. Initial SciPy Euler-array fixture incompatibility corrected using an explicit rotation-vector array; rerun PASS. Code and unit-test Git blob hashes checked against the locally executed versions. Integration tests and full branch CI are separate. No real character assets or private results committed.

Previous stage 2a CI: 188 tests, one error in CLI fixture serialization (NumPy int64 frame index); eight retiming tests passed. Fixture now emits Python int. No tolerances changed. Full CI rerun required.

## Next
Validate a physically calibrated two-link braking and momentum-transfer experiment using the existing coupled backend; then extend scalable coupled control beyond the small-horizon limits. Preserve declared contacts and compare numerical conservation, torque limits, angular windows and visual results. Do not label the current kinematic solver as a forward-dynamics solution.
