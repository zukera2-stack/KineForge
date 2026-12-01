# Coupled braking — experimental stage 3a

Run:
```sh
python solver.py brake body.json options.json braking_result.json
```
This is an isolated physical experiment using the existing coupled.Tree backend, not a keyframe animation solver or a replacement for `solve`, `track`, or `optimize`. The output is a diagnostic simulation, not an editor-compatible animation.

## Contract

Body: exact ordered rigid rig, explicit mass/COM/inertia, neutral local rotations and optional joint models. Requires explicit zero gravity, zero passive spring/damping, no collision model/proxies or unsupported body hints, 2–16 bones and 1–12 actuated joint DOFs. A fixed base is an external fixture. A floating base has no root actuator. No contacts or external loads in this experiment.

Example options (synthetic units, not anatomical values):
```json
{
 "schema":"kineforge.brake.v1","fixedBase":true,"initial":{"velocity":[1,-0.5]},
 "dtSeconds":0.02,"steps":50,"timeConstantSeconds":0.35,"rampSeconds":0.2,
 "maxTorqueNm":30,"maxFinalJointSpeedRadS":0.15,
 "maxReplayAngleDeg":0.1,"maxReplayPositionM":0.001,"maxReplayVelocityRadS":0.01,
 "maxEnergyResidualJ":0.002,"maxLinearMomentumResidualKgMps":0.001,
 "maxAngularMomentumResidualKgM2ps":0.001
}
```
The initial velocity is mandatory in Tree DOF order. Optional initial rootM and localQuaternionXYZW are permitted. All options are explicit. Steps 2–500, dt <= 0.05 s and <= one fifth of both ramp and time constant; the ramp must fit inside the experiment. Torque cap is positive and additionally bounded by each joint's body cap. Unsupported zero joint caps are rejected. No mutation of inputs or output overwrite.

## Controller and integration

For fixed base, use the complete joint mass matrix M. For free base, use its Schur complement after eliminating the six unactuated root coordinates:
`S = Mjj - Mjr Mrr^-1 Mrj`.
The braking law is `tau = -gain(t) S vj`, where gain ramps from zero to 1/timeConstant with a quintic smoothstep. A single global nonnegative scale enforces all joint norm caps without destroying total dissipativity. For positive definite S, total actuator power is nonpositive; individual joints can exchange energy. The law does not cancel gravity or Coriolis/centrifugal forces; the latter are handled by the existing dynamics backend. This is not a universal exponential decay for nonlinear configurations. No arbitrary position snapping or velocity reset.

Integrate actual generalized acceleration with explicit midpoint, reevaluating control at the midpoint and checking the backend at all samples. Repeat at half step and compare poses and joint velocities at the common output samples. Report maximum equation residual, actuator power and torque, mechanical energy/work residual, and (free base only) linear and angular momentum residuals over the refined replay. A bounded experiment that fails a measured tolerance is REVIEW_REQUIRED; invalid inputs or integration failures raise an error. BRAKING_CANDIDATE means sampled checks passed for the declared model, not biological, contact, continuous or game certification.

## Local verification

RED: new test module failed because braking.py did not exist. GREEN: 8/8 tests passed after implementation, including independent constant-inertia analytic solution, full off-diagonal inertia check, free-base recoil, noncoaxial articulated free chain, cap-limited failure, zero cap rejection, unsupported contacts/gravity and step-refinement gate. Reproduce `python -m unittest discover -s tests -p test_braking.py -v`.

Fixed-base coaxial fixture: first joint 1 rad/s -> 0.076444 rad/s after 1 s; kinetic energy 1.125 -> 0.006574 J; actuator work -1.118434 J; peak energy-balance residual 0.00015246 J; step-refinement angular discrepancy 0.0077384 deg. For the freely floating noncoaxial fixture the first joint ends at 0.0638002 rad/s, base angular rate changes from 0.25 to 0.664341 rad/s, maximum angular momentum residual 1.17632e-6 kg m²/s and linear residual 9.34263e-6 kg m/s. A 0.05 N m torque cap leaves 0.980288 rad/s and correctly flags FINAL_SPEED_LIMIT.

Exact tested source blob IDs: coupled.py ce824f4a57e2fbcbb71bd85e63d34a5f92b6fe64; dynamics.py e6a66b2edc7eb47f7cbce080a37e591557f4356f; physical_body.py 9b199fceaddf62d1568c612b21bf87d3c249c490; joints.py 07c48421f428bf7a07105396919edbcf046425c0; local_offsets.py 2978893617dcfd89796045e12a78417e50ad269d; braking.py e4781364f6428c74836b23f00d45ec193b0f4146; tests/test_braking.py d4d8923f15656e076173b2ddbeef40dc1d276705. Python 3.13, NumPy 2.3.5, SciPy 1.17.0, Torch 2.10.0+cpu. Full CI is separate.

## Remaining stages

Integrate bounded coupled feedback into motion tracking with nonzero gravity, explicit support and passive forces. Add actuator slew and braking distance/target-position constraints; check angular windows and event timing on physically replayed motion. Scale beyond small reference systems, calibrate actual mass properties and validate private large rigs, mesh and engine separately. No private assets or parameters in this repository.
