# Continuous waypoint trajectory — experimental stage 1

Opt in to the existing `solve` and `analyze` commands using the optional clip-level contract:

```json
{
  "solverHints": {
    "waypointOptions": {
      "passThrough": [{"frame": 30, "bone": "hand", "minSpeedMps": 0.4}],
      "stops": [{"frame": 60, "bone": "hand", "maxSpeedMps": 0.05}],
      "weight": 1.0
    }
  }
}
```

Frames must be interior author keys and bones must exist in the exact rig. No duplicate or contradictory entries; speeds are finite and nonnegative (positive for pass-through). All fields are optional; an empty object enables the new rotational seed without speed constraints. Missing waypointOptions retains the legacy numerical path. Endpoint handling, timeline, body, original author keys, rigid FK, existing contact, joint and collision checks are unchanged.

## Stage 1 algorithm

1. Fit local rotations at the author keys using the existing pose reconstruction.
2. Build a full-clip SO(3) RotationSpline for each local joint; do not independently ease to zero speed at every key. Root translation retains the existing CubicSpline.
3. The existing optimizer uses the spline seed and optional sampled speed penalties. Author key position fidelity remains a soft objective with the existing max-key-mm gate; endpoints remain fixed.
4. Passage speed is the minimum of the two one-sided and centered model-space joint speeds at the declared frame. Stops use the maximum of the same three speeds. Centered velocity catches abrupt reversal even when both one-sided magnitudes are large. No automatic inference that a turning point is a passage.
5. Reject a speed-bound violation with WAYPOINT_SPEED_LIMIT / REVIEW_REQUIRED. Candidate selection prioritizes existing hard key, contact, joint and collision gates before passage-speed feasibility. Reports include legacy-seed metrics, initial/final waypoint measurements and sampled velocity changes. Analyze independently checks FK consistency and remeasures declared waypoints.

The spline is smooth in rotation space, but optimization can alter it. The speed gates are sampled translational constraints, not proof of continuous angular acceleration or absence of brief stops between samples. A spline can overshoot, especially during repeated equal poses. Explicit stops are sampled speed bounds, not a fully prescribed hold interval. Do not equate this stage to physical dynamics or game acceptance.

## Validation and follow-on work

- Unit tests: constant angular velocity through a key, lower key-adjacent rotation jump, explicit reversal rejection, invalid contract, legacy opt-out.
- Integration tests: pass-through, infeasible speed, explicit stop penalty, legacy path. Run `python -m unittest discover -s tests -v`.
- Private real-rig acceptance must compare identical keys, timeline and rig: local passage speeds, acceleration, jerk, peak speeds, joint limits, foot/support drift, mesh self-intersections and visual review. Record the exact tested commit and input hashes privately. No private assets in the repository.
- Stage 2: classify author waypoints by motion semantics (passage, contact, reversal, genuine rest/hold); add angular passage and velocity-change limits over windows, preserve actual holds, and optimize phase durations only under explicit timing bounds.
- Stage 3: use calibrated segment mass/COM/inertia and the existing coupled dynamics backend; investigate scalable whole-horizon control with torque bounds, support and contact forces. Distinguish sampled inverse-dynamics load estimates from forward simulation. Validate impulse transfer, braking and energy balance on synthetic analytic cases before private real-rig acceptance.

This is an isolated development branch; no automatic main merge or production acceptance.


## Stage 2a — inertia-aware timing

Implemented in [INERTIAL_RETIMING.md](INERTIAL_RETIMING.md): opt-in bounded phase retiming plan, fixed event/hold samples, stationary-anchor checks and gravity-free inverse-dynamics screening. Angular waypoint windows and forward dynamic trajectory control are separate remaining stages.
