# 0.8 — prescribed world-space kinematic support

The existing `solve` command now accepts explicit bone-local support points in a fixed world frame. This extension is independent of limb count, anatomy and game engine. It does not replace the force model in [CONTACTS](CONTACTS.md) or raise the experimental limits of [HORIZON](HORIZON.md).

## Contract

Add to a `sam.keyposes.v1` input's `solverHints` (illustrative two-frame input):

```json
{
  "kinematicContacts": [
    {"id":"support-1","bone":"tip","start":5,"end":6,
     "localPointM":[0,0,-0.05],"anchorM":[0,0,0]}
  ],
  "kinematicContactOptions":{
    "worldTranslationM":[[0,0,0],[0,0.1666666667,0]],
    "anchorToleranceM":0.005,"slipToleranceMps":0.1,
    "anchorWeight":10.0,"slipWeightS2":0.01
  }
}
```

A contact can instead declare `targetPathM` with one finite world XYZ point per active frame, in place of `anchorM`. The two fields are mutually exclusive. `anchorM` means STICK (constant target); `targetPathM` means PRESCRIBED_PATH (intentional sliding or other authored contact motion). No constraint is imposed outside declared ranges; unknown phases are not assumed stationary or classified as defective. Intentional sliding is valid when the measured point follows its declared moving target. This is not a frictional simulation.

All ranges are inclusive, use authored frame numbers and must lie in the timeline. IDs are unique. There is no assumption about names, which limb is a foot, contact count, duty factor or contact order. One sample can constrain an anchor but cannot measure velocity. Omit the new fields for unchanged legacy behavior. A present contact list must be nonempty.

The optional external translation has exactly one finite XYZ vector in meters per sample (including both endpoints); default zero. It is expressed in the rig's declared axes and does not rotate the model. For model-space joint position p and global bone rotation R, the transformed point is p + R localPointM + worldTranslationM. For already world-space author keys, omit the translation. A nonzero external translation is kinematic-only: using it with a physical body or physical contact schedule is rejected, not silently treated as a world-space physical solve. No automatic cycle phase or displacement is invented. The input path, original author keys, timeline and rig remain in the output; the solver may adjust model root and rotations within its existing key/boundary gates. Author keys and a support anchor may conflict; rejection is legitimate.

The existing unified differentiable objective adds mean squared anchor displacement and mean squared within-stance velocity error relative to the intended target (with weights as above). The path is not a decision variable. It uses full rotations and fixed offsets through existing FK. Weight values are numerical settings, not physical coefficients; specify all thresholds appropriate for the fixture. The slip metric is the full 3D norm of finite difference velocity error relative to the target path between consecutive samples of the *same* declared stance; it is not force, friction, tangential-only slip or a continuous-contact guarantee. No velocity is inferred across contact boundaries.

## Quality gates and compatibility

`solve` reports `kinematic_contact_initial` and `kinematic_contact_final`, and `analyze` reports `kinematic_contact`. Each includes per-contact anchor peak, sampled speed-error peak and count, intended and actual speed peaks; global peak anchor gap, peak/RMS speed and tolerances. Absent intervals produce null velocity metrics, not invented zero. `KINEMATIC_CONTACT_ANCHOR_DRIFT` and `KINEMATIC_CONTACT_SLIP` are hard quality flags for candidate selection; overall `REVIEW_REQUIRED` is not accepted. `SAMPLED_KINEMATIC_SUPPORT` only certifies the declared sampled geometric constraints, not physical feasibility. Existing key, boundary, rotation, jerk, collision and physical gates remain.

`track` and `optimize` reject targets containing these new hints until an adapter explicitly converts the model-space motion to world-space poses and supplies a physical support schedule. Their prior limits, including Zeta 16 bones / 25 frames / 8 actuated DOFs, remain unchanged. The general `solve` rig limit is still 256 bones and 10000 samples, not a performance guarantee. Do not equate 35-bone kinematic compatibility with a 35-bone coupled dynamics certificate.

## Verification

Run `python -m unittest discover -s tests -p test_kinematic_support.py -v` and the full synthetic suite. The fixture uses a synthetic 35-joint tree, four branched chains, 31 frames and a known external translation (5 m/s). Its exactly stationary world points are an algebraic fixture, not a realistic quadruped gait. Tests cover known slip, intentional sliding, unconstrained phases, bone-local offsets under rotation, gradient consistency, invalid input, one-frame anchor semantics, full-rig solve, correctable anchor error, impossible authored endpoints and rejection by physical replay. No proprietary model, motion, animal parameters or source data are included.

For real assets an adapter must verify coordinate basis, full rotations, true timing, bind-local point offset, source hashes and contact intervals, then compare the candidate against the original and the engine. A numeric candidate is not a game acceptance decision.


From 0.9, the same sampled point targets can be combined with [prescribed local offsets](LOCAL_OFFSETS.md). All geometry uses the corresponding authored sample; physical and continuous collision limits remain explicit.
