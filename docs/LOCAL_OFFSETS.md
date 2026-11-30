# 0.9 — prescribed sampled parent-local translations

KineForge's existing kinematic `solve` and `analyze` now accept immutable sampled joint offsets as an opt-in alternative to a constant body profile. Imported motion can contain animated translations as well as rotations; forcing those translations into a constant-offset tree may distort poses even if segment lengths are nearly constant. This extension adds no translation decision variables and no second solver.

## Contract

In a `sam.keyposes.v1` clip, or the corresponding `sam.skeletal.solved.v1` output, optionally provide the top-level field:

```json
"localOffsetsM": [
  [[0,0,0],[0.2,0,-0.1]],
  [[0,0,0],[0.21,0,-0.1]]
]
```

This illustrative fragment has two frames and two bones. Supply exactly F × N × 3 finite numbers, one vector per consecutive timeline frame in rig bone order, including both endpoints. All child vectors must have length greater than 1e-9 m. Root offset must be exactly zero: root translation is still determined by the authored key positions and existing root optimizer. Child offset is expressed in the parent's bone-local axes (not world axes or child axes). Both sampled numpy FK and differentiable FK use:

`G[f,j] = G[f,parent] @ L[f,j]`

`P[f,j] = P[f,parent] + G[f,parent] @ localOffsetsM[f,j]`

Body `offsets_m` remains the required static reference geometry for the profile. The sampled track is stored in the clip, never inferred from body or silently resampled. It is not a request to stretch or optimize bone lengths. Known source translations, including directional changes, are preserved verbatim in output and not optimized. With no field, the legacy constant-offset path is unchanged.

Optional `solverHints.localOffsetOptions.maxReferenceRotationDeg` is a positive finite number ≤180. It imposes a gate on the largest sampled **global** bone-rotation geodesic difference from the supplied reference rotations, including leaves whose rotations cannot be inferred from pivot positions. Use a strict value for source-preservation audits and a consciously chosen value for artistic correction. Omit for no additional rotation gate. The original source reference must be provided separately; a neutral-only reference is not a complete source-motion reference. This option requires `localOffsetsM`.

## Solver and validation

The existing key pose fit uses that frame's prescribed offsets. Full-clip FK, optimization, candidate selection, contact checks and length residuals use the corresponding sample, not the first frame. Length residual is relative to the **prescribed length at that sample**, not a claim that the source is rigid. Existing positional contact and world contact trajectory constraints work with these transforms. The solver retains original author keys, timing, rig and all offset samples. The optimizer may adjust root translation and rotations within the existing gates; no new translation DOFs. `REFERENCE_ROTATION_LIMIT` is a hard candidate gate. In the new mode, a valid unchanged baseline can be retained when an attempted correction fails; `optimization_rejected`, `attempt_flags` and `selected_baseline_unchanged` distinguish retention from a successful optimization. A rejected or incompatible baseline remains REVIEW_REQUIRED. Legacy selection behavior is unchanged.

`report.local_offsets` records sample/bone count, maximum prescribed local displacement and edge-length span, reference rotation cap and measured maximum, plus baseline-retention status in solve. `analyze` recomputes sampled FK and rejects inconsistent positions/rotations/translations even without contacts. Analyze has no original rotation reference input, so it does not certify the source rotation cap; its reference difference is null. Keep the exact original reference and hashes for that audit. Legacy `sourceKeys` and `lockedFrames` semantics are unchanged.

## Explicit unsupported combinations

Variable sampled offsets are a kinematic representation, not a physical articulated tree with known masses, reaction forces or joint translation constraints. `physical` body, `physicalContacts`, and continuous-bound `collisionModel` are rejected in this mode. The continuous collision algorithm assumes constant geometry and has not been generalized; sampled joint-center proxy and applicable rotational limits remain available, actuator load validity is not claimed. Physical `track`, `optimize` and simulation entrypoints reject the metadata rather than discarding it. Physical conversion requires a separate explicit model and validation; do not strip the field to get a false pass. Existing Zeta limits remain unchanged. No interpolation/collision certificate between samples, contact intent inference, mesh deformation or game acceptance.

## Verification

`python -m unittest discover -s tests -p test_local_offsets.py -v`

The independent synthetic fixture has 35 joints, four branched chains, 20 samples, rotations, direction-changing parent-local offsets, small length changes and a moving point target. It builds ground-truth positions using explicit homogeneous-transform composition, not the tested FK. Tests cover NumPy/Torch FK and gradient, source and sibling geometry preservation, sparse keys, contradictory keys, invalid input, legacy static equivalence, leaf rotation gate, physical rejection and CLI analyze consistency. Run the existing full regression suite and numerical benchmarks. No game-specific inputs are published or bundled. Real character conversion requires separately authorized private source checks.
