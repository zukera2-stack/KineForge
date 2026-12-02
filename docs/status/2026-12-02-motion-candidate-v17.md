# Motion candidate checkpoint — 2026-12-02

Status record only; private motion assets and detailed evidence are deliberately excluded.

- V16: isolated native-engine preview reached its intended animation state. Owner review requested minor corrections; not final acceptance.
- V17: local kinematic reconstruction incorporates the revised author keys. Wrist rotation and finger articulation are separated using a minimum-swing convention relative to the reference pose. Unaffected motion is retained.
- Offline candidate diagnostics report preserved authored key positions, rigid bone lengths, planted joints and loop closure. The selected convention removes measured axial twist of finger joints; it is not an anatomical certification. Maximum wrist rotation step and angular jerk increased. The angular acceleration target is still exceeded in one window.
- Status: **REVIEW_REQUIRED**. V17 native export, native playback, full-mesh collision assessment and physical validation remain NOT_RUN.
- Next: export the exact candidate using the original neutral rig; verify readback; use an isolated QA package; obtain owner visual acceptance and evaluate mesh intersections and wrist smoothness before integration.
- Keep the existing kernel and production assets unchanged. Perform available numerical work in the assistant environment and native checks on the designated executor.
- Private checkpoint archive and detailed manifest prepared separately. No private data is included in this repository.

Documentation-only change; no kernel or runtime tests rerun. See [engineering workflow](../SUPERPOWERS_WORKFLOW.md).
