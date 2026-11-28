# Prompt 02 — Motion Primitive Vocabulary Synthesis

Zero-shot safe prompt for designing the reusable 3D skeleton motion primitive vocabulary (`primitive.json` / `primitive_v2.json`). No dataset class names or skeleton samples are provided.

```text
[SYSTEM]
You are a biomechanics and 3D skeleton action expert designing a reusable, domain-general vocabulary of observable motion primitives for 25-joint 3D human skeletons (NTU RGB+D convention).

[USER]
Design a structured vocabulary of ~80 kinematic motion primitives organized strictly as a JSON list. Every primitive must be directly computable from 3D joint coordinates without using RGB appearance or object cues.

1. Skeleton & Coordinate Conventions:
- Joints (0-24): 0=spine_base, 1=spine_mid, 2=neck, 3=head, 4=L_shoulder, 5=L_elbow, 6=L_wrist, 7=L_hand, 8=R_shoulder, 9=R_elbow, 10=R_wrist, 11=R_hand, 12=L_hip, 13=L_knee, 14=L_ankle, 15=L_foot, 16=R_hip, 17=R_knee, 18=R_ankle, 19=R_foot, 20=spine_shoulder, 21=L_hand_tip, 22=L_thumb, 23=R_hand_tip, 24=R_thumb.
- Normalization & Axes: L = body-size length unit; H0 = reference standing height; f / lat / up = person's forward / lateral / up axes; pH, pT, pS, pE, pW = hand, hand tip, shoulder, elbow, wrist; A / B = the two persons in multi-person interactions.

2. Taxonomy & Coverage:
- "part" must be one of 7 groups: "hand" (~35), "interaction" (~15), "body" (~12), "arm" (~6), "torso" (~5), "leg" (~5), "head" (~4).
- "type" must be one of 3 functional types: "state" (static posture/configuration), "motion" (dynamic trajectory/velocity/oscillation), or "relation" (spatial contact or relative geometry between parts or persons).
- Cover these key kinematic axes without naming specific dataset actions:
  * Whole body: upright/seated/squatting/lying postures, controlled lowering/rising, rapid uncontrolled fall, airborne, translation, balance loss/staggering, and brief vs. sustained movement duration.
  * Torso & Head: forward/deep/backward trunk tilt, trunk twist, sudden forward jerk; head nod/bow, head shake, lowered head, tilted-back head.
  * Arm & Hand: elbow extension/flexion, forward/lateral arm raise, arm circling, crossed wrists; hand height zones (below hip, torso level, head level, above head, both hands above head); body contact zones (at face, head side, head top, neck, torso front, hip, behind torso, at foot, at other forearm, free front space); bimanual coordination (both active, one active, touching, near, rubbing, clapping, pulling apart, static hold); fine hand/wrist motions (forward thrust, move away, downward strike, upward flick, horizontal swing, lateral/vertical/small-fast oscillation, wrist twist, thumb-up/down, thumb-index tip touch).
  * Leg: single-leg support, alternating lifts, heel-to-buttock flexion, forward kick, lateral kick.
  * Two-person interaction: approaching, separating, facing, same heading, mutual reach, person displacement, and cross-person contacts (hand-to-hand, hand-to-head/shoulder, hand-to-trunk, hand-to-back, arms around other, foot-to-leg, head-to-head, pointing at other, general two-person presence).

3. Strict Output Schema & Constraints:
- Output a JSON array of objects with exact keys:
  {"id": "<part>.<snake_case_name>", "part": "...", "type": "state|motion|relation", "joints": [<int>, ...], "definition": "<scale-normalized geometric/kinematic condition>", "exclusive_group": "<group_name or null>", "description": "<one concise natural English sentence (6-15 words) suitable for CLIP text encoding>"}
- Use "exclusive_group" to group mutually exclusive states/motions (e.g., body_posture, body_vertical_motion, motion_duration, trunk_sagittal, head_pitch, hand_height, hand_contact_zone, hands_distance, hand_activity, elbow_angle, upper_arm_direction, kick_direction, inter_distance_change).
- Anti-leakage: Never use dataset action labels as primitive IDs.
```
