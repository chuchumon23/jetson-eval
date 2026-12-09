# Aeva 160125 Parts 2–5 CenterPoint 60/20/20 experiment

- Part 1 is excluded.
- Nominal Train: 001000–003148 (2,149 frames).
- Nominal Validation: 003149–003864 (716 frames).
- Nominal Test: 003865–004581 (717 frames); used only after checkpoint selection.
- Frames 002061–002063 are incomplete Sign-occlusion frames and excluded from
  every loader. Actual split counts are therefore 2,146 / 716 / 717.
- Input: `x, y, z, intensity, velocity`.
- Labels: `Car`, `Pedestrian`, `Sign` yaw-oriented 3D boxes.
- Metric: custom KITTI-style yaw-oriented 3D AP_R40.

The partitions are chronological 60/20/20 segments from one recording and
contain the same physical objects.
The test therefore measures later-time within-sequence generalization rather
than independent-scene or independent-object generalization.
