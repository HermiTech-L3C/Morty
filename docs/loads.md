# What the walk does to the parts

Measured in Tulpa-vane on `models/kestrel.xml` on 25 December 2026, against the two stress tests in
the 3D Builds CAD. All of it is simulation: nothing has been built yet.

## Two bodies

![Rendered body, and the physics shapes over it](images/kestrel/two-bodies.png)

The printed-part meshes are only drawn. The physics touches the world through the blue shapes, and
each link's mass comes from the CAD. Where there is no blue (fingers, neck, waist, hip motors,
lidar) the simulator feels nothing. Stress tests use neither: they use the exact CAD solid of one
part at a time.

## Loads

| Load | Stress test | Normal walk, 0.3 m/s | Hardest recovered shove (100 or 150 N) |
|---|---|---|---|
| Swinging leg on the pelvis | 520 N (safety factor 2.5) | 308 N | 896 N |
| Knee pin, push rod included | 5,391 N (safety factor 2.7) | 3,808 N | 7,295 N |

## Motor heat

RMS torque while walking at 0.3 m/s, against the continuous rating: knee 55 of 40 N·m, hip roll 47
of 40, hip pitch 41 of 40, hip yaw 8 of 20.

## Body changes

- **Pelvis:** screw holes for the hip yaw motors (there are none yet), a 6 mm fillet where each hip
  cup meets the floor, a thicker floor around the bores, and a metal plate closing the open back.
- **Thigh:** run the outer rails down to overlap the spine. A 4 mm gap between them leaves the
  outside of the wall unstiffened just above the lower box, which is where the test shows it bending.
- **Knee push rod:** 230 mm between ball centres, as in the CAD. The build guide's 265 mm is out of date.
- Then repeat the stress tests at 900 N on the swinging leg and 7,300 N on the knee pin.
