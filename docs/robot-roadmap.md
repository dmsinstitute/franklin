# PhysIDE robot roadmap: drone to humanoid

> Superseded by `robot-spec.md` (v0.1, 2026-12-10). Kept as planning history.

Status: plan, 2026-12-10. All performance numbers below are design targets or rough estimates, not measurements. Every design produced under this plan keeps `physical_validation: false` until a physical test closes it.

## Principles

1. **AI-designed.** Each stage is produced by Franklin as an optimization brief (hard constraints, objectives, allowed methods), returning a trade-off set of verified designs, not a single hand-picked parts list.
2. **Every stage is a useful product on its own**, published as a design package in the PhysIDE Hardware Repository and buildable without the later stages.
3. **At most about $2,000 of new parts per stage.** Each stage reuses everything built before it. Add 30–50% for breakage during testing, plus rented GPU time for training.
4. **Design forward.** Each stage is designed for the stages after it: the arm is the humanoid's arm, the dog is sized to carry it, the centaur's upper body is the humanoid's upper body.
5. **One actuator family.** A few motor-and-gearbox sizes (S, M, L, possibly XL) used everywhere, with shared drivers, firmware and control software.
6. **Honest evidence.** Predicted and measured results are always labelled; evidence attaches to one exact design version.
7. **Compliance.** Parts-origin, NDAA and FCC Covered List checks run on every design. Products are civilian; unarmed versions may be sold to law enforcement. The official repository does not host weapon designs, for legal reasons.

## Reference: HopeJR

HopeJR (Hugging Face with The Robot Studio, announced May 2025) is an open-source, full-size humanoid with up to 66 actuated degrees of freedom at about $3,000 per unit, designed to walk and handle objects. Its payload and actuator details are not in public reports. It shows that an open humanoid at a few thousand dollars is possible.

**Where this plan differs:** strength. HopeJR-class low-cost humanoids are built for light objects. This plan targets **at least 10 kg per arm**, which makes the robot useful for real work (carrying boxes, groceries, tools; assisting people) and drives every actuator choice below. Other differences: staged products instead of one robot, a wheeled-leg base, AI-optimized designs, and compliance checks.

## What 10 kg per arm requires

Static torque to hold 10 kg with the arm horizontal, assuming a 0.6 m reach (shoulder to grip), a ~4 kg arm, and 1.5–2× margin for acceleration and safety:

| Joint | Load arm | Static torque | Peak target | Family size |
|---|---|---|---|---|
| Shoulder (pitch, roll) | payload at 0.6 m + arm mass at ~0.3 m | ~70 N·m | **110–140 N·m** | L |
| Elbow | payload at 0.3 m + forearm | ~32 N·m | **50–65 N·m** | M |
| Wrist | payload at ~0.1 m | ~10 N·m | **15–20 N·m** | S |
| Gripper | friction grip, μ ≈ 0.5 | — | **~100 N grip force** | S + linkage |

Consequences:
- **Holding is thermal, not just torque.** Holding 10 kg means continuous current. Actuators need a continuous rating near the static numbers, not only a peak rating; consider brakes or non-backdrivable wrist joints for long holds.
- **The base must not tip.** 10 kg at 0.6 m forward is a ~60 N·m tipping moment per arm. The dog base must be heavy and wide enough, roughly 20–30 kg, with arms mounted near the front shoulders and the locomotion policy trained with arm loads.
- **Safety.** An arm that lifts 10 kg can injure people. Torque and current limits, collision detection and a hardware e-stop are required before any use around people.

## Actuator family (targets)

| Size | Peak torque | Use | Target cost |
|---|---|---|---|
| **S** | 15–20 N·m | wrist, gripper, neck/head | ~$60–80 |
| **M** | 50–70 N·m | elbow, dog legs, humanoid ankles | ~$80–120 |
| **L** | 120–150 N·m | shoulders, humanoid hips | ~$130–180 |
| **XL** (if needed) | 200+ N·m | humanoid knees | ~$200–250 |

Approach: brushless outrunner motors with quasi-direct-drive gearboxes (planetary or cycloidal, roughly 6–30:1). Printed gearboxes are fine for S and M; L and XL likely need metal ring gears, bearings or cast parts. Berkeley Humanoid Lite's printed cycloidal gearboxes are the closest open precedent. **The whole plan's cost depends on hitting these actuator prices;** if L or XL can't be made cheaply, those stages exceed the $2,000 increment.

## Stages

| # | Stage | New parts | Added cost (est.) | Useful as | Exit criterion (measured) |
|---|---|---|---|---|---|
| 0 | **Drone** (sub-250 g, sub-$100 parts design; Wren-4 build first) | everything | ~$100–170 | open, repairable camera drone; US-compliant variant | flies; measured flight time vs prediction |
| 1 | **Actuator family on a bench** | test rig, S/M/L prototypes | ~$300–600 | sellable actuators for other builders | measured torque, speed, efficiency, thermal limits vs targets |
| 2 | **7-joint arm with gripper** | 7 actuators, drivers, gripper | ~$1,000–1,500 | low-cost strong arm for labs and makers (hobby arms lift well under 1 kg) | lifts 10 kg at 0.6 m repeatedly within thermal limits |
| 3 | **Wheeled-leg dog**, sized for the arm | 16 actuators (12 M legs + 4 wheel), battery, onboard computer, sensors | ~$2,000 ⚠️ | inspection robot (plants, substations, data centres), research platform | walks, rolls, climbs stairs; carries a 10 kg dummy payload |
| 4 | **Dog with arm as neck and head** | mount, bigger battery; reuses stage 2 | ~$300–500 | mobile manipulator: fetch and carry, door opening, assistive help | picks and carries 10 kg; navigates a mapped route |
| 5 | **Centaur**: torso and two arms on the dog | second arm, torso | ~$1,300–1,800 | two-handed mobile manipulator for home and light industry | two-handed tasks; 2 × 10 kg |
| 6 | **Humanoid**: legs added under the centaur's upper body | 12 L/XL leg actuators, pelvis | ~$2,000–3,000 ⚠️ | general humanoid | walks, balances under load |

⚠️ = fits the $2,000 increment only if the actuator family meets its cost targets.

## Sensing for manipulation

The arm doubles as the neck and head, with a camera in the gripper (now standard for manipulation learning). Because the head can't watch the room while the arm works, keep:
- fixed body cameras for navigation and obstacles;
- one third-person view of the arm and object, alongside the wrist camera (the ALOHA pattern).

## Shared stack

- **Electronics:** one motor-driver design per actuator size on a shared CAN-FD bus; an onboard computer (e.g. Jetson Orin class) from stage 3.
- **Software:** ArduPilot for the drone; ROS 2 for the ground robots; locomotion policies trained by reinforcement learning in simulation (Isaac Lab or MuJoCo); manipulation learned from demonstrations, compatible with the open LeRobot ecosystem so others' data and models can be used.
- **Teleoperation first:** early stages use remote control for hard tasks while learned skills are built up.

## Pricing by arm strength (2026-12-10 estimate)

Assumptions: 7-joint arm (3 shoulder, 1 elbow, 3 wrist), 0.6 m reach, 1.75× margin over static torque, cheapest integrated actuators from distributors (prices vary 3–5× between sellers and over time; e.g. RobStride 04 is listed from ~$255 at distributors to ~$1,199 elsewhere). Prices are snapshots from actuatorlist.com, Seeed, Foxtech and Zennixtek; verify before buying.

Peak torque needed (N·m):

| Payload | Arm mass (est.) | Shoulder | Elbow | Wrist |
|---|---|---|---|---|
| 2 kg | ~2 kg | ~31 | ~12 | ~4 |
| 5 kg | ~3 kg | ~67 | ~29 | ~9 |
| 10 kg | ~4.5 kg | ~126 | ~55 | ~17 |
| 15 kg | ~6 kg | ~185 | ~82 | ~26 |

Cheapest actuator choices and cost per arm:

| Payload | Shoulder (pitch, roll, yaw) | Elbow | Wrist (pitch, roll, yaw) | Gripper | Actuators | + extras* | **Per arm** |
|---|---|---|---|---|---|---|---|
| **2 kg** | 2× Damiao DM-J4340 (~$170), RobStride 02 (~$161) | RobStride 02 | 3× high-torque serial-bus servos (~$40) | servo (~$40) | ~$820 | ~$300 | **~$1,100** |
| **5 kg** | 2× RobStride 04 (~$255), RobStride 03 (~$250) | DM-J4340 | 2× RobStride 02, 1 servo | servo + linkage | ~$1,330 | ~$350 | **~$1,700** |
| **10 kg** | DM-J10010 (~$357, 150 peak), RobStride 04, RobStride 03 | RobStride 03 (60 peak) | 2× RobStride 02, DM-J4310-class (~$100) | RobStride 02 (~100 N grip) | ~$1,700 | ~$350 | **~$2,050** |
| **15 kg** | 2× DM-J10010 with 2:1 belt stage (~$390), RobStride 04 | RobStride 04 | 2× RobStride 03, RobStride 02 | RobStride 02 | ~$2,270 | ~$400 | **~$2,700** |

*Extras: CAN adapter, power supply, printed or aluminium structure, wrist camera, cables, fasteners.

**Lifting vs holding.** These actuators' continuous (rated) torque is roughly a third of peak. They can *lift* the tier's payload at full reach, but *holding* it at full extension for long overheats the shoulder above the 2–5 kg tiers. For sustained holds at 10–15 kg: carry loads close to the body (halves shoulder torque), add brakes, or use a higher-ratio shoulder stage.

**DIY actuators** (brushless motor + printed cycloidal or planetary gearbox + low-cost driver + magnetic encoder + bearings) cost about $130–220 each in parts. At current distributor prices that is only modestly cheaper than buying integrated actuators, and adds design and reliability risk; it pays off mainly at volume, or for the US-assembled variant.

**Knock-on effect on the dog.** A dog that carries a 10 kg-class arm (~25–30 kg with arm and payload) needs leg actuators in the RobStride 03/04 class: 12 × ~$250 plus 4 wheel motors, battery, onboard computer and sensors ≈ **$4,000–4,500**. A dog sized for the 2 kg arm (~15 kg) is ≈ **$2,500–3,000** (≈ $2,000–2,500 with DIY actuators). So the $2,000-per-stage target holds for the arm stages, but the dog stage needs either the lighter arm tier or about $4k.

## Chosen spec and cost-minimized plan (decided 2026-12-10)

**Arm spec: the 10 kg tier.** 10 kg at full reach (0.6 m), about 20 kg carried close to the body, about 40 kg with two arms. Chosen for usefulness: it covers grocery bags, laundry, boxes, cases of water and storage totes. It costs only ~$350 more per arm than the 5 kg tier with bought actuators.

**Two-track actuators.**
1. **Track A, now:** the first arm uses bought integrated actuators (RobStride / Damiao class, ~$2,050 per arm) to get a working 10 kg arm quickly and set a performance baseline.
2. **Track B, in parallel:** Franklin designs the DIY actuator family, bench-tested head to head against the bought ones. Once a DIY size matches on torque, heat and durability, it replaces the bought one in every later stage.

**Cost levers (all to be applied by Franklin's optimization, each checked, not assumed):**
- **DIY actuators** from low-cost outrunner motors (~$25–60), printed cycloidal or planetary gearboxes, open-source driver clones (~$35) and magnetic encoders (~$5). Targets: **S ~$60, M ~$95, L ~$130, XL ~$200.** Franklin chooses the gear ratio per joint (higher ratios let smaller, cheaper motors meet torque, at some cost in backdrivability).
- **Gravity compensation** on the shoulder (gas or constant-force spring carrying the arm's own weight and part of the payload): lowers shoulder torque and fixes the continuous-holding heat problem. Possibly the single biggest saving.
- **Light distal links:** put motors near the shoulder and drive the elbow/wrist through belts or cables, so the arm's own mass (and so shoulder torque) drops.
- **Optional 6-joint arm** (drop wrist yaw) where tasks allow: one actuator less.
- **Shared multi-axis driver boards** instead of one driver per joint.
- **Bulk buying direct** from manufacturers once designs are frozen.
- **Cheap structure and power:** printed PETG/CF-nylon and aluminium extrusion; battery packs built from 21700 cells; cheap hub motors (~$40) for the dog's wheels.
- **Sensors sized to the job:** low-cost depth camera (~$150) + 2D lidar (~$90) before any 3D lidar.
- **Optional 2-joint legs** for the wheeled dog (hip pitch + knee, no hip abduction): 4 actuators fewer, but less stable turning on rough ground and stairs; test in simulation before choosing.

**Cost per stage with DIY actuators (targets, before 30–50% breakage margin):**

| Stage | Main items | Added cost |
|---|---|---|
| 0. Drone | sub-$100 design; Wren-4 first build ~$170 | ~$100–170 |
| 1. Bench actuators | test rig, S/M/L prototypes | ~$400 |
| 2. 10 kg arm (DIY) | 2 L + 2 M + 3 S + gripper S, springs, wrist camera, structure | **~$940** (6-joint: ~$880); bought-actuator version ~$2,050 |
| 3. Wheeled-leg dog for the 10 kg arm (~25–30 kg) | 8 L + 4 M legs, 4 hub wheels, 48 V pack, Jetson Orin Nano (~$249), depth camera + 2D lidar, frame | **~$2,600** (2-joint legs: ~$2,200) |
| 4. Dog with arm/head | mount, wiring; reuses stage 2 | ~$300 |
| 5. Centaur | second arm + waist actuator and torso | ~$1,200 |
| 6. Humanoid | 2 legs × (2 L + M hips, XL knee, 2 M ankles), pelvis, bigger battery | ~$1,850 |
| **Total, drone to humanoid** | | **~$7,400** |

The DIY figures are targets: they hold only if Track B's actuators pass the bench tests. With bought actuators throughout, the total is roughly two to three times higher.

## Main risks

1. **Actuator cost and strength,** especially L and XL at the 10 kg-per-arm target.
2. **Time:** months per stage at about 20 hours a week for two people. Each stage must ship as its own product.
3. **Sim-to-real** gaps for the dog's and humanoid's control policies.
4. **Safety and liability** for strong arms around people; insurance and clear terms before selling built units.
5. **Compliance costs:** domestic or exempt electronics raise prices; offer open hobby and compliant pro variants where both make sense.
