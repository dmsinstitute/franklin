# PhysIDE robot line: full spec v0.1

Date: 2026-12-10. Supersedes the planning notes in `robot-roadmap.md`, which are kept as history.

All performance numbers are design targets or estimates. Prices are distributor snapshots from December 2026 and vary 3–5× between sellers; verify before buying. Every design produced under this spec keeps `physical_validation: false` until a physical test closes it.

---

## 1. Goal

A staged line of robots, each designed by Franklin, ending in a humanoid with a **10 kg per-arm target at 0.60 m reach**. The plan uses a shared DIY actuator family and targets **about $7,800 in new parts across all eight stages**, with increments of about $2,000 where possible.

**Stages:** 1. Extra Small Drone v0.1 → 2. Small Drone v0.1 (Wren-4) → 3. actuator family → 4. arm → 5. wheeled-leg dog → 6. dog with arm → 7. centaur → 8. humanoid.

**End products (decided 2026-12-10): three.**
1. **Drone.**
2. **Dog:** the wheeled-leg dog, sold with or without the arm/head.
3. **Humanoid.**

The actuator family, the arm and the centaur are development stages, not separate product lines. Actuators and arms may still be sold as components or published as designs.

## 2. Principles

1. **AI-designed.** Each stage starts as a Franklin optimization brief (hard constraints, objectives, allowed methods) and returns a set of verified trade-off designs, not one hand-picked parts list.
2. **Every stage is a product**, published as a design package in the PhysIDE Hardware Repository and usable without later stages.
3. **Small increments:** target ≤ ~$2,000 of new parts per stage, plus 30–50% for breakage and some rented GPU time.
4. **Design forward:** the arm is the humanoid's arm; the dog is sized to carry it; the centaur's upper body is the humanoid's upper body.
5. **One actuator family** (S, M, L, XL), shared drivers, firmware and software across all robots.
6. **Honest evidence:** predicted vs measured always labelled; evidence attaches to one exact design version.
7. **Compliance:** parts-origin, NDAA and FCC Covered List checks on every design; "Assembled in USA" claims only where true.
8. **Interchangeable modules:** arms, heads, legs, wheels, batteries and compute attach through one standard interface, so an arm can move from the humanoid to the dog and back (see section 4b).
9. **Use policy:** civilian designs; unarmed units may be sold to law enforcement; the official repository does not host weapon designs, for legal reasons.

## 3. Why stages instead of a direct humanoid

HopeJR and Berkeley Humanoid Lite are examples of low-cost open humanoids. This program budgets for its own payload, reuse, and test targets.

- **Failures stay cheap:** an actuator flaw costs a bench test, not a fallen humanoid.
- **Value at every step:** each stage can sell, attract users or win a grant; a direct humanoid is useless until it walks.
- **One hard problem at a time:** actuators, arm, mobile manipulation, two-arm work, and bipedal balance last.
- **Spending follows progress** in ~$2k steps.
- **It's stronger:** the reference humanoids are built for light objects; this one targets 10 kg per arm.

Building the humanoid directly would skip both drones, the wheeled dog base, and the single-arm dog integration. Section 12 records that parts estimate separately from the staged program.

## 4. Actuator family (stage 3)

Quasi-direct-drive: brushless outrunner motor + planetary or cycloidal gearbox (~6–30:1, ratio chosen per joint by Franklin) + motor driver + magnetic encoder, on a shared CAN-FD bus.

| Size | Peak torque | Used for | DIY target cost | Bought equivalent (approx.) |
|---|---|---|---|---|
| **S** | 15–20 N·m | wrist, gripper, neck | ~$60 | RobStride 02 (~$161), Damiao J4310-class (~$100) |
| **M** | 50–70 N·m | elbow, dog hip abduction, humanoid ankles | ~$95 | RobStride 03 (~$250) |
| **L** | 120–150 N·m | shoulders, dog hip and knee, humanoid hips | ~$130 | RobStride 04 (~$255), Damiao J10010 (~$357) |
| **XL** | 200+ N·m | humanoid knees | ~$200 | J10010 + 2:1 belt (~$390) |

**DIY build:** low-cost outrunner (~$25–60), printed gearbox (metal ring gear or bearings for L/XL), open-source driver clone (~$35), magnetic encoder (~$5), bearings.

**Budget baseline** is to build and test the shared DIY actuator family. Use commercial actuator data and any available reference units to benchmark torque, heat and durability. Price any purchased reference unit or commercial fallback separately.

**Bench tests (exit criteria for stage 3):** peak and continuous torque, speed, efficiency, temperature rise under continuous load, backlash, and durability over a fixed cycle count.

The $400 bench increment allocates $285 for one S, one M, and one L prototype, leaving $115 for the fixture, measurement hardware, and consumables. Price those items together before committing to that increment. The XL prototype is scheduled with the humanoid leg work. Qualify each size against the joint loads and duty cycle before using it in a later stage.

## 4b. Module interface (all robots)

One standard connection for every swappable module (arm, head, leg, wheel, battery, compute):

- **Mechanical:** a quick-release mount with a fixed bolt pattern and alignment features, rated for the worst case it carries (an arm with 10 kg at full reach: ~70 N·m static at the mount, sized with dynamic margin).
- **Electrical:** one connector carrying 48 V power and the CAN-FD bus, keyed so it can't be plugged in wrong; the same voltage and bus on every robot.
- **Self-description:** each module stores its ID, type, version, kinematics and calibration on board; the robot reads it on connect and loads the right model and limits automatically.
- **Software:** control policies are trained with the full range of modules each body may carry (e.g. the dog with and without an arm), so swapping a module doesn't need retraining.
- **Evidence:** a module's test results travel with its version; a robot with a swapped module is a new configuration until its checks pass.

Benefits: easier repairs and upgrades, one arm serving both dog and humanoid, fewer separate parts to design and stock. Costs: connectors add some weight, price and failure points, so the interface is kept to one design and bench-tested for cycles and loads in stages 3–4.

## 5. Arm (stage 4)

**Spec:** 7 joints (3 shoulder, 1 elbow, 3 wrist), 0.6 m reach, two-finger gripper, wrist camera.
- **Payload:** 10 kg at 0.60 m reach. The bench stretch target is 20 kg at 0.30 m reach. The initial humanoid carry target is 20 kg total with both hands close to the body.
- **Peak torque targets** (1.75× margin, ~4.5 kg arm): shoulder ~126 N·m, elbow ~55 N·m, wrist ~17 N·m; gripper ~100 N grip force.
- **Holding:** continuous ratings are about a third of peak, so long holds at full reach overheat the shoulder. Mitigations: shoulder gravity-compensation spring (required), close-in carrying, optional brakes.
- **Weight-saving:** motors near the shoulder, elbow and wrist driven by belts or cables.
- **Option:** 6 joints (drop wrist yaw) where tasks allow.
- **Safety:** torque and current limits, collision detection, hardware e-stop before any use near people.
- **Useful as:** a strong, low-cost arm for labs and makers (hobby arms lift well under 1 kg).
- **Exit:** lifts 10 kg at 0.6 m repeatedly and carries 10 kg close-in for 10 minutes within thermal limits.

## 6. Wheeled-leg dog (stage 5)

**Spec:** four legs, each with hip abduction (M), hip pitch (L), knee (L) and a hub-motor wheel; ~25–30 kg including a mounted 10 kg-class arm and payload.
- **Why wheels:** rolls on flat floors (fast, long range), steps over obstacles and climbs stairs; matches plant, warehouse and data-centre routes.
- **Base stability:** sized so one arm holding 10 kg at full reach (~60 N·m tipping moment) can't tip it; arm mounted near the front shoulders.
- **Option:** 2-joint legs (no hip abduction), 4 fewer actuators; test in simulation first for turning and stairs.
- **Power:** 48 V pack built from 21700 cells.
- **Compute:** Jetson Orin Nano class onboard.
- **Sensors:** depth camera, 2D lidar, IMU, fixed body cameras.
- **Control:** locomotion policy trained by reinforcement learning in simulation (Isaac Lab or MuJoCo), trained with arm mass and loads included.
- **Useful as:** inspection robot (thermal, gauges, gas) for sites that can't use Chinese robots; university research platform.
- **Exit:** walks, rolls and climbs stairs carrying a 10 kg dummy payload; completes a mapped route autonomously.

## 7. Dog with arm and head (stage 6)

The stage-4 arm mounts on the dog and doubles as neck and head, with the gripper camera as the "eye".
- Keep fixed body cameras for navigation while the arm works, plus one third-person view of the arm and object (the ALOHA pattern) for manipulation learning.
- Raised mount or short lift so the gripper reaches counters (~0.9 m).
- **Useful as:** mobile manipulator: fetch and carry, door opening, assistive help for elderly and disabled people.
- **Exit:** picks up, carries and delivers a 10 kg object along a route; opens a standard door.

## 8. Centaur (stage 7)

A torso with two arms and a head on the dog base, with a waist actuator (L). The upper body is designed as the humanoid's upper body.
- **Useful as:** two-handed mobile manipulator for homes and light industry (boxes, laundry, groceries).
- **Exit:** two-handed tasks; carries 2 × 10 kg.

## 9. Humanoid (stage 8)

The centaur's upper body on two legs.
- **Per leg:** hips 2 L + 1 M, knee XL, ankle 2 M; pelvis; bigger battery.
- **Control:** bipedal policy trained in simulation; everything above the hips already proven.
- **Exit:** walks and balances on flat ground and gentle slopes, carrying a load.

## 10. Drones (stages 1–2)

Proves the Franklin pipeline: design, verify, build, fly.
- **Stage 1, Extra Small Drone v0.1:** recreational quadcopter. Design to 240 g ready to fly, including battery, camera and hardware, with a hard target below 250 g. Complete CAD and electrical checks, then weigh the assembled configuration and measure hover current and flight time. Stabilized recording and GNSS-assisted recovery are design objectives.
- **Stage 2, Small Drone v0.1:** build and fly the existing CAD-verified Wren-4 and compare measured flight time with its prediction.
- **Note:** FCC added foreign-made drones and critical components to the Covered List in December 2025 (with exemptions). Every drone design runs the Covered List and NDAA checks.

## 11. Shared stack

- **Electronics:** one driver design per actuator size (or shared multi-axis boards), CAN-FD bus, onboard Jetson-class computer from stage 5.
- **Software:** ArduPilot (drone); ROS 2 (ground robots); RL locomotion in simulation; manipulation learned from demonstrations, compatible with the LeRobot ecosystem.
- **Teleoperation first:** remote control for hard tasks while learned skills are built up.
- **Training compute:** team desktops (RTX 4070 12 GB for training; RTX 3050 box with 96 GB RAM for simulation, data and design searches); rented A100/H100 by the hour for large manipulation models and humanoid-scale training.

## 12. Cost

**Per stage, DIY actuators (targets, before 30–50% breakage margin):**

| Stage | Added cost |
|---|---|
| 1. Extra Small Drone | ~$230–370, preliminary |
| 2. Small Drone (Wren-4) | ~$100–170 |
| 3. Bench actuators | ~$400 |
| 4. 10 kg arm | ~$940 (6-joint ~$880; bought actuators ~$2,050) |
| 5. Wheeled-leg dog | ~$2,600 (2-joint legs ~$2,200) |
| 6. Dog with arm/head | ~$300 |
| 7. Centaur | ~$1,200 |
| 8. Humanoid | ~$1,850 |
| **Subtotal, stages 2–8** | **~$7,400** |
| **Total, stages 1–8** | **$7,620–7,830, about $7,800** |

**Direct humanoid parts target** is $4,390 from the actuator bench ($400), first arm ($940), second arm and torso ($1,200), and legs and pelvis ($1,850). This gives a roughly $5,000 planning target for the humanoid hardware. The estimate assumes those line items cover the standalone body and needs a complete bill of materials. Physical tests must establish full-reach arm duty, loaded balance, and walking.

The staged and direct totals are DIY parts targets. Labor, tools, shipping, tax, purchased reference actuators, and the 30–50% breakage allowance are extra. Revise the downstream budget if the DIY sizes miss their cost or physical performance targets.

**Arm-strength alternatives (bought actuators, per arm):** 2 kg ~$1,100; 5 kg ~$1,700; **10 kg ~$2,050 (chosen)**; 15 kg ~$2,700. A dog for a 2 kg arm costs ~$2,500–3,000; for a 10 kg arm ~$4,000–4,500 (bought) or ~$2,600 (DIY).

**Cost levers:** DIY actuators; shoulder gravity compensation; light distal links; optional 6-joint arm and 2-joint dog legs; shared driver boards; bulk buying direct once designs freeze; printed and extrusion structure; cell-built batteries; cheap hub motors; depth camera and 2D lidar before 3D lidar.

## 13. Risks

1. **Actuator cost and strength,** especially L and XL; the ground-robot budget depends on stage 3.
2. **Time:** months per stage at ~20 hours a week for two people.
3. **Sim-to-real** gaps for locomotion and manipulation policies.
4. **Safety and liability** for strong arms near people; insurance and clear terms before selling built units.
5. **Compliance costs:** domestic or exempt electronics raise prices; offer open hobby and compliant pro variants where both make sense.
6. **Manipulation autonomy** remains partly unsolved; early units rely on teleoperation for hard tasks.

## 14. Open decisions

- 7 vs 6 joints per arm.
- 3-joint vs 2-joint dog legs (decide in simulation).
- Whether to merge stage 6 into stage 7.
- Rename the `.fdev` package format before outside use.
- Team agreement terms (roles, equity with vesting, IP assignment, equipment contributions).

## References

- HopeJR announcement coverage: TechCrunch (2025-05-29), SiliconANGLE (2025-05-30), heise.
- Actuator prices: actuatorlist.com, Seeed Studio, Foxtech, Zennixtek, RobotShop (snapshots, December 2026).
- FCC Covered List action on foreign drones (December 2025) and later exemptions: DroneLife, Wiley, Mayer Brown, Greenberg Traurig.
