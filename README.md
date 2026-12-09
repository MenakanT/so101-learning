# SO-101 Learning

Learning robotics fundamentals on an SO-101 arm with [LeRobot](https://github.com/huggingface/lerobot):
from reading raw motor encoders, through kinematics, to collecting teleop demos and training an
ACT policy. I'm a mechatronics student, and the goal is to understand every layer rather than
just have it work, so the early steps use plain Python + numpy instead of black-box libraries.

## Hardware

| | Follower (`junior`) | Leader (`alfred`) |
|---|---|---|
| Motors | 6x Feetech STS3215 (7.4 V) | 6x Feetech STS3215 (7.4 V) |
| Gearing | 1/345 on all joints | pan 1/191, shoulder lift 1/345, elbow 1/191, wrist flex/roll + gripper 1/147 |
| Role | Driven arm (torque on) | Passive arm moved by hand (torque off) |

- 5 DOF + gripper: `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`.
- The leader uses lower gear ratios so it is easy to backdrive by hand; the follower uses
  1/345 everywhere for torque.
- **Power: never above ~7.4 V.** A 12 V supply makes the motors blink an over-voltage error.
- Cameras (not mounted yet): 1 wrist camera + 1 webcam.

## Software setup

- Ubuntu, LeRobot 0.6.2 (editable install), conda env `lerobot` with Python 3.12.
  Use that env for everything: the Python 3.14 `base` env breaks LeRobot's CLI parser (draccus).
- Feetech motors are driven through `rustypot` in this LeRobot version.

```bash
conda activate lerobot
```

**Stable port names.** `ttyACM0/1` depend on plug order, so a udev rule matches each board's
USB serial number and creates fixed names: `/dev/so101_follower` and `/dev/so101_leader`.

```bash
sudo cp setup/99-so101.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules && sudo udevadm trigger
```

**Teleoperation** (leader drives follower):

```bash
./scripts/teleop.sh
```

At *"Press ENTER to use provided calibration file"*, press ENTER (typing `c` recalibrates).

## Repo layout

| Path | What it is |
|---|---|
| `step1_read_joints.py` | Step 1: reads raw encoder ticks with torque off, converts them to joint angles by hand, logs to CSV |
| `step2_move_joint.py` | Step 2: moves one follower joint out and back with a torque limit, speed-capped ramp, joint-limit clipping and stall/saturation aborts; `--hold-others` holds the rest of the arm still |
| `scripts/teleop.sh` | One-command teleop; checks both arms are connected first |
| `scripts/fix_leader_wrist_ids.py` | One-off fix that swapped the leader's wrist motor IDs (see below) |
| `setup/99-so101.rules` | udev rule for the fixed port names |
| `setup/alfred_before_id_swap.json` | Leader calibration from before the wrist fix, kept for reference |
| `logs/` | CSV logs from each step, for plotting |
| `paper/` | Write-up on inverse kinematics (LaTeX) |

## Roadmap

- [x] 1. Read joint states
- [x] 2. Command individual joints safely (torque limits, speed cap, Ctrl+C disables torque)
- [ ] 3. Log target vs actual joint angles, plot tracking error
- [ ] 4. Coordinate frames from the URDF
- [ ] 5. Forward kinematics → end-effector XYZ
- [ ] 6. Jacobian
- [ ] 7. Inverse kinematics (damped least squares)
- [ ] 8. Camera calibration
- [ ] 9. LeRobot recording + teleop demos (teleop working)
- [ ] 10. Dataset inspection
- [ ] 11. Train ACT

## Notes and lessons

### Encoder basics
Each STS3215 has a 12-bit magnetic encoder: 4096 ticks per revolution, about 0.088° per tick.
Calibration stores two things per joint:
- **Homing offset:** shifts the raw reading so the arm's middle pose reads 2048 (the centre of the range).
- **Range min/max:** the joint's real travel, used to map leader positions onto the follower.

### The crossed wrist (fixed 2026-12-07)
Teleop maps leader motor ID *n* to follower motor ID *n*. On the leader, the wrist-flex motor
answered as ID 5 and the wrist-roll motor as ID 4, so tilting the leader made the follower's
wrist spin. A clue was in the old calibration: "wrist_flex" swept 3833 ticks (~337°), which only
a continuous roll joint can do.

The ID lives in each motor's EEPROM, so it can be rewritten over USB. Two motors can't share an
ID on one bus, so the swap goes through a free temporary ID, like swapping two variables:
`4 → 10`, `5 → 4`, `10 → 5`. The script checks first that the IDs really are crossed (so
running it twice can't undo the fix), then verifies after. Tilting the wrist moved ID 5 by 1994
ticks before the swap and ID 4 by 2351 ticks after. Recalibrated, wrist_flex now sweeps 207°.

### Why a per-tick speed cap made teleop laggy
`--robot.max_relative_target` clips each new target to within a few degrees of the follower's
*present* position. The servo always lags its target slightly, so the allowed goal was always
measured from a point that was already behind, and the follower kept chasing a held-back target.
Teleop runs without it; a looser cap can be passed for one run:
`./scripts/teleop.sh --robot.max_relative_target=20`.

### Other gotchas
- A flaky USB cable caused `error -71` and random disconnects. Swapping the cable fixed it.
- `TypeError: str | None is not callable` from a `lerobot-*` command means it ran in the wrong
  conda env (Python 3.14). Run `conda activate lerobot` first.
