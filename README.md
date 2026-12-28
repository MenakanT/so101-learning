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

**On a new computer (Linux, macOS or Windows).** LeRobot 0.7.1 from PyPI has the same motor API:

```bash
conda create -n lerobot python=3.12 -y
conda activate lerobot
pip install "lerobot[feetech]==0.7.1" matplotlib
```

The scripts find each arm by its board's USB serial number, so no port setup is needed
(`SO101_FOLLOWER_PORT` / `SO101_LEADER_PORT` override it). The calibration files live on the
computer, but the motors keep the same numbers in EEPROM, so read them back instead of
recalibrating (a new calibration would make `urdf/joint_map.json` wrong):

```bash
python scripts/recover_calibration.py --arm follower
```

**Stable port names (Linux, needed for `teleop.sh`).** `ttyACM0/1` depend on plug order, so a udev rule matches each board's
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
| `so101_common.py` | Shared helpers: finds the arm's port, loads its calibration, reads the keyboard on any OS |
| `step1_read_joints.py` | Step 1: reads raw encoder ticks with torque off, converts them to joint angles by hand, logs to CSV |
| `step2_move_joint.py` | Step 2: moves one follower joint out and back with a torque limit, speed-capped ramp, joint-limit clipping and stall/saturation aborts; `--hold-others` holds the rest of the arm still. Step 3 added `--feedforward` (lag cancelling) and `--profile minjerk` |
| `step3_plot.py` | Step 3: plots commanded vs measured angle, tracking error and load for any log, with lag, sag, overshoot and peak-error stats |
| `step3_speed_fit.py` | Step 3: fits ramp lag against speed (least squares) to identify the servo's time constant |
| `results/step03/` | Step 3 plots |
| `urdf/so101_new_calib.urdf` | SO-101 URDF from TheRobotStudio's SO-ARM100 repo (joint/link definitions) |
| `step4a_read_urdf.py` | Step 4: parses the URDF with the standard-library XML parser and prints the joint chain |
| `step4b_frames.py` | Step 4: builds every joint frame with numpy 4x4 transforms (rpy, Rodrigues) and plots the arm |
| `step4c_joint_map.py` | Step 4: read-only, hand-guided test that finds the sign and offset between our joint angles and the URDF's |
| `step5_fk_check.py` | Step 5: holds the arm in a pose, compares forward kinematics with ruler measurements of the wrist and fits the shoulder/elbow offsets |
| `step5_plot.py` | Step 5: plots measured vs predicted wrist positions, before and after the fit |
| `results/step05/` | Step 5 plot |
| `step6_jacobian.py` | Step 6: position Jacobian from geometry, checked against finite differences; finds the singular poses and maps manipulability |
| `results/step06/` | Step 6 manipulability map |
| `step7_ik.py` | Step 7: damped-least-squares IK in simulation (`--target X Y Z` in mm); `--experiments` runs random targets and compares it with the pseudo-inverse near a singular pose |
| `step7b_ik_arm.py` | Step 7: IK on the real follower with path, table, speed and torque checks; corrects itself from the encoders, then compares the tip with ruler measurements (`--plan` and `--dry-run` never move the arm) |
| `step7c_compare_runs.py` | Step 7: compares the two real-arm runs, before and after the `wrist_flex` offset change |
| `results/step07/` | Step 7 plots: damped vs undamped, the effect of the damping value, and the error on the real arm |
| `urdf/joint_map.json` | Step 4 result: `q_urdf = sign * (q_ours - offset)` per joint; shoulder and elbow offsets refined in step 5, `wrist_flex` in step 7 |
| `results/step04/` | Step 4 frame plots |
| `scripts/teleop.sh` | One-command teleop; checks both arms are connected first |
| `scripts/recover_calibration.py` | Rebuilds a calibration file from the motors (read-only) and checks it against the step 1 logs |
| `calibration/` | Backup of both arms' calibration files, written by the script above |
| `scripts/fix_leader_wrist_ids.py` | One-off fix that swapped the leader's wrist motor IDs (see below) |
| `setup/99-so101.rules` | udev rule for the fixed port names |
| `setup/alfred_before_id_swap.json` | Leader calibration from before the wrist fix, kept for reference |
| `logs/` | CSV logs from each step, for plotting |
| `paper/` | Write-up on inverse kinematics (LaTeX) |

## Roadmap

- [x] 1. Read joint states
- [x] 2. Command individual joints safely (torque limits, speed cap, Ctrl+C disables torque)
- [x] 3. Log target vs actual joint angles, plot tracking error
- [x] 4. Coordinate frames from the URDF
- [x] 5. Forward kinematics → end-effector XYZ
- [x] 6. Jacobian
- [x] 7. Inverse kinematics (damped least squares), in simulation and on the real arm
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

### IK: joint limits caused the misses, not the damping
From the zero pose, the solver reached 79.5% of 200 random reachable targets. 40 of the 41 misses had a
joint stuck at its limit: clipping stops the joint, but the solver keeps asking for the same motion.
Trying up to 10 starting poses raised it to 99%. Damping matters near singular poses instead: with the
target sliding 5 mm past full reach, the peak joint speed was 138°/s with damping and 2439°/s without.
The solver ignores the table and self-collisions, so check a solution before sending it to the arm.

### IK on the real arm: 12 mm of servo error, then 11.5 mm of something else
Averages over 7 visits to 5 targets:

| | Error |
|---|---|
| On arrival, by the encoders | 12.4 mm |
| After self-correction, by the encoders | 1.1 mm |
| Final, by ruler | 11.5 mm |

- **The elbow stops short when it has to lift** (about 3.5°, against 0.5° when lowering), because the
  servos have no integral action. Slowly shifting the command until the encoders read the goal fixes it.
- **The `wrist_flex` offset set by eye was about 4° off.** Fitting it to one run predicted 7 mm, but a
  new run gave 11.5 mm. Testing a fit on new data matters: it helped (14.7 to 11.3 mm of model error on
  the same readings), but much less than it promised.
- **Still unexplained:** the tip is about 9 mm short going forward. A ruler can't tell a model error from
  a measuring error, so this needs the camera in step 8.
- The log `step7b_20261227_210716.csv` is from the first version of the script. Its distances for targets
  C and D were measured straight ahead instead of along the arm, so only its encoder data is usable.

### Other gotchas
- A flaky USB cable caused `error -71` and random disconnects. Swapping the cable fixed it.
- `TypeError: str | None is not callable` from a `lerobot-*` command means it ran in the wrong
  conda env (Python 3.14). Run `conda activate lerobot` first.
