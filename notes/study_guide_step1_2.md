# SO-101 study guide: Step 1 recap + Step 2 prep (for when I'm away from the arm)

> **Paste this whole file into a Claude chat.** Then say something like:
> "Quiz me on Section 4" or "Explain 3.2 like I'm a mechatronics student" or attach one of my
> CSV logs from `logs/` and ask for plots.
>
> **Instructions for Claude (chat):** You are tutoring me. I'm a 3rd-year mechatronics student.
> Teach the concept/math first, then code. Don't just hand me answers to the quiz questions;
> make me try first and give hints. I don't have the hardware right now, so keep everything
> offline (reasoning, numpy, plotting my CSV logs). Prefer plain Python + numpy.

---

## 1. Where the project is right now (2026-12-07)

**Goal:** learn robotics on an SO-101 arm (LeRobot), working up from raw encoders to kinematics
to training an ACT imitation-learning policy. Understand every layer, not just make it work.

**Hardware:**
- Two 6-motor arms (5 DOF + gripper), Feetech STS3215 smart servos (7.4 V versions).
  Joints: `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`.
- **Follower** (`junior`): the robot that does the work. All joints 1/345 gearing (high torque).
- **Leader** (`alfred`): moved by hand, torque off. Lower gearing (1/191, 1/147) so it's easy to
  backdrive. In teleop the follower copies the leader joint-for-joint.
- Power: never above ~7.4 V (12 V → over-voltage blink). Follower currently on 5 V (weaker; gripper
  doesn't fully close).

**Software:** Ubuntu, conda env `lerobot` (Python 3.12), LeRobot 0.6.2. Fixed port names via a
udev rule: `/dev/so101_follower`, `/dev/so101_leader`. Teleop works (`./scripts/teleop.sh`).

**Roadmap:**
1. [x] Read joint states  ← **done**
2. [ ] Command individual joints safely  ← **next**
3. [ ] Log q_target vs q_actual, plot tracking error
4. [ ] Coordinate frames (from the URDF)
5. [ ] Forward kinematics → end-effector XYZ
6. [ ] Jacobian
7. [ ] Inverse kinematics (damped least squares)
8. [ ] Camera calibration
9. [ ] LeRobot recording + teleop demos
10. [ ] Dataset inspection
11. [ ] Train ACT

**Things already solved along the way:**
- **Crossed wrist IDs on the leader.** Motor IDs 4 and 5 were swapped, so tilting the leader wrist
  spun the follower's wrist. Clue: "wrist_flex" swept ~337°, which only a continuous roll joint can.
  Fixed by rewriting IDs in EEPROM through a temp ID (4→10, 5→4, 10→5), like swapping two variables.
- **Laggy teleop from a per-step cap.** `max_relative_target` clipped each new target to within a few
  degrees of the follower's *present* position. Since a servo always lags its target, the cap was
  measured from a point already behind, so it kept chasing. Lesson: rate-limit relative to the
  *last commanded target*, not the measured position.
- Flaky USB cable → `error -71` disconnects. Wrong conda env → `TypeError: str | None is not callable`.

---

## 2. What Step 1 actually did

Script: `step1_read_joints.py` (full source in the appendix). It:
1. Loads the calibration JSON for the arm.
2. Opens the serial bus and **disables torque** (arm goes limp, nothing can move under power).
3. One-time health check: reads voltage (units of 0.1 V) and temperature of every motor.
4. Sanity check: converts raw ticks → degrees **by hand**, compares against LeRobot's own
   conversion (should differ by ~0°).
5. Loops at 20 Hz: read raw ticks → convert → print → write a CSV row.
6. Ctrl+C → disconnect with torque disabled, then reports actual loop rate and timing jitter.

Logs (in `logs/`): CSV columns are `t_s`, then `<joint>_ticks` ×6, then `<joint>_val` ×6
(degrees for body joints, % open for gripper). ~400–1250 rows each.

---

## 3. Concepts to own from Step 1

### 3.1 Encoders and ticks
- STS3215 has a **12-bit magnetic (absolute) encoder**: 2¹² = 4096 counts per output revolution.
- Resolution ≈ 360/4095 ≈ **0.088° per tick**.
- "Absolute" means it knows its angle at power-up (no homing move needed), within one turn.
- The encoder is on the **output shaft**, after the gearbox, so gear ratio doesn't change
  ticks-per-degree of the joint. Gearing changes torque and backdrivability, not resolution.

### 3.2 Calibration: homing offset + range
Each joint's calibration stores:
- **homing_offset**: written into the servo so its raw reading is shifted (the middle pose ≈ 2048).
  The servo firmware subtracts this *before* reporting `Present_Position`.
- **range_min / range_max**: the actual physical travel recorded when you swept each joint.

Conversion used in Step 1:
```
body joints:  q_deg = (ticks - mid) * 360/4095,   mid = (range_min + range_max)/2
gripper:      g_pct = (ticks - range_min) / (range_max - range_min) * 100
```
So 0° means "middle of this joint's recorded range", **not** a geometric zero like "arm straight up".
This matters later: for forward kinematics (Step 5) you need angles that match the URDF's zero
pose, which means finding a per-joint offset (and possibly a sign flip).

### 3.3 The serial bus
- All 6 servos share one half-duplex serial line (daisy chain). Each has an **ID (1–6)** stored in EEPROM.
- You talk to them by reading/writing **registers** (control table): `Present_Position`,
  `Present_Voltage`, `Present_Temperature`, `Torque_Enable`, `Goal_Position`, ...
- **sync_read / sync_write**: one packet addresses all motors at once → much faster than 6 separate
  round trips. This is what sets how fast your control loop can run.
- Two motors can't share an ID on one bus (their replies collide), hence the temp-ID swap trick.

### 3.4 Torque on vs off
- Torque OFF: motor is limp, you can move it by hand, it still reports position. Safe for reading.
- Torque ON: servo runs its internal position controller toward `Goal_Position`.
- Gotcha: turning torque off on the follower while it holds a pose → it drops under gravity. Support it.

### 3.5 Fixed-rate loops and jitter
- The loop schedules `next_tick += period` and sleeps until then, instead of `sleep(period)` each time.
  The second version **drifts** because it ignores how long the work itself took.
- **Jitter** = std dev of the time between samples. Matters later: a controller or a
  numerical derivative (velocity = Δq/Δt) assumes Δt is what you think it is.

---

## 4. Self-quiz: Step 1 (try before asking Claude for the answer)

1. A joint reads 3071 ticks. Its range is [1100, 3000]. What angle does Step 1 report? Is that
   physically suspicious? Why might it happen?
2. Why does the gripper get a % instead of degrees?
3. If the encoder were on the motor shaft *before* a 1/345 gearbox, what would the joint
   resolution be? Why is that design not used here (think: absolute position across turns)?
4. Why might the first rows of a log be identical (see the follower log: every value repeats)?
   Is that a bug?
5. Two sync_reads of 6 motors at 1 Mbaud: estimate the bytes per packet and the max loop rate.
   What else limits it in practice (USB latency timer)?
6. Why did comparing "our formula vs LeRobot's" matter? What would a nonzero difference tell you?
7. Leader wrist_flex swept 3833 ticks before the fix. Convert to degrees. Why does that prove
   it was really the roll joint?
8. `sleep(period)` vs `next_tick += period`: after 1000 iterations with 2 ms of work each at 20 Hz,
   how much has the naive version drifted?

### Offline exercises with the logs (attach a CSV to the chat)
- Plot each `<joint>_val` vs `t_s`. Label which motions you remember doing.
- Compute actual sample rate and jitter from `t_s`. Histogram the Δt.
- **Back out the calibration**: for each joint, `mid = ticks - val / 0.08791`. Is it constant
  across all rows? (It should be: that's a check of the formula.)
- Compare leader vs follower ranges per joint. Which joints did you exercise fully?
- Compute joint velocity with `np.diff(q)/np.diff(t)`. How noisy is it? Why? (Hint: quantisation
  to 0.088° divided by 0.05 s.) Try a moving average and see the lag it adds.

---

## 5. Prep for Step 2: commanding joints safely

Nothing moves until I confirm hardware state. But all of this can be understood offline.

### 5.1 How the servo controls position
- Inside each STS3215 there's a **position loop** (essentially PD/PID on encoder error) driving
  the motor via PWM. You don't send torque or voltage: you send a `Goal_Position` (in ticks).
- Gains are registers (`P_Coefficient`, `I_Coefficient`, `D_Coefficient`). LeRobot lowers P from the
  factory default to reduce shakiness. Lower P → softer, more tracking error, less oscillation.
- Steady-state error under gravity: a pure-P loop needs nonzero error to produce holding torque.
  (Predict: the shoulder_lift will sag below target more than the wrist. Step 3 will measure this.)

### 5.2 The safety layers to put in the Step 2 script
| Layer | Where | Why |
|---|---|---|
| **Torque limit** (`Torque_Limit` register) | in the servo | caps max output torque → if it hits something, it pushes softly |
| **Speed cap** (software) | your loop | ramp the target at ≤ N deg/s instead of jumping |
| **Joint limits** (clip to calibrated range, with margin) | your loop | never command outside physical travel |
| **One joint at a time, small steps** | test plan | easy to see what's happening |
| **Ctrl+C → disable torque** (`try/finally`) | your code | any exit path leaves the arm limp |
| **Health checks** (voltage, temperature) | start + loop | stop if a motor overheats |
| Hardware state confirmation | you | arm clear of obstacles, supported, power correct |

### 5.3 Rate-limiting the target (the math)
To move from q₀ to q_goal with max speed v_max at loop period Δt:
```
step_max = v_max * Δt
q_cmd[k+1] = q_cmd[k] + clip(q_goal - q_cmd[k], -step_max, +step_max)
```
**Key lesson from teleop:** step from the *last commanded* q_cmd, not from the measured position.
Otherwise servo lag eats into every step and the arm crawls.

Smoother alternatives to know (and maybe use in Step 3):
- **Trapezoidal velocity profile:** accelerate at a_max, cruise at v_max, decelerate.
- **Minimum-jerk:** `s(τ) = 10τ³ − 15τ⁴ + 6τ⁵`, τ = t/T ∈ [0,1], `q(t) = q₀ + (q_goal − q₀)·s(τ)`.
  Zero velocity *and* acceleration at both ends → gentle on gears.

### 5.4 Self-quiz: Step 2
1. v_max = 20 °/s at 50 Hz. Max step per loop in degrees? In ticks?
2. Moving shoulder_lift 40° at that speed: how long does it take? How many loop iterations?
3. Why clip `Goal_Position` to the calibrated range *with a margin* rather than exactly to it?
4. What happens if your script crashes between `enable_torque()` and the loop, without `finally`?
5. A torque limit of 30% on a 1/345 follower at 5 V vs 7.4 V: which gives more actual torque? Why
   does supply voltage matter for a servo's max torque?
6. Derive the max velocity and max acceleration of the minimum-jerk profile in terms of Δq and T.
   (Answer to check yourself: v_max = 1.875·Δq/T at τ = 0.5.)
7. When you command a new target and immediately read `Present_Position`, why won't it match? List
   at least three reasons (speed limit, P gain, gravity, bus latency, ...).
8. Why command **one joint** and hold the others at their current measured position, instead of
   just not sending them a goal?

### 5.5 Sketch of what the Step 2 script will look like (pseudocode, not final)
```
load calibration
connect bus
try:
    read current q (ticks) for all joints  -> q_cmd = q_now   # no jump at enable
    write Torque_Limit (low), maybe Acceleration
    write Goal_Position = q_now for all joints
    enable torque
    for each step:
        q_cmd[j] += clip(q_goal - q_cmd[j], ±v_max*dt)
        q_cmd[j] = clip(q_cmd[j], range_min+margin, range_max-margin)
        sync_write Goal_Position
        sync_read Present_Position          # log both to CSV (sets up Step 3)
        check temperature / voltage
        sleep to next tick
finally:
    disable torque, disconnect
```
Question for yourself: why set `Goal_Position = current position` **before** enabling torque?

---

## Appendix: full source of `step1_read_joints.py`

```python
"""
Step 1 — Read joint states (read-only, torque OFF, nothing moves).
"""
import argparse, csv, time
from datetime import datetime
from pathlib import Path

import draccus
import numpy as np
from lerobot.motors import Motor, MotorCalibration, MotorNormMode, SerialMotorsBus

TICKS_PER_REV = 4096
DEG_PER_TICK = 360.0 / (TICKS_PER_REV - 1)  # ~0.088 deg/tick

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

CAL_DIR = Path.home() / ".cache/huggingface/lerobot/calibration"
ARMS = {
    "follower": {"port": "/dev/so101_follower", "cal": CAL_DIR / "robots/so_follower/junior.json"},
    "leader": {"port": "/dev/so101_leader", "cal": CAL_DIR / "teleoperators/so_leader/alfred.json"},
}


def ticks_to_joint_values(raw, cal):
    """Body joints -> deg about the middle of the range; gripper -> % open.
    The servo firmware has already subtracted the homing offset."""
    out = {}
    for j in JOINTS:
        c = cal[j]
        if j == "gripper":
            out[j] = (raw[j] - c.range_min) / (c.range_max - c.range_min) * 100.0
        else:
            mid = (c.range_min + c.range_max) / 2.0
            out[j] = (raw[j] - mid) * DEG_PER_TICK
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS, default="follower")
    ap.add_argument("--port")
    ap.add_argument("--hz", type=float, default=20.0)
    args = ap.parse_args()

    port = args.port or ARMS[args.arm]["port"]
    with open(ARMS[args.arm]["cal"]) as f:
        cal = draccus.load(dict[str, MotorCalibration], f)

    motors = {
        j: Motor(i + 1, "sts3215", MotorNormMode.RANGE_0_100 if j == "gripper" else MotorNormMode.DEGREES)
        for i, j in enumerate(JOINTS)
    }
    bus = SerialMotorsBus(port=port, motors=motors, calibration=cal)

    log_path = Path(__file__).parent / "logs" / f"step1_{args.arm}_{datetime.now():%Y%m%d_%H%M%S}.csv"
    log_path.parent.mkdir(exist_ok=True)

    bus.connect()
    try:
        bus.disable_torque()  # limp: support the follower first!

        volts = bus.sync_read("Present_Voltage", normalize=False)      # 0.1 V units
        temps = bus.sync_read("Present_Temperature", normalize=False)  # deg C
        for j in JOINTS:
            print(f"{j:14} {volts[j] / 10:5.1f}V {temps[j]:4d}C")

        raw = bus.sync_read("Present_Position", normalize=False)
        ours = ticks_to_joint_values(raw, cal)
        theirs = bus.sync_read("Present_Position")
        print("max diff vs LeRobot:", max(abs(ours[j] - theirs[j]) for j in JOINTS if j != "gripper"))

        period = 1.0 / args.hz
        with open(log_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_s"] + [f"{j}_ticks" for j in JOINTS] + [f"{j}_val" for j in JOINTS])
            t0 = time.perf_counter()
            next_tick = t0
            while True:
                raw = bus.sync_read("Present_Position", normalize=False)
                t = time.perf_counter() - t0
                q = ticks_to_joint_values(raw, cal)
                w.writerow([f"{t:.4f}"] + [raw[j] for j in JOINTS] + [f"{q[j]:.3f}" for j in JOINTS])
                next_tick += period
                time.sleep(max(0.0, next_tick - time.perf_counter()))
    except KeyboardInterrupt:
        pass
    finally:
        bus.disconnect(disable_torque=True)


if __name__ == "__main__":
    main()
```
(Slightly trimmed: prints and the end-of-run rate/jitter summary removed.)
