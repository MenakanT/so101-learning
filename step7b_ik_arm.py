"""
Step 7b — Inverse kinematics on the real follower arm, measured with a ruler.

For each target:  IK gives joint angles -> the path is checked -> you press Enter -> the arm moves there
-> it corrects itself using its encoders -> you measure the tip with a ruler. The error is then split up:

    on arrival    FK(joint angles on arrival) - target     the joints did not get where they were told
    servo error   FK(joint angles after correcting) - target       what is left of that
    model error   ruler - FK(joint angles after correcting)        FK is wrong about where that puts the tip
    total error   ruler - target                           servo + model

Self-correction: the servos push in proportion to their error, so friction and weight can leave a joint
(mostly the elbow) a few degrees short. The script shifts the command slowly until the encoders read the goal.

What you measure (the tip = the very end of the closed gripper fingers), all in mm, from the pan axis =
the centre of the base servo's horn:
    h  height of the tip above the table
    f  forward distance, straight ahead from the pan axis. NOT diagonally along the arm
    s  sideways distance from the straight-ahead line, + to the arm's left, - to its right
Tape down the base and a sheet of paper, and draw the straight-ahead line on it once.

Safety:
  before a move   the target and the whole path must keep the arm 40 mm above the table, away from its own
                  base and upper arm, and 5 deg inside the joint limits. If not, that target is skipped.
  every move      waits for Enter. Smooth (min-jerk) motion, all joints together, joint speed capped.
  while torque on Torque_Limit capped. Torque goes off if a joint stalls or saturates, a motor gets hot,
                  the voltage drops, or the arm sags to within 15 mm of the table.
  Ctrl+C          torque off at any time.  TORQUE OFF MEANS THE ARM DROPS: keep the space under it clear.

Usage (conda activate lerobot first):
  python step7b_ik_arm.py --plan                     # no arm needed: show the targets and planned moves
  python step7b_ik_arm.py --dry-run                  # arm connected but limp: plan from its real pose
  python step7b_ik_arm.py                            # the real thing
  python step7b_ik_arm.py --no-correct               # without the self-correction, to compare
  python step7b_ik_arm.py --target 250 0 150         # your own target(s), x y z [mm] in the base frame
  python step7b_ik_arm.py --analyse logs/step7b_<time>.csv     # results table and figure from a log
Base frame: x forward, y left, z up. Angles inside the script are in the URDF convention.
"""
import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from so101_common import JOINTS, find_port, load_calibration, stdin_line
from step4a_read_urdf import load_urdf
from step6_jacobian import ARM, TOOL, frames_at, tool_position
from step7_ik import TOL, joint_limits, solve_ik

HERE = Path(__file__).parent
FIGURE = HERE / "results" / "step07" / "hardware_ik_error.png"
DEG_PER_TICK = 360.0 / 4095
TABLE_Z = -0.0071                    # the table in the base frame [m] (z0 = 7.1 mm in the step 5 fit)

# A is visited three times, coming from different places: the spread of those three shows the repeatability.
TARGETS = [("A", 250, 0, 150), ("B", 300, 0, 100), ("C", 220, 120, 180), ("A", 250, 0, 150),
           ("D", 220, -120, 120), ("E", 280, 0, 230), ("A", 250, 0, 150)]
READY_DEG = [0, -60, 70, -20, 0]     # only used by --plan; the real run starts from wherever you hold the arm

MAX_SPEED_DEG_S, MAX_TORQUE_PCT = 30.0, 50.0     # the command line cannot go above these
HZ = 50.0
LIMIT_MARGIN_DEG = 5.0
PLAN_CLEAR = {"tip": 0.040, "wrist": 0.060}      # planned height above the table [m]
LIVE_CLEAR = {"tip": 0.015, "wrist": 0.030}      # torque goes off below this [m]
BASE_CLEAR = 0.100                               # wrist and tip stay this far from the pan axis [m]
UPPER_ARM_CLEAR = 0.070                          # ... and this far from the upper arm [m]
STALL_ERR_DEG, STALL_TIME_S = 10.0, 0.5
SAT_FRAC, SAT_TIME_S = 0.9, 0.25
MAX_TEMP_C, MIN_VOLT_V = 55, 4.5
HOLD_TIMEOUT_S = 300
SETTLE_S = 1.0
CORRECT_DONE_DEG, CORRECT_TIME_S = 0.3, 15.0     # correct until every joint is this close, or time is up
CORRECT_GAIN, CORRECT_SPEED = 1.0, 5.0           # command shift per second = gain * error, at most 5 deg/s
CORRECT_MAX_DEG = 8.0                            # never shift a command further than this
CORRECT_LOAD_FRAC = 0.75                         # stop pushing harder at this fraction of the torque limit
GRIPPER_CLOSED_DEG = 5.0                         # "closed" = within this of the calibrated end
RETRIES = 2


class Abort(RuntimeError):
    """Something is wrong: switch the torque off."""


# ---------------- planning (no hardware) ----------------
def pan_axis(joints):
    return frames_at(joints, np.zeros(5))["shoulder_pan"][:2, 3]


def ruler_view(joints, p):
    """Base-frame point [m] -> what the ruler shows [mm]: height above the table, forward, sideways (+ left)."""
    x, y = p[:2] - pan_axis(joints)
    return np.array([p[2] - TABLE_Z, x, y]) * 1000


def safe_joints(joints, cal, jmap):
    """Copy of the URDF joints whose limits are the tighter of URDF and calibration, minus a margin."""
    out = {n: dict(j) for n, j in joints.items()}
    for j in ARM:
        half = (cal[j].range_max - cal[j].range_min) / 2 * DEG_PER_TICK
        ends = [jmap[j]["sign"] * (v - jmap[j]["offset_deg"]) for v in (-half, half)]
        out[j]["lower"] = max(joints[j]["lower"], np.radians(min(ends))) + np.radians(LIMIT_MARGIN_DEG)
        out[j]["upper"] = min(joints[j]["upper"], np.radians(max(ends))) - np.radians(LIMIT_MARGIN_DEG)
    return out


def distance_to_segment(p, a, b):
    s = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    return np.linalg.norm(p - (a + s * (b - a)))


def table_problem(F, clear):
    """None if the arm is high enough above the table, else a sentence."""
    for name, frame, need in (("tip", TOOL, clear["tip"]), ("wrist", "wrist_roll", clear["wrist"]),
                              ("wrist", "wrist_flex", clear["wrist"]), ("elbow", "elbow_flex", clear["wrist"])):
        h = F[frame][2, 3] - TABLE_Z
        if h < need:
            return f"{name} only {h * 1000:.0f} mm above the table (needs {need * 1000:.0f})"
    return None


def pose_problem(joints, q):
    """None if the pose q [rad] is fine to be in, else a sentence. joints must carry the safe limits."""
    lo, hi = joint_limits(joints)
    for name, v, a, b in zip(ARM, q, lo, hi):
        if not a - 1e-9 <= v <= b + 1e-9:
            return f"{name} at {np.degrees(v):.0f} deg, outside [{np.degrees(a):.0f}, {np.degrees(b):.0f}]"
    F = frames_at(joints, q)
    if table_problem(F, PLAN_CLEAR):
        return table_problem(F, PLAN_CLEAR)
    axis = pan_axis(joints)
    for name, frame in (("tip", TOOL), ("wrist", "wrist_roll")):
        p = F[frame][:3, 3]
        r = np.linalg.norm(p[:2] - axis)
        if r < BASE_CLEAR:
            return f"{name} only {r * 1000:.0f} mm from the pan axis (needs {BASE_CLEAR * 1000:.0f})"
        r = distance_to_segment(p, F["shoulder_lift"][:3, 3], F["elbow_flex"][:3, 3])
        if r < UPPER_ARM_CLEAR:
            return f"{name} only {r * 1000:.0f} mm from the upper arm (needs {UPPER_ARM_CLEAR * 1000:.0f})"
    return None


def path_problem(joints, q0, q1):
    """Check the straight joint-space path from q0 to q1 at every degree."""
    n = int(np.ceil(np.degrees(np.abs(q1 - q0).max()))) + 1
    for s in (1, *np.linspace(0, 1, n + 1)):          # the end first: the most useful thing to report
        problem = pose_problem(joints, q0 + s * (q1 - q0))
        if problem:
            return problem
    return None


def plan_move(joints, target, q_now):
    """Joint angles that put the tip on target [m], reachable from q_now along a safe path.

    Tries IK from several starting poses (step 7: one start is not always enough) and keeps the solution
    that turns the joints least. Returns (q, None) or (None, reason).
    """
    axis = pan_axis(joints)
    aim = -np.arctan2(target[1] - axis[1], target[0] - axis[0])       # +pan = clockwise from above
    starts = [q_now] + [np.array([aim, *np.radians([lift, elbow, wrist]), q_now[4]])
                        for lift in (-60, -20, 20) for elbow in (0, 40, 80) for wrist in (-40, 0, 40)]
    best, reason = None, "IK did not reach it (out of reach?)"
    for start in starts:
        q, errors = solve_ik(joints, target, start)
        if errors[-1] >= TOL:
            continue
        problem = path_problem(joints, q_now, q)
        if problem:
            reason = f"unsafe path: {problem}"
        elif best is None or np.abs(q - q_now).max() < np.abs(best - q_now).max():
            best = q
    return (best, None) if best is not None else (None, reason)


def move_time(q0, q1, speed):
    """Duration [s] so the fastest joint peaks at speed [deg/s]. A min-jerk move peaks at 1.875 * distance / T."""
    return max(1.0, 1.875 * np.degrees(np.abs(q1 - q0).max()) / speed)


def make_plan(joints, targets, q_start, speed):
    """Plan every target in order. Prints the plan, returns [(label, target [m], q)] of the usable ones.

    A target that comes back later gets the same joint angles again. Otherwise the spread between visits
    would mix repeatability with the model error of two different arm shapes.
    """
    print(f"\n  {'':3} {'target x y z':>16} | {'h':>4} {'f':>4} {'s':>4} | {'pan':>5} {'lift':>5} {'elbow':>5} "
          f"{'wflex':>5} {'wroll':>5} | time")
    plan, q_now, solved = [], q_start, {}
    for label, *xyz in targets:
        target = np.array(xyz, float) / 1000
        q, reason = solved.get(tuple(xyz)), None
        if q is None or path_problem(joints, q_now, q):
            q, reason = plan_move(joints, target, q_now)
        row = f"  {label:3} " + " ".join(f"{v:5.0f}" for v in xyz).rjust(16)
        if q is None:
            print(f"{row} | SKIPPED: {reason}")
            continue
        h, f, side = ruler_view(joints, target)
        print(f"{row} | {h:4.0f} {f:4.0f} {side:4.0f} | " + " ".join(f"{v:5.0f}" for v in np.degrees(q))
              + f" | {move_time(q_now, q, speed):.0f} s")
        plan.append((label, target, q))
        solved.setdefault(tuple(xyz), q)
        q_now = q
    if plan and path_problem(joints, q_now, q_start):
        print("  Note: there is no safe direct path from the last target back to the start pose.")
    print("  (h = height above the table, f = forward and s = sideways from the pan axis, + left, mm; "
          "joint angles in URDF degrees)")
    return plan


# ---------------- the arm ----------------
class Arm:
    def __init__(self, bus, cal, jmap, joints, torque_pct):
        self.bus, self.jmap, self.joints, self.torque_pct = bus, jmap, joints, torque_pct
        self.mid = {j: (cal[j].range_min + cal[j].range_max) / 2 for j in JOINTS}
        self.closed_deg = (cal["gripper"].range_min - self.mid["gripper"]) * DEG_PER_TICK
        self.goal = None                             # last commanded pose [rad], None while limp
        self.power_up_limit = {}
        self.stall_since, self.sat_since = {}, {}
        self.next_health = 0.0

    def read(self, n=1):
        """Measured joint angles [rad, URDF convention] averaged over n readings, and the gripper opening [deg]."""
        acc = []
        for k in range(n):
            if k:
                time.sleep(0.02)
            raw = self.bus.sync_read("Present_Position", normalize=False, num_retry=RETRIES)
            acc.append([(raw[j] - self.mid[j]) * DEG_PER_TICK for j in JOINTS])
        ours = np.mean(acc, axis=0)
        q = [self.jmap[j]["sign"] * (v - self.jmap[j]["offset_deg"]) for j, v in zip(ARM, ours)]
        return np.radians(q), float(ours[5] - self.closed_deg)

    def send(self, q):
        """Command a pose [rad, URDF convention]."""
        ours = {j: v / self.jmap[j]["sign"] + self.jmap[j]["offset_deg"] for j, v in zip(ARM, np.degrees(q))}
        self.bus.sync_write("Goal_Position", {j: int(round(self.mid[j] + v / DEG_PER_TICK))
                                              for j, v in ours.items()}, normalize=False)
        self.goal = np.array(q)

    def hold_here(self):
        """Torque on, with every goal set to the present position first so nothing jumps."""
        limit = int(round(self.torque_pct * 10))
        for j in JOINTS:
            self.power_up_limit[j] = self.bus.read("Max_Torque_Limit", j, normalize=False, num_retry=RETRIES)
        raw = self.bus.sync_read("Present_Position", normalize=False, num_retry=RETRIES)
        for j in JOINTS:
            self.bus.write("Torque_Limit", j, limit, normalize=False, num_retry=RETRIES)
            self.bus.write("Goal_Position", j, int(raw[j]), normalize=False, num_retry=RETRIES)
        self.goal = np.radians([self.jmap[j]["sign"] * ((raw[j] - self.mid[j]) * DEG_PER_TICK
                                                        - self.jmap[j]["offset_deg"]) for j in ARM])
        self.bus.enable_torque(JOINTS, num_retry=RETRIES)
        for j in JOINTS:                             # again, in case enabling reset it
            self.bus.write("Torque_Limit", j, limit, normalize=False, num_retry=RETRIES)
            if self.bus.read("Torque_Limit", j, normalize=False, num_retry=RETRIES) != limit:
                raise Abort(f"{j} did not accept the torque limit")

    def check(self):
        """One round of safety checks. Raises Abort. Returns (measured q [rad], loads [%])."""
        q, _ = self.read()
        loads = self.bus.sync_read("Present_Load", normalize=False, num_retry=RETRIES)
        loads = {j: loads[j] / 10 for j in JOINTS}
        now = time.perf_counter()
        err = dict(zip(ARM, np.degrees(self.goal - q)))
        for j in JOINTS:
            for bad, since, limit, what in (
                    (abs(err.get(j, 0)) > STALL_ERR_DEG, self.stall_since, STALL_TIME_S, "is not following"),
                    (abs(loads[j]) >= SAT_FRAC * self.torque_pct, self.sat_since, SAT_TIME_S, "is at its torque limit")):
                if not bad:
                    since.pop(j, None)
                elif now - since.setdefault(j, now) > limit:
                    raise Abort(f"{j} {what} (error {err.get(j, 0):.1f} deg, load {loads[j]:.0f} %)")
        problem = table_problem(frames_at(self.joints, q), LIVE_CLEAR)
        if problem:
            raise Abort(problem)
        if now >= self.next_health:
            self.next_health = now + 0.5
            self.health()
        return q, loads

    def health(self):
        temps = self.bus.sync_read("Present_Temperature", normalize=False, num_retry=RETRIES)
        volts = self.bus.sync_read("Present_Voltage", normalize=False, num_retry=RETRIES)
        hot, low = max(temps, key=temps.get), min(volts, key=volts.get)
        if temps[hot] > MAX_TEMP_C:
            raise Abort(f"{hot} is at {temps[hot]} C")
        if volts[low] / 10 < MIN_VOLT_V:
            raise Abort(f"{low} only gets {volts[low] / 10:.1f} V")
        return temps[hot], volts[low] / 10

    def move(self, q1, speed):
        """Min-jerk move from the last commanded pose to q1, then a moment to settle."""
        q0, T, dt = self.goal, move_time(self.goal, q1, speed), 1 / HZ
        t, last = 0.0, time.perf_counter()
        while t < T + SETTLE_S:
            s = min(t / T, 1.0)
            self.send(q0 + (10 * s**3 - 15 * s**4 + 6 * s**5) * (q1 - q0))
            self.check()
            time.sleep(max(0.0, last + dt - time.perf_counter()))
            now = time.perf_counter()
            t += min(now - last, 2 * dt)             # after a hiccup, carry on slowly instead of jumping ahead
            last = now

    def correct(self, q_goal):
        """Shift the command until the encoders read q_goal. Returns the largest joint error left [deg].

        This is a slow integral controller on top of the servos' own proportional one. A joint gets no extra
        push once its load is high, so a blocked or overloaded joint is left alone instead of forced.
        """
        lo, hi = joint_limits(self.joints)
        reach, spare = np.radians(CORRECT_MAX_DEG), np.radians(LIMIT_MARGIN_DEG - 1)
        dt, t, calm, last = 1 / HZ, 0.0, 0.0, time.perf_counter()
        while True:
            q, loads = self.check()
            err = q_goal - q
            left = float(np.degrees(np.abs(err).max()))
            calm = calm + dt if left < CORRECT_DONE_DEG else 0.0
            if calm > 0.5 or t > CORRECT_TIME_S:
                return left
            step = np.clip(CORRECT_GAIN * err, -np.radians(CORRECT_SPEED), np.radians(CORRECT_SPEED)) * dt
            step[np.abs(err) < np.radians(0.2)] = 0.0             # good enough: leave it at rest
            heavy = np.array([abs(loads[j]) >= CORRECT_LOAD_FRAC * self.torque_pct for j in ARM])
            step[heavy & (step * (self.goal - q) > 0)] = 0.0
            shifted = np.clip(self.goal + step, q_goal - reach, q_goal + reach)
            self.send(np.clip(shifted, lo - spare, hi + spare))
            time.sleep(max(0.0, last + dt - time.perf_counter()))
            now = time.perf_counter()
            t, last = t + now - last, now

    def ask(self, text):
        """Show text and wait for a typed line, running the safety checks all the while."""
        while stdin_line(0) is not None:             # ignore an Enter pressed before the question was asked
            pass
        print(text, end="", flush=True)
        t0, warned = time.perf_counter(), False
        while True:
            line = stdin_line(0.05)
            self.check()
            if line is not None:
                return line.strip().lower()
            waited = time.perf_counter() - t0
            if waited > HOLD_TIMEOUT_S:
                raise Abort(f"no answer for {HOLD_TIMEOUT_S} s")
            if waited > HOLD_TIMEOUT_S - 60 and not warned:
                warned = True
                print("\n  !! The arm goes limp in 60 s if you don't answer: ", end="", flush=True)

    def release(self):
        """Torque off, then put the normal torque limits back so teleop works without a power cycle."""
        try:
            self.bus.disable_torque(JOINTS, num_retry=3)
        except Exception as e:
            print(f"!! could not switch the torque off: {e}  -> UNPLUG THE FOLLOWER'S POWER")
            return
        self.goal = None
        for j, limit in self.power_up_limit.items():
            try:
                self.bus.write("Torque_Limit", j, limit, normalize=False, num_retry=RETRIES)
            except Exception as e:
                print(f"!! could not restore Torque_Limit on {j}: {e} (power-cycle before teleop)")
        print("Torque off.")


def side_text(s):
    return "0" if round(s) == 0 else f"{s:+.0f}"


def ask_measurement(arm, expect):
    """Returns the ruler reading [h, f, s] in mm, None to skip, or 'q'."""
    hint = f"{expect[0]:.0f} {expect[1]:.0f} {side_text(expect[2])}"
    while True:
        text = arm.ask(f"  Measure the tip, type  height forward sideways  (+ left, - right; expect about {hint}).\n"
                       "  Enter = skip, q = finish: ")
        if text in ("", "q"):
            return text or None
        try:
            got = np.array([float(v) for v in text.replace(",", " ").split()])
            if got.shape != (3,) or not np.all(np.isfinite(got)):
                raise ValueError
        except ValueError:
            print(f"  Three numbers please, for example: {hint}")
            continue
        if np.abs(got - expect).max() > 40 and arm.ask(
                f"  {got[0]:.0f} {got[1]:.0f} {side_text(got[2])} is far from {hint}. Is it right? (y/n): ") != "y":
            continue
        return got


def wait_for_start_pose(arm):
    """Limp arm, live readout. Returns the start pose [rad] once you press Enter in a safe one, None on q."""
    print("The arm is LIMP. By hand: close the gripper, then hold the arm so the gripper is in front of the base,\n"
          "about 200 mm above the table. Press Enter while holding it still (q + Enter = quit).\n")
    while True:
        q, opening = arm.read()
        h, f, side = ruler_view(arm.joints, tool_position(arm.joints, q))
        problem = pose_problem(arm.joints, q)
        if not problem and opening > GRIPPER_CLOSED_DEG:
            problem = f"gripper is {opening:.0f} deg open, close it"
        sys.stdout.write(f"\r  tip h {h:4.0f} f {f:4.0f} s {side:4.0f} mm  {problem or 'OK, press Enter':<60}")
        sys.stdout.flush()
        line = stdin_line(0.1)
        if line is None:
            continue
        print()
        if line.strip().lower() == "q":
            return None
        if not problem:
            return q


def run(args, joints_urdf, jmap, targets):
    from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus

    cal = load_calibration("follower")
    joints = safe_joints(joints_urdf, cal, jmap)
    motors = {j: Motor(i + 1, "sts3215", MotorNormMode.DEGREES) for i, j in enumerate(JOINTS)}
    bus = SerialMotorsBus(port=find_port("follower"), motors=motors, calibration=cal)
    arm = Arm(bus, cal, jmap, joints, args.torque)
    rows = []
    try:
        bus.connect()
    except (RuntimeError, ConnectionError) as e:
        sys.exit(f"The motors do not answer. Is the follower's 7.4 V supply on, and every cable pushed in?\n\n{e}")
    try:
        bus.disable_torque()
        temp, volt = arm.health()
        print(f"Connected. Hottest motor {temp} C, lowest voltage {volt:.1f} V.")
        while True:
            q_start = wait_for_start_pose(arm)
            if q_start is None:
                return rows
            if args.dry_run:
                make_plan(joints, targets, q_start, args.speed)
                print("\nDry run: the torque was never switched on.")
                return rows
            arm.hold_here()                          # hold first, so you can let go and read the plan
            if np.degrees(np.abs(arm.goal - q_start).max()) < 5 and not pose_problem(joints, arm.goal):
                break
            print("The arm moved while I was taking over, let's try again. Support it.")
            arm.release()
        q_start = arm.goal
        print(f"HOLDING (torque limit {args.torque:.0f} %). You can let go slowly. Ctrl+C = torque off, the arm drops.")
        plan = make_plan(joints, targets, q_start, args.speed)

        here = q_start                               # the pose we are at, without any correction on top
        for n, (label, target, q_goal) in enumerate(plan, 1):
            problem = path_problem(joints, here, q_goal)              # again: an earlier target may be skipped
            if problem:
                print(f"\nTarget {label}: skipped, {problem}")
                continue
            if arm.ask(f"\n[{n}/{len(plan)}] Target {label}: hands and ruler away, then Enter to move "
                       "(q = finish): ") == "q":
                break
            arm.move(q_goal, args.speed)
            here = q_goal
            q_arrive, _ = arm.read(10)
            arrive, goal_view = tool_position(joints, q_arrive), ruler_view(joints, target)
            off = np.degrees(q_arrive - q_goal)
            worst = int(np.abs(off).argmax())
            print(f"  Arrived. By its own encoders the tip is {np.linalg.norm(arrive - target) * 1000:.1f} mm from the "
                  f"target (largest joint error: {ARM[worst]} {off[worst]:+.1f} deg).")
            if not args.no_correct:
                left = arm.correct(q_goal)
                q, _ = arm.read(10)
                print(f"  Corrected: now {np.linalg.norm(tool_position(joints, q) - target) * 1000:.1f} mm"
                      + ("." if left < CORRECT_DONE_DEG else f" (a joint is still {left:.1f} deg off)."))
            q, _ = arm.read(10)
            got = ask_measurement(arm, ruler_view(joints, tool_position(joints, q)))
            if isinstance(got, str):
                break
            if got is None:
                continue
            _, loads = arm.check()
            q, _ = arm.read(25)                      # the angles at the moment you measured
            row = dict(label=label)
            for name, v in (("target", goal_view), ("arrive", ruler_view(joints, arrive)),
                            ("fk", ruler_view(joints, tool_position(joints, q))), ("ruler", got)):
                row |= {f"{name}_{k}_mm": x for k, x in zip("hfs", v)}
            for name, v in (("goal", q_goal), ("arrive", q_arrive), ("meas", q)):
                row |= {f"{j}_{name}_deg": x for j, x in zip(ARM, np.degrees(v))}
            row |= {f"{j}_load_pct": loads[j] for j in ARM}
            rows.append(row)
            print("  Saved. Ruler - target: " + ", ".join(
                f"{k} {v:+.0f}" for k, v in zip(("height", "forward", "sideways"), got - goal_view)) + " mm")

        if not path_problem(joints, here, q_start):
            arm.ask("\nDone. Hands and ruler away, then Enter to move back to the start pose: ")
            arm.move(q_start, args.speed)
        arm.ask("Hold the arm with your hand, then Enter to switch the torque off: ")
    except KeyboardInterrupt:
        print("\nCtrl+C.")
    except Abort as e:
        print(f"\n!! STOPPED: {e}.")
    except ConnectionError as e:
        print(f"\n!! STOPPED: lost contact with the motors ({e}).")
    finally:
        save(rows)
        arm.release()
        try:
            bus.disconnect(disable_torque=True)
        except Exception as e:
            print(f"!! could not close the connection cleanly: {e}")
    return rows


# ---------------- results ----------------
def save(rows):
    if not rows:
        return
    path = HERE / "logs" / f"step7b_{datetime.now():%Y%m%d_%H%M%S}.csv"
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows({k: v if isinstance(v, str) else f"{v:.3f}" for k, v in r.items()} for r in rows)
    print(f"Log: {path}")


def load(path):
    with open(path, newline="") as f:
        return [{k: v if k == "label" else float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def visit_names(rows):
    """A, B, C, A ... -> A1, B, C, A2 ..."""
    labels, seen, names = [r["label"] for r in rows], {}, []
    for label in labels:
        seen[label] = seen.get(label, 0) + 1
        names.append(f"{label}{seen[label]}" if labels.count(label) > 1 else label)
    return names


def analyse(rows, figure=None):
    """Split the error of every measured target into its parts. All vectors are (height, forward, sideways) in mm."""
    if not rows:
        print("\nNo measurements to analyse.")
        return
    if "ruler_f_mm" not in rows[0]:
        sys.exit("This log is from the first version of the script (height and distance only), it cannot be analysed here.")
    target, arrive, fk, ruler = (np.array([[r[f"{name}_{k}_mm"] for k in "hfs"] for r in rows])
                                 for name in ("target", "arrive", "fk", "ruler"))
    parts = {"on arrival": arrive - target, "servo": fk - target, "model": ruler - fk, "total": ruler - target}
    size = {name: np.linalg.norm(e, axis=1) for name, e in parts.items()}
    names = visit_names(rows)
    print(f"\n  {'':3} {'arrival':>8} {'servo':>6} | {'model: h':>9} {'f':>6} {'s':>6} | "
          f"{'total: h':>9} {'f':>6} {'s':>6} {'size':>6}   [mm]")
    for i, name in enumerate(names):
        m, t = parts["model"][i], parts["total"][i]
        print(f"  {name:3} {size['on arrival'][i]:8.1f} {size['servo'][i]:6.1f} | {m[0]:+9.1f} {m[1]:+6.1f} {m[2]:+6.1f} | "
              f"{t[0]:+9.1f} {t[1]:+6.1f} {t[2]:+6.1f} {size['total'][i]:6.1f}")
    print()
    for name, e in parts.items():
        print(f"  {name:10} mean {size[name].mean():5.1f} mm, largest {size[name].max():5.1f} mm, average offset "
              f"h {e[:, 0].mean():+.1f}, f {e[:, 1].mean():+.1f}, s {e[:, 2].mean():+.1f}")
    for label in dict.fromkeys(r["label"] for r in rows):
        same = np.array([r["label"] == label for r in rows])
        if same.sum() > 1:
            print(f"  repeatability: {same.sum()} visits to {label} spread over h, f, s = "
                  + ", ".join(f"{v:.1f}" for v in np.ptp(ruler[same], axis=0)) + " mm by ruler (good to about 2 mm), "
                  + ", ".join(f"{v:.1f}" for v in np.ptp(fk[same], axis=0)) + " mm by encoder")
    if figure:
        plot(names, size, parts, figure)


def plot(names, size, parts, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, blue, orange = "#191919", "#666666", "#257de0", "#f47230"
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9, 4.8))
    x = np.arange(len(names))
    ax.vlines(x, size["servo"], size["on arrival"], color="#bbbbbb", lw=2, zorder=1)
    ax.plot(x, size["on arrival"], "o", ms=8, mfc="white", mec=blue, mew=1.8, label="on arrival")
    ax.plot(x, size["servo"], "o", ms=8, color=blue, mec="white", label="after self-correction")
    ax.set_xticks(x, names)
    ax.set(xlabel="target", ylabel="distance from the target [mm]", title="Servo error, from the encoders")
    ax.set_ylim(0, 1.12 * max(5, size["on arrival"].max(), size["servo"].max()))

    for name, color, marker in (("servo", blue, "o"), ("model", orange, "s"), ("total", ink, "D")):
        bx.plot(parts[name][:, 1], parts[name][:, 0], marker, ms=7, color=color, mec="white", label=f"{name} error")
    bx.axhline(0, color=muted, lw=0.8, zorder=1)
    bx.axvline(0, color=muted, lw=0.8, zorder=1)
    reach = 1.15 * max(5, max(np.abs(parts[k][:, :2]).max() for k in ("servo", "model", "total")))
    bx.set(xlabel="forward error [mm]", ylabel="height error [mm]", title="Where the final error comes from",
           xlim=(-reach, reach), ylim=(-reach, reach))
    bx.set_aspect("equal")
    for a in (ax, bx):
        a.grid(color="#e4e4e4", lw=0.7)
        a.set_axisbelow(True)
        a.spines[["top", "right"]].set_visible(False)
        a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=8, frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    print(f"Saved {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true", help="plan only, no arm needed")
    ap.add_argument("--dry-run", action="store_true", help="read the real pose and plan, torque stays off")
    ap.add_argument("--target", type=float, nargs=3, action="append", metavar=("X", "Y", "Z"),
                    help="your own target in the base frame [mm]; repeat the option for more")
    ap.add_argument("--speed", type=float, default=15.0, help="peak joint speed [deg/s], max 30")
    ap.add_argument("--torque", type=float, default=40.0, help="Torque_Limit [%%], max 50")
    ap.add_argument("--no-correct", action="store_true", help="skip the self-correction after each move")
    ap.add_argument("--analyse", type=Path, metavar="LOG", help="results from an earlier log")
    args = ap.parse_args()
    if not 1 <= args.speed <= MAX_SPEED_DEG_S:
        sys.exit(f"--speed must be 1..{MAX_SPEED_DEG_S:.0f}")
    if not 5 <= args.torque <= MAX_TORQUE_PCT:
        sys.exit(f"--torque must be 5..{MAX_TORQUE_PCT:.0f}")
    if args.analyse:
        analyse(load(args.analyse), FIGURE)
        return

    joints, _ = load_urdf()
    jmap = json.loads((HERE / "urdf" / "joint_map.json").read_text())["joints"]
    targets = [(f"T{i}", *t) for i, t in enumerate(args.target, 1)] if args.target else TARGETS
    if args.plan:
        joints = safe_joints(joints, load_calibration("follower"), jmap)
        print(f"Planning from a made-up start pose {READY_DEG} deg:")
        make_plan(joints, targets, np.radians(READY_DEG), args.speed)
        return
    rows = run(args, joints, jmap, targets)
    if not args.dry_run:
        analyse(rows, None if args.target else FIGURE)     # your own targets do not replace the paper figure


if __name__ == "__main__":
    main()
