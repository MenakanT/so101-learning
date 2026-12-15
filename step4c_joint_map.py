"""
Step 4c — Map our joint angles to the URDF's:   q_urdf = s * (q_ours - o)

READ-ONLY: torque is switched OFF at the start and no goal is ever written. The arm is limp,
so support it by hand the whole time.

  q_ours = degrees from the middle of the calibrated range (step 1 convention), all 6 joints
  o      = our reading when the joint is at the URDF zero (the "L" pose of step 4b)
  s      = +1 if our reading increases when the joint moves in the URDF + direction, else -1

Procedure (the script walks you through it, Enter captures a 0.5 s average):
  1. Hold the arm in the URDF zero pose -> offsets o
  2. From there, move ONE joint at a time ~20 deg in its URDF + direction -> signs s
Writes urdf/joint_map.json and logs/step4c_<time>.csv (every capture).

Usage (conda activate lerobot first):  python step4c_joint_map.py
"""
import csv, json, select, sys, time
from datetime import datetime
from pathlib import Path

import draccus
import numpy as np
from lerobot.motors import Motor, MotorCalibration, MotorNormMode, SerialMotorsBus

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
PORT = "/dev/so101_follower"
CAL_PATH = Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower/junior.json"
DEG_PER_TICK = 360.0 / 4095
HERE = Path(__file__).parent
SHORT = dict(shoulder_pan="pan", shoulder_lift="lift", elbow_flex="elb", wrist_flex="wfl",
             wrist_roll="wrl", gripper="grp")   # short names keep the live line < 70 chars (no wrapping)
MIN_MOVE_DEG = 5.0   # a sign test needs at least this much motion to count

ZERO_POSE = """URDF zero pose ("L"):
  - shoulder_pan: arm pointing straight forward (middle of its swing)
  - shoulder_lift: upper arm VERTICAL
  - elbow_flex: forearm HORIZONTAL, pointing forward (90 deg bend)
  - wrist_flex: gripper in line with the forearm (straight, horizontal)
  - wrist_roll: leave it where it is (its zero is hard to see; we only trust its SIGN)
  - gripper: CLOSED"""

PLUS = {
    "shoulder_pan": "turn the arm CLOCKWISE seen from above",
    "shoulder_lift": "tip the upper arm FORWARD",
    "elbow_flex": "tip the forearm DOWN",
    "wrist_flex": "tip the gripper DOWN",
    "wrist_roll": "turn the gripper COUNTER-clockwise seen from behind the base, looking at the gripper",
    "gripper": "OPEN the gripper",
}


def to_deg(raw, cal):
    return {j: (raw[j] - (cal[j].range_min + cal[j].range_max) / 2) * DEG_PER_TICK for j in JOINTS}


def live_until_enter(bus, cal, focus=None):
    """Show live angles (torque off) until Enter, then return a 0.5 s average."""
    while True:
        q = to_deg(bus.sync_read("Present_Position", normalize=False), cal)
        line = " ".join((f"[{SHORT[j]}{q[j]:6.1f}]" if j == focus else f"{SHORT[j]}{q[j]:6.1f}") for j in JOINTS)
        sys.stdout.write("\r" + line + "   ")
        sys.stdout.flush()
        if select.select([sys.stdin], [], [], 0.1)[0]:
            sys.stdin.readline()
            break
    samples = []
    t_end = time.perf_counter() + 0.5
    while time.perf_counter() < t_end:
        samples.append(to_deg(bus.sync_read("Present_Position", normalize=False), cal))
        time.sleep(0.02)
    avg = {j: float(np.mean([s[j] for s in samples])) for j in JOINTS}
    spread = max(np.ptp([s[j] for s in samples]) for j in JOINTS)
    print(f"\n  captured ({len(samples)} samples, max spread {spread:.2f} deg"
          f"{' - arm was moving, consider redoing' if spread > 1.0 else ''})")
    return avg


def main():
    with open(CAL_PATH) as f:
        cal = draccus.load(dict[str, MotorCalibration], f)
    motors = {j: Motor(i + 1, "sts3215", MotorNormMode.DEGREES) for i, j in enumerate(JOINTS)}
    bus = SerialMotorsBus(port=PORT, motors=motors, calibration=cal)

    log_path = HERE / "logs" / f"step4c_{datetime.now():%Y%m%d_%H%M%S}.csv"
    log_path.parent.mkdir(exist_ok=True)
    rows = []

    bus.connect()
    try:
        bus.disable_torque()   # limp: nothing in this script ever drives a motor
        print("Torque OFF on all joints. Support the arm by hand. Ctrl+C to quit.\n")

        print(ZERO_POSE)
        print("\nHold that pose, then press Enter:")
        zero = live_until_enter(bus, cal)
        rows.append(dict(capture="zero_pose", **zero))

        signs, deltas = {}, {}
        for j in JOINTS:
            print(f"\n{j}: from the zero pose, {PLUS[j]} by ~20 deg (others still). Press Enter:")
            moved = live_until_enter(bus, cal, focus=j)
            rows.append(dict(capture=f"plus_{j}", **moved))
            d = moved[j] - zero[j]
            deltas[j] = d
            others = max(abs(moved[k] - zero[k]) for k in JOINTS if k != j)
            if abs(d) < MIN_MOVE_DEG:
                print(f"  !! {j} only moved {d:+.1f} deg: sign unknown (redo with a bigger move)")
                signs[j] = None
            else:
                signs[j] = 1 if d > 0 else -1
                print(f"  our reading changed {d:+.1f} deg  ->  s = {signs[j]:+d}"
                      f"{f'   (note: another joint moved {others:.1f} deg)' if others > 5 else ''}")
            print("  Now put it back to the zero pose.")
    except KeyboardInterrupt:
        print("\nStopped.")
        return
    finally:
        bus.disconnect(disable_torque=True)
        if rows:
            with open(log_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["capture"] + JOINTS)
                w.writeheader()
                for r in rows:
                    w.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in r.items()})
            print(f"Log: {log_path}")

    # Result table
    print(f"\n{'joint':14} {'o = reading at zero':>20} {'+move changed ours by':>22} {'s':>4}   q_urdf =")
    joint_map = {}
    for j in JOINTS:
        s = signs[j]
        o = zero[j]
        formula = f"{'+' if s == 1 else '-' if s == -1 else '?'}(q_ours {'-' if o >= 0 else '+'} {abs(o):.1f})"
        print(f"{j:14} {o:20.1f} {deltas[j]:+22.1f} {str(s if s is not None else '?'):>4}   {formula}")
        joint_map[j] = dict(sign=s, offset_deg=round(o, 2),
                            note="offset not trusted (zero not visible)" if j == "wrist_roll" else "")
    out = HERE / "urdf" / "joint_map.json"
    out.write_text(json.dumps(dict(model="q_urdf_deg = sign * (q_ours_deg - offset_deg)",
                                   q_ours="deg from middle of calibrated range (junior.json)",
                                   date=f"{datetime.now():%Y-%m-%d}", joints=joint_map), indent=2))
    print(f"\nSaved {out}")
    print("Hypothesis check: if the URDF zero = our mid-range, every offset is within a few degrees of 0.")


if __name__ == "__main__":
    main()
