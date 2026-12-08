"""
Step 1 — Read joint states (read-only, torque OFF, nothing moves).

What this script does
---------------------
1. Loads your calibration file (junior.json or alfred.json).
2. Opens the serial bus and turns torque OFF so you can move the arm by hand.
3. Prints a one-time health check: voltage + temperature of every motor.
4. Loops at a fixed rate: reads raw encoder ticks, converts them to joint
   angles YOURSELF (no library magic), prints them, and logs to CSV.
5. Ctrl+C -> stops, disconnects with torque disabled.

Run:
    conda activate lerobot
    python step1_read_joints.py --arm follower       # junior on /dev/so101_follower
    python step1_read_joints.py --arm leader         # alfred on /dev/so101_leader
"""

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import draccus
import numpy as np
from lerobot.motors import Motor, MotorCalibration, MotorNormMode, SerialMotorsBus

# ---------------------------------------------------------------- constants
# The STS3215 has a 12-bit magnetic encoder: 2^12 = 4096 ticks per revolution.
TICKS_PER_REV = 4096
DEG_PER_TICK = 360.0 / (TICKS_PER_REV - 1)  # LeRobot uses 4095 as "full scale"; ~0.088 deg/tick

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

CAL_DIR = Path.home() / ".cache/huggingface/lerobot/calibration"
ARMS = {
    "follower": {"port": "/dev/so101_follower", "cal": CAL_DIR / "robots/so_follower/junior.json"},
    "leader": {"port": "/dev/so101_leader", "cal": CAL_DIR / "teleoperators/so_leader/alfred.json"},
}


def ticks_to_joint_values(raw: dict[str, int], cal: dict[str, MotorCalibration]) -> dict[str, float]:
    """Convert raw encoder ticks to physical units.

    Body joints -> degrees, with 0 deg at the MIDDLE of the calibrated range:
        q_deg = (ticks - mid) * 360 / 4095,   mid = (range_min + range_max) / 2

    Gripper -> percent open, 0 = range_min (closed), 100 = range_max (open):
        g_pct = (ticks - range_min) / (range_max - range_min) * 100

    Note: the servo firmware has ALREADY subtracted the homing offset before it
    reports Present_Position, so `ticks` here is already "calibrated ticks".
    """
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
    ap.add_argument("--port", help="override the serial port")
    ap.add_argument("--hz", type=float, default=20.0, help="loop rate")
    args = ap.parse_args()

    port = args.port or ARMS[args.arm]["port"]
    with open(ARMS[args.arm]["cal"]) as f:
        cal = draccus.load(dict[str, MotorCalibration], f)

    # Motor IDs 1..6 are the IDs you set with lerobot-setup-motors.
    motors = {
        j: Motor(i + 1, "sts3215", MotorNormMode.RANGE_0_100 if j == "gripper" else MotorNormMode.DEGREES)
        for i, j in enumerate(JOINTS)
    }
    bus = SerialMotorsBus(port=port, motors=motors, calibration=cal)

    log_dir = Path(__file__).parent / "logs"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"step1_{args.arm}_{datetime.now():%Y%m%d_%H%M%S}.csv"

    print(f"Connecting to {args.arm} on {port} ...")
    bus.connect()
    try:
        # SAFETY: torque off = the motors are limp. Support the arm when this runs,
        # because the follower will drop under gravity if it was holding a pose.
        bus.disable_torque()
        print("Torque OFF — you can move the arm by hand.\n")

        # ---- one-time health check (raw register values)
        volts = bus.sync_read("Present_Voltage", normalize=False)  # units of 0.1 V
        temps = bus.sync_read("Present_Temperature", normalize=False)  # deg C
        print(f"{'joint':14} {'volt':>6} {'temp':>5}")
        for j in JOINTS:
            print(f"{j:14} {volts[j] / 10:5.1f}V {temps[j]:4d}C")

        # ---- sanity check: our formula vs LeRobot's own normalization
        raw = bus.sync_read("Present_Position", normalize=False)
        ours = ticks_to_joint_values(raw, cal)
        theirs = bus.sync_read("Present_Position")  # normalize=True
        err = max(abs(ours[j] - theirs[j]) for j in JOINTS if j != "gripper")
        print(f"\nOur conversion vs LeRobot's: max difference {err:.3f} deg (should be ~0)\n")

        # ---- main loop
        period = 1.0 / args.hz
        header = ["t_s"] + [f"{j}_ticks" for j in JOINTS] + [f"{j}_val" for j in JOINTS]
        with open(log_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            print("Logging to", log_path, "\nCtrl+C to stop.\n")
            print("  ".join(f"{j[:10]:>10}" for j in JOINTS) + "   (deg; gripper in % open)")

            t0 = time.perf_counter()
            next_tick = t0
            while True:
                raw = bus.sync_read("Present_Position", normalize=False)
                t = time.perf_counter() - t0
                q = ticks_to_joint_values(raw, cal)

                w.writerow([f"{t:.4f}"] + [raw[j] for j in JOINTS] + [f"{q[j]:.3f}" for j in JOINTS])
                print("\r" + "  ".join(f"{q[j]:10.1f}" for j in JOINTS), end="", flush=True)

                # fixed-rate loop: sleep until the next slot (don't drift)
                next_tick += period
                time.sleep(max(0.0, next_tick - time.perf_counter()))

    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        bus.disconnect(disable_torque=True)
        print("Disconnected, torque disabled.")
        if log_path.exists():
            data = np.loadtxt(log_path, delimiter=",", skiprows=1, ndmin=2)
            if len(data) > 1:
                dt = np.diff(data[:, 0])
                print(f"Logged {len(data)} samples, actual rate {1 / dt.mean():.1f} Hz "
                      f"(jitter std {dt.std() * 1e3:.1f} ms)")


if __name__ == "__main__":
    main()
