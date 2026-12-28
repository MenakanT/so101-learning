"""
Rebuild an arm's calibration file from the values stored inside its motors.

Calibrating writes three numbers per joint into the motor's EEPROM (they survive power-off):
Homing_Offset, Min_Position_Limit, Max_Position_Limit. The JSON file on the computer is a copy of
them, so if that computer is gone the file can be read back.

READ-ONLY for the motors: no register is written, not even torque.

Check: our step 1 logs hold both ticks and degrees, and  deg = (ticks - mid) * 360/4095,  so
  mid = ticks - deg * 4095/360 = (range_min + range_max) / 2
is known from before. The values read back must give the same mid for every joint, otherwise the arm
was recalibrated since (or it is the other arm) and nothing is saved.
The logs can NOT confirm Homing_Offset, so check one known pose with step 1 afterwards.

Usage:
  python scripts/recover_calibration.py --arm follower
  python scripts/recover_calibration.py --arm leader
Saves to LeRobot's calibration folder and to calibration/ in this repo (commit that one).
"""
import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from so101_common import ARMS, JOINTS, REPO, find_port

# Last step 1 logs made with the calibration we want back.
LOGS = {"follower": "step1_follower_20261207_222801.csv", "leader": "step1_leader_20261207_222450.csv"}
TOL_TICKS = 2.0


def mids_from_log(arm):
    """Midpoint of each joint's calibrated range [ticks], recovered from a step 1 log."""
    with open(REPO / "logs" / LOGS[arm]) as f:
        rows = list(csv.DictReader(f))
    mids = {}
    for j in JOINTS:
        ticks = np.array([float(r[f"{j}_ticks"]) for r in rows])
        val = np.array([float(r[f"{j}_val"]) for r in rows])
        if j == "gripper":      # logged in % open, a line in ticks: evaluate it at 50 %
            slope, icept = np.polyfit(ticks, val, 1)
            mids[j] = (50 - icept) / slope
        else:
            mids[j] = float(np.mean(ticks - val * 4095 / 360))
    return mids


def read_motors(bus, tries=5):
    """Read until two reads in a row agree, so a corrupted packet can't end up in the file."""
    last = None
    for _ in range(tries):
        try:
            cal = bus.read_calibration()
        except ConnectionError as e:
            print(f"  read failed, retrying ({e})")
            continue
        if cal == last:
            return cal
        last = cal
    sys.exit("Could not get two matching reads. Check the USB cable and the motor power, then retry.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--force", action="store_true",
                    help="save even if the check fails, or over a different existing file")
    args = ap.parse_args()

    port = find_port(args.arm)
    print(f"Reading the {args.arm} on {port} (read-only) ...")
    motors = {j: Motor(i + 1, "sts3215", MotorNormMode.DEGREES) for i, j in enumerate(JOINTS)}
    bus = SerialMotorsBus(port=port, motors=motors)
    bus.connect()
    try:
        cal = read_motors(bus)
    finally:
        bus.disconnect(disable_torque=False)     # disabling torque would be a write

    expected = mids_from_log(args.arm)
    bad = []
    print(f"\n{'joint':14} {'homing':>7} {'min':>5} {'max':>5} {'mid':>7} {'mid (log)':>10}")
    for j in JOINTS:
        c = cal[j]
        mid = (c.range_min + c.range_max) / 2
        ok = abs(mid - expected[j]) <= TOL_TICKS
        if not ok:
            bad.append(j)
        print(f"{j:14} {c.homing_offset:7d} {c.range_min:5d} {c.range_max:5d} {mid:7.1f} {expected[j]:10.1f}"
              f"  {'ok' if ok else '<-- DIFFERENT'}")
    if all(c.homing_offset == 0 for c in cal.values()):
        bad.append("homing offsets (all 0, as if never calibrated)")

    if bad:
        print(f"\nDoes not match the old calibration: {', '.join(bad)}.")
        if not args.force:
            sys.exit("Nothing saved. Don't recalibrate yet: find out why the table differs first.")
    else:
        print("\nEvery midpoint matches the logs: this is the old calibration.")

    text = json.dumps({j: asdict(c) for j, c in cal.items()}, indent=4)
    for path in (ARMS[args.arm]["cal"], ARMS[args.arm]["backup"]):
        if path.exists() and json.loads(path.read_text()) != json.loads(text) and not args.force:
            print(f"NOT saved, a different file is already there: {path}  (--force overwrites it)")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
