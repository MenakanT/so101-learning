"""
Swap the motor IDs of the LEADER's wrist_flex and wrist_roll (4 <-> 5).

Why: teleop maps leader motor ID n -> follower motor ID n. On the leader, the
motor physically at the wrist flex joint answers as ID 5 and the roll motor as
ID 4, so the joints are crossed. The ID lives in each motor's EEPROM, so we
rewrite it over USB - no disassembly.

Two motors can't share an ID on one bus, so it's a 3-step swap through a free
temporary ID, exactly like swapping two variables:
    4 -> 10,   5 -> 4,   10 -> 5

Safety: the leader is passive. Torque stays OFF the whole time, nothing moves.

Before writing, the script checks:
  - the port really is the leader board (by USB serial number),
  - exactly IDs 1..6 answer and the temp ID is free,
  - when you tilt the wrist up/down, ID 5 moves more than ID 4 (i.e. it is
    actually crossed - so running it twice can't un-fix it).
After writing, it re-runs the same motion test to confirm ID 4 is now the flex.

Run:
    conda activate lerobot
    python scripts/fix_leader_wrist_ids.py
Then recalibrate the leader (the old calibration matched names to the wrong motors).
"""

import os
import sys
import time

from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus

PORT = "/dev/so101_leader"
LEADER_SERIAL = "5B79017714"
TEMP_ID = 10
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def motion_test(bus: SerialMotorsBus, seconds: float = 5.0) -> dict[int, int]:
    """Ask the user to tilt the wrist up/down; return how far (ticks) IDs 4 and 5 moved."""
    input(f"\nGet ready to TILT THE WRIST UP AND DOWN (flex, not rotate) for {seconds:.0f} s. "
          "Press ENTER to start...")
    lo, hi = {4: 10**9, 5: 10**9}, {4: -1, 5: -1}
    t_end = time.time() + seconds
    while time.time() < t_end:
        raw = bus.sync_read("Present_Position", ["wrist_flex", "wrist_roll"], normalize=False)
        for name, id_ in (("wrist_flex", 4), ("wrist_roll", 5)):
            lo[id_], hi[id_] = min(lo[id_], raw[name]), max(hi[id_], raw[name])
        time.sleep(0.02)
    moved = {i: hi[i] - lo[i] for i in (4, 5)}
    print(f"  movement: ID 4 = {moved[4]} ticks, ID 5 = {moved[5]} ticks")
    return moved


def main():
    # 1. Make sure this is the leader board, not the follower.
    real = os.path.realpath(PORT)
    by_id = f"/dev/serial/by-id/usb-1a86_USB_Single_Serial_{LEADER_SERIAL}-if00"
    if not os.path.exists(by_id) or os.path.realpath(by_id) != real:
        sys.exit(f"{PORT} ({real}) is not the leader board {LEADER_SERIAL}. Aborting.")

    motors = {j: Motor(i + 1, "sts3215", MotorNormMode.DEGREES) for i, j in enumerate(JOINTS)}
    bus = SerialMotorsBus(port=PORT, motors=motors)
    bus.connect()  # handshake: checks IDs 1..6 all answer as STS3215
    try:
        bus.disable_torque()
        definition = bus._definition("wrist_flex")
        rb = bus._connected_bus  # raw rustypot bus

        # 2. Exactly IDs 1..6 on the bus, temp ID free.
        found = rb.scan(definition, list(range(1, 13)))
        print("IDs answering:", sorted(found))
        if sorted(found) != [1, 2, 3, 4, 5, 6]:
            sys.exit("Expected exactly IDs 1..6. Aborting without changes.")

        # 3. Prove the joints really are crossed.
        moved = motion_test(bus)
        if moved[5] <= 2 * moved[4] or moved[5] < 200:
            sys.exit("ID 5 did not clearly move more than ID 4 -> not crossed (or wrist not moved). "
                     "No changes made.")
        print("  Confirmed: the wrist-flex joint is answering as ID 5 (crossed).")

        if input("\nType SWAP and press ENTER to rewrite IDs 4 <-> 5: ").strip() != "SWAP":
            sys.exit("Cancelled. No changes made.")

        # 4. The swap, through a temporary ID.
        for old, new in ((4, TEMP_ID), (5, 4), (TEMP_ID, 5)):
            rb.change_id(definition, old, new)
            time.sleep(0.05)
            print(f"  ID {old} -> {new}")

        found = rb.scan(definition, list(range(1, 13)))
        print("IDs answering now:", sorted(found))
        if sorted(found) != [1, 2, 3, 4, 5, 6]:
            sys.exit(f"Unexpected IDs after swap: {sorted(found)}. Find out why before doing anything else.")
        bus.disable_torque()

        # 5. Verify: tilting the wrist should now move ID 4.
        moved = motion_test(bus)
        if moved[4] > 2 * moved[5] and moved[4] >= 200:
            print("\nFixed: wrist flex = ID 4, wrist roll = ID 5. Now recalibrate the leader.")
        else:
            print("\nIDs were rewritten, but the check is unclear. Re-run step1_read_joints.py --arm leader.")
    finally:
        bus.disconnect(disable_torque=True)


if __name__ == "__main__":
    main()
