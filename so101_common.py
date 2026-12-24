"""
Shared helpers so every script runs on Linux, macOS and Windows:
  find_port(arm)         serial port of the follower / leader, found by the board's USB serial number
  load_calibration(arm)  calibration dict, from LeRobot's folder or else from calibration/ in this repo
  stdin_line(timeout)    a typed line, or None if nothing was entered within `timeout` seconds
"""
import os
import sys
import time
from pathlib import Path

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

REPO = Path(__file__).resolve().parent
CAL_DIR = Path.home() / ".cache/huggingface/lerobot/calibration"   # where LeRobot itself looks
ARMS = {
    "follower": dict(serial="5B8E113158", link="/dev/so101_follower", env="SO101_FOLLOWER_PORT",
                     cal=CAL_DIR / "robots/so_follower/junior.json", backup=REPO / "calibration/junior.json"),
    "leader": dict(serial="5B79017714", link="/dev/so101_leader", env="SO101_LEADER_PORT",
                   cal=CAL_DIR / "teleoperators/so_leader/alfred.json", backup=REPO / "calibration/alfred.json"),
}


def find_port(arm):
    """Port of the arm: env variable if set, else the udev name (Linux), else match the USB serial number."""
    a = ARMS[arm]
    if os.environ.get(a["env"]):
        return os.environ[a["env"]]
    if Path(a["link"]).exists():
        return a["link"]
    from serial.tools import list_ports
    ports = list(list_ports.comports())
    for p in ports:
        if (p.serial_number or "").upper() == a["serial"]:
            return p.device
    seen = "\n".join(f"  {p.device}  serial={p.serial_number}  {p.description}" for p in ports) or "  (none)"
    sys.exit(f"Could not find the {arm} (USB serial {a['serial']}). Is it plugged in?\nPorts found:\n{seen}\n"
             f"To choose one by hand, set the environment variable {a['env']}.")


def load_calibration(arm):
    """LeRobot's calibration file if there is one, else the copy in this repo."""
    import draccus
    from lerobot.motors import MotorCalibration

    def load(path):
        with open(path) as f:
            return draccus.load(dict[str, MotorCalibration], f)

    a = ARMS[arm]
    have = [p for p in (a["cal"], a["backup"]) if p.exists()]
    if not have:
        sys.exit(f"No calibration for the {arm}. Read it back from the motors first:\n"
                 f"  python scripts/recover_calibration.py --arm {arm}")
    cal = load(have[0])
    if len(have) == 2 and load(have[1]) != cal:
        print(f"WARNING: {have[0]} and {have[1]} differ. Using the first one.")
    return cal


_typed = ""   # Windows only: characters typed so far on the current line


def stdin_line(timeout):
    """Return the line once Enter is pressed, or None after `timeout` seconds without it."""
    if os.name != "nt":
        import select
        return sys.stdin.readline() if select.select([sys.stdin], [], [], timeout)[0] else None

    # On Windows select() only accepts sockets, so poll the keyboard and echo the keys ourselves.
    import msvcrt
    global _typed
    t_end = time.monotonic() + timeout
    while True:
        while msvcrt.kbhit():
            c = msvcrt.getwch()
            if c == "\x03":
                raise KeyboardInterrupt
            if c in "\r\n":
                line, _typed = _typed + "\n", ""
                print()
                return line
            if c in "\x00\xe0":      # arrow / function key: a second code follows, drop both
                msvcrt.getwch()
            elif c == "\b":
                if _typed:
                    _typed = _typed[:-1]
                    sys.stdout.write("\b \b")
            else:
                _typed += c
                sys.stdout.write(c)
            sys.stdout.flush()
        if time.monotonic() >= t_end:
            return None
        time.sleep(0.01)
