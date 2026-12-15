"""
Step 4a — Read the SO-101 URDF by hand (no robotics library, only the standard-library XML parser).

Walks the kinematic chain from base_link to the gripper tip and prints, for every joint:
  parent -> child, origin xyz (mm), origin rpy (deg), axis, limits (deg)
then compares the URDF joint limits with our calibrated ranges (junior.json), as a first hint
of how the URDF's zero pose relates to our "degrees from mid-range" convention.

Usage (conda activate lerobot first):  python step4a_read_urdf.py
"""
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

URDF = Path(__file__).parent / "urdf" / "so101_new_calib.urdf"
CAL = Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower/junior.json"
DEG_PER_TICK = 360.0 / 4095


def vec(text, default="0 0 0"):
    return [float(x) for x in (text or default).split()]


def load_urdf(path=URDF):
    """Parse the URDF into {joint name: dict(type, parent, child, xyz, rpy, axis, lower, upper)}
    and {link name: mass in kg}. Angles in rad, lengths in m (URDF units)."""
    root = ET.parse(path).getroot()

    joints = {}
    for j in root.findall("joint"):
        o = j.find("origin")
        lim = j.find("limit")
        joints[j.get("name")] = dict(
            type=j.get("type"),
            parent=j.find("parent").get("link"),
            child=j.find("child").get("link"),
            xyz=vec(o.get("xyz")) if o is not None else [0, 0, 0],
            rpy=vec(o.get("rpy")) if o is not None else [0, 0, 0],
            axis=vec(j.find("axis").get("xyz")) if j.find("axis") is not None else [0, 0, 0],
            lower=float(lim.get("lower")) if lim is not None else None,
            upper=float(lim.get("upper")) if lim is not None else None,
        )
    masses = {l.get("name"): float(l.find("inertial/mass").get("value"))
              for l in root.findall("link") if l.find("inertial/mass") is not None}

    return joints, masses


def main():
    joints, masses = load_urdf()

    # Walk the chain: start at the root link (a parent that is nobody's child)
    children = {j["child"] for j in joints.values()}
    link = next(j["parent"] for j in joints.values() if j["parent"] not in children)
    print(f"root link: {link}  ({masses.get(link, 0)*1000:.0f} g)\n")
    print(f"{'joint':20} {'type':8} {'child link':26} {'origin xyz [mm]':>26} {'origin rpy [deg]':>24} "
          f"{'axis':>8} {'limits [deg]':>16}")
    order = []
    while True:
        # main chain: follow the joint whose child has further joints (or the tip), skip side branches
        nxt = [n for n, j in joints.items() if j["parent"] == link]
        if not nxt:
            break
        side = [n for n in nxt if not any(j["parent"] == joints[n]["child"] for j in joints.values())]
        main_ = [n for n in nxt if n not in side] or nxt
        for n in sorted(nxt, key=lambda n: n in main_):   # side branches first, main last
            j = joints[n]
            xyz = " ".join(f"{v*1000:7.1f}" for v in j["xyz"])
            rpy = " ".join(f"{math.degrees(v):7.1f}" for v in j["rpy"])
            ax = " ".join(f"{v:.0f}" for v in j["axis"])
            lim = (f"{math.degrees(j['lower']):6.1f} {math.degrees(j['upper']):6.1f}"
                   if j["lower"] is not None else "")
            tag = "" if n in main_ else "  (side branch)"
            print(f"{n:20} {j['type']:8} {j['child']:26} {xyz:>26} {rpy:>24} {ax:>8} {lim:>16}{tag}")
            order.append(n)
        link = joints[main_[0]]["child"]

    print(f"\nlink masses [g]: " + ", ".join(f"{k.replace('_link', '')} {v*1000:.0f}"
                                          for k, v in masses.items() if v > 1e-6))
    print(f"total: {sum(masses.values())*1000:.0f} g")

    # Compare URDF limits with our calibrated ranges (half-sweep either side of mid-range)
    if CAL.exists():
        cal = json.loads(CAL.read_text())
        print(f"\n{'joint':14} {'URDF limits [deg]':>20} {'our range [deg from mid]':>26}")
        for n in ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]:
            j, c = joints[n], cal[n]
            half = (c["range_max"] - c["range_min"]) / 2 * DEG_PER_TICK
            print(f"{n:14} {math.degrees(j['lower']):8.1f} .. {math.degrees(j['upper']):6.1f}"
                  f"      {-half:8.1f} .. {half:6.1f}")


if __name__ == "__main__":
    main()
