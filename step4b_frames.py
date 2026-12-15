"""
Step 4b — Build every joint frame of the SO-101 from the URDF with plain numpy 4x4 transforms,
and draw the arm as a 3D stick figure.  No hardware, no robotics library.

Math (see the step 4 notes):
  R(rpy)     = Rz(yaw) @ Ry(pitch) @ Rx(roll)            URDF: fixed-axis X, then Y, then Z
  T_origin   = [[R(rpy), xyz], [0 0 0 1]]
  T_joint(q) = rotation by q about the joint axis        Rodrigues: I + sin q K + (1 - cos q) K^2
  T_base_child = T_base_parent @ T_origin @ T_joint(q)

Joint angles are in the URDF convention (deg). Whether they equal our calibrated
"deg from mid-range" (and with which sign) is step 4c.

Usage (conda activate lerobot first):
  python step4b_frames.py                       # all joints at 0
  python step4b_frames.py --q 0 30 -30 0 0      # pan lift elbow wrist_flex wrist_roll [deg]
  python step4b_frames.py --q 0 30 -30 0 0 --show
Saves results/step04/frames_<q>.png
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib

from step4a_read_urdf import load_urdf

CHAIN = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper_frame_joint"]
OUT_DIR = Path(__file__).parent / "results" / "step04"


# ---------- rotation building blocks ----------
def Rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def Ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def R_rpy(roll, pitch, yaw):
    """URDF convention: roll about X, then pitch about Y, then yaw about Z (fixed axes)."""
    return Rz(yaw) @ Ry(pitch) @ Rx(roll)


def skew(k):
    """Cross-product matrix: skew(k) @ v == np.cross(k, v)."""
    return np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])


def R_axis_angle(axis, q):
    """Rodrigues' formula: rotation by q about a unit axis."""
    k = np.asarray(axis, float)
    k = k / np.linalg.norm(k)
    K = skew(k)
    return np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * K @ K


def T_from(R=np.eye(3), p=(0, 0, 0)):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


# ---------- the chain ----------
def joint_transform(j, q=0.0):
    """T_parent->child for one URDF joint at angle q (rad)."""
    T = T_from(R_rpy(*j["rpy"]), j["xyz"])
    if j["type"] == "revolute":
        T = T @ T_from(R_axis_angle(j["axis"], q))
    return T


def forward_frames(joints, q_rad):
    """Base->frame transform for every joint in CHAIN (q_rad: dict joint -> angle)."""
    frames = {"base_link": np.eye(4)}
    T = np.eye(4)
    for name in CHAIN:
        T = T @ joint_transform(joints[name], q_rad.get(name, 0.0))
        frames[name] = T
    return frames


def checks(joints, frames):
    """Sanity checks that the math is right (they should all pass to ~1e-12)."""
    # 1) every rotation is a proper rotation: R^T R = I and det R = +1
    worst = max(np.abs(T[:3, :3].T @ T[:3, :3] - np.eye(3)).max() for T in frames.values())
    dets = [np.linalg.det(T[:3, :3]) for T in frames.values()]
    print(f"check R^T R = I: max error {worst:.1e};  det R in [{min(dets):.6f}, {max(dets):.6f}]")
    # 2) Rodrigues about z == Rz
    q = 0.7
    print(f"check Rodrigues(z, q) == Rz(q): max error "
          f"{np.abs(R_axis_angle([0, 0, 1], q) - Rz(q)).max():.1e}")
    # 3) distances between consecutive origins never depend on q: |p_child - p_parent| = |origin xyz|
    prev = "base_link"
    errs = []
    for name in CHAIN:
        d = np.linalg.norm(frames[name][:3, 3] - frames[prev][:3, 3])
        errs.append(abs(d - np.linalg.norm(joints[name]["xyz"])))
        prev = name
    print(f"check link lengths preserved: max error {max(errs)*1000:.1e} mm")


def plot(frames, title, path, show):
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(projection="3d")
    names = ["base_link"] + CHAIN
    P = np.array([frames[n][:3, 3] for n in names]) * 1000  # mm
    ax.plot(P[:, 0], P[:, 1], P[:, 2], "-o", color="0.3", lw=3, ms=5)
    L = 25  # mm, length of the drawn frame axes
    for n in names:
        T = frames[n]
        o = T[:3, 3] * 1000
        for i, col in enumerate(("tab:red", "tab:green", "tab:blue")):   # x y z
            e = o + L * T[:3, i]
            ax.plot([o[0], e[0]], [o[1], e[1]], [o[2], e[2]], color=col, lw=1.5)
        label = n.replace("_joint", "").replace("gripper_frame", "TOOL")
        ax.text(*o, f" {label}", fontsize=7)
    # equal aspect so angles look right
    c = P.mean(axis=0)
    r = max(np.ptp(P, axis=0).max() / 2, 60) + 30
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(max(0, c[2] - r) - 20, c[2] + r)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]"); ax.set_zlabel("z [mm]")
    ax.set_title(title + "\nframe axes: x red, y green, z blue (z = joint axis)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"\nSaved {path}")
    if show:
        plt.show()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", type=float, nargs=5, default=[0, 0, 0, 0, 0],
                    metavar=("PAN", "LIFT", "ELBOW", "WFLEX", "WROLL"), help="URDF joint angles [deg]")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    joints, _ = load_urdf()
    q_rad = {n: np.radians(v) for n, v in zip(CHAIN[:5], args.q)}
    frames = forward_frames(joints, q_rad)

    print(f"q [deg] = {dict(zip(CHAIN[:5], args.q))}\n")
    print(f"{'frame':22} {'origin in base frame [mm]':>30}   {'its z axis (joint axis) in base frame':>38}")
    for n in ["base_link"] + CHAIN:
        p = frames[n][:3, 3] * 1000
        z = frames[n][:3, 2]
        print(f"{n:22} {p[0]:9.1f} {p[1]:9.1f} {p[2]:9.1f}      {z[0]:7.3f} {z[1]:7.3f} {z[2]:7.3f}")
    T_tool = frames["gripper_frame_joint"]
    print(f"\nTool (gripper_frame) position [mm]: {np.round(T_tool[:3, 3] * 1000, 1)}")
    print("Tool rotation matrix (columns = tool x, y, z in base frame):")
    print(np.round(T_tool[:3, :3], 3))
    print()
    checks(joints, frames)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = "_".join(f"{v:g}" for v in args.q)
    plot(frames, f"SO-101 frames, q = {args.q} deg (URDF convention)", OUT_DIR / f"frames_{tag}.png", args.show)


if __name__ == "__main__":
    main()
