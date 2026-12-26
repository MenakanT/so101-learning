"""
Step 6 — The position Jacobian of the SO-101.  No hardware needed.

    p_dot = J(q) @ q_dot          J is 3x5:  3 rows (x, y, z of the tip), 5 columns (one per joint)

Column i answers one question: "if ONLY joint i turns at 1 rad/s, how fast does the tip move, and
which way?"

Three parts, each checked before the next one runs:
    1  jacobian_numeric    nudge each joint, see how far the tip moves
    2  jacobian_analytic   the same thing from geometry, with no nudging
    3  manipulability      squash J into two numbers: "how freely can the tip move here?"
Then it finds the two kinds of singular pose and draws a heat map of manipulability:
    arm straight        shoulder, elbow, wrist and tip on one line: the tip cannot move along that line
    tip over pan axis   turning the base only spins the tip on the spot: no sideways motion

Units inside the script: metres and radians. Angles are in the URDF convention (as in step 4b).

Usage (conda activate lerobot first):
  python step6_jacobian.py                        # all joints at 0
  python step6_jacobian.py --q 0 30 -30 0 0       # pan lift elbow wrist_flex wrist_roll [deg]
Writes results/step06/manipulability_map.png
"""
import argparse
from pathlib import Path

import numpy as np

from step4a_read_urdf import load_urdf
from step4b_frames import CHAIN, Rx, Rz, forward_frames

ARM = CHAIN[:5]                      # the 5 joints that move the tip, base to wrist
TOOL = "gripper_frame_joint"         # the tip: a fixed frame between the gripper fingers
OUT = Path(__file__).parent / "results" / "step06" / "manipulability_map.png"


# ---------------- given: forward kinematics from step 4b ----------------
def frames_at(joints, q):
    """q = array of 5 angles [rad]  ->  {joint name: 4x4 transform in the base frame}"""
    return forward_frames(joints, dict(zip(ARM, q)))


def tool_position(joints, q):
    """q = array of 5 angles [rad]  ->  tip position [x, y, z] in metres, base frame"""
    return frames_at(joints, q)[TOOL][:3, 3]


# ---------------- 1: numeric Jacobian ----------------
def jacobian_numeric(joints, q, eps=1e-6):
    """J by central differences, using only tool_position().

    Column i = (tip with joint i at +eps  -  tip with joint i at -eps) / (2 eps).
    The two poses are 2 eps apart, hence the 2. Nudging both ways cancels the curvature term, so the
    error shrinks with eps^2 instead of eps.
    """
    J = np.zeros((3, 5))
    for i in range(5):
        q_plus, q_minus = q.copy(), q.copy()
        q_plus[i] += eps
        q_minus[i] -= eps
        J[:, i] = (tool_position(joints, q_plus) - tool_position(joints, q_minus)) / (2 * eps)
    return J


# ---------------- 2: analytic Jacobian ----------------
def jacobian_analytic(joints, q):
    """J from geometry, using only the joint frames at q (no nudging).

    Picture a door: the hinge is the joint, the handle is the tip. Turning at 1 rad/s, the handle moves
    at  v = z x r,  where z is the unit vector along the hinge and r the arrow from hinge to handle.
    It moves perpendicular to both, and faster the further it is from the hinge line. The order matters:
    r x z would give every velocity backwards (right-hand rule).

    In this URDF every joint turns about its own z axis, which is column 2 of its rotation matrix.
    """
    F = frames_at(joints, q)
    p_tool = F[TOOL][:3, 3]
    J = np.zeros((3, 5))
    for i, name in enumerate(ARM):
        z = F[name][:3, 2]                           # hinge direction, unit vector, base frame
        r = p_tool - F[name][:3, 3]                  # arrow from the joint to the tip [m]
        J[:, i] = np.cross(z, r)
    return J


# ---------------- 3: manipulability ----------------
def manipulability(J):
    """Return (w, cond) for a 3x5 Jacobian.

    If the joint speeds fill a unit ball, the tip velocities fill an ellipsoid whose half-lengths are
    the singular values s1 >= s2 >= s3 of J.
      w     Yoshikawa's manipulability, proportional to the ellipsoid's volume. 0 = it has gone flat.
            The textbook form sqrt(det(J J^T)) is the same number: J J^T has eigenvalues s1^2, s2^2,
            s3^2, and a determinant is the product of the eigenvalues.
      cond  condition number s1 / s3, how stretched the ellipsoid is. 1 = a perfect ball.
    """
    s = np.linalg.svd(J, compute_uv=False)
    w = float(np.prod(s))
    cond = float(s[0] / s[-1]) if s[-1] > 0 else float("inf")
    return w, cond


# ---------------- given: checks ----------------
def random_poses(joints, n, seed=0):
    lo = np.array([joints[j]["lower"] for j in ARM])
    hi = np.array([joints[j]["upper"] for j in ARM])
    return np.random.default_rng(seed).uniform(lo, hi, size=(n, 5))


def check_predicts_motion(joints, J_func, poses):
    """Turn every joint by 0.1 deg and compare J's predicted tip motion with the real one (from FK)."""
    dq = np.radians(0.1) * np.array([1, -1, 1, -1, 1])
    worst = 0.0
    for q in poses:
        real = tool_position(joints, q + dq) - tool_position(joints, q)
        worst = max(worst, np.linalg.norm(J_func(joints, q) @ dq - real) * 1000)
    ok = worst < 0.02                                # the leftover is the arm's curvature, not a mistake
    print(f"  predicts a small real move to within {worst:.4f} mm (want < 0.02): {'OK' if ok else 'NOT YET'}")
    return ok


def check_agree(joints, poses):
    """Largest difference between the two Jacobians, with a per-joint breakdown if they disagree."""
    A = np.array([jacobian_analytic(joints, q) for q in poses])
    N = np.array([jacobian_numeric(joints, q) for q in poses])
    diff = np.abs(A - N)
    ok = bool(diff.max() < 1e-6)
    print(f"  analytic vs numeric: max difference {diff.max():.1e} m/rad (want < 1e-6): {'OK' if ok else 'NOT YET'}")
    if not ok:
        for i, name in enumerate(ARM):
            print(f"    {name:14} max difference {diff[:, :, i].max():.1e}")
        if np.abs(A + N).max() < 1e-6:
            print("    Every column is exactly backwards. What decides the sign?")
    return ok


def check_manipulability():
    """A made-up J whose ellipsoid has half-lengths 3, 2 and 1, turned to an arbitrary direction."""
    S = np.zeros((3, 5))
    S[0, 0], S[1, 1], S[2, 2] = 3, 2, 1
    Q, _ = np.linalg.qr(np.random.default_rng(1).normal(size=(5, 5)))
    w, cond = manipulability(Rz(0.5) @ Rx(0.3) @ S @ Q)
    ok = bool(np.isclose(w, 6) and np.isclose(cond, 3))
    print(f"  test ellipsoid 3 x 2 x 1: w = {w:.3f} (want 6), cond = {cond:.3f} (want 3): {'OK' if ok else 'NOT YET'}")
    return ok


# ---------------- given: output ----------------
def print_jacobian(J):
    """J in mm of tip motion per degree of joint motion, which is easier to picture than m/rad."""
    Jmm = J * 1000 * np.pi / 180
    print("\nTip motion per 1 deg of each joint [mm]:")
    print(f"  {'':3}" + "".join(f"{n:>15}" for n in ARM))
    for axis, row in zip("xyz", Jmm):
        print(f"  {axis:3}" + "".join(f"{v:15.2f}" for v in row))
    print(f"  {'|.|':3}" + "".join(f"{v:15.2f}" for v in np.linalg.norm(Jmm, axis=0)))


def singular_poses(joints):
    """Two exactly singular arm shapes, from the link directions in the zero pose (angles in rad)."""
    F = frames_at(joints, np.zeros(5))
    p = {name: F[name][[0, 2], 3] for name in ARM + [TOOL]}          # (forward, up) positions
    tilt = lambda v: np.arctan2(v[0], v[1])                          # tilt forward from vertical
    upper = tilt(p["elbow_flex"] - p["shoulder_lift"])
    fore = tilt(p["wrist_flex"] - p["elbow_flex"])
    hand = tilt(p[TOOL] - p["wrist_flex"])
    # +angle tips a link forward, so bend each joint back until all three links have the same tilt
    straight = np.array([0, np.radians(30), upper - fore, fore - hand, 0])     # lift 30 is arbitrary
    # elbow and wrist at 0: lift the whole arm until the tip is above the pan axis
    v = p[TOOL] - p["shoulder_lift"]
    dx = p["shoulder_pan"][0] - p["shoulder_lift"][0]
    over = np.array([0, np.arcsin(dx / np.linalg.norm(v)) - tilt(v), 0, 0, 0])
    return {"arm straight": straight, "tip over pan axis": over}


def print_poses(joints, poses):
    """Singular values, w, cond and the direction the tip moves worst in, for a few named poses."""
    print(f"\n{'pose':18} {'q [deg]':>32} {'singular values [m/rad]':>26} {'w':>9} {'cond':>9}   weakest direction (x y z)")
    for name, q in poses.items():
        J = jacobian_analytic(joints, q)
        U, s, _ = np.linalg.svd(J)
        w, cond = manipulability(J)
        u = U[:, 2] * np.sign(U[np.abs(U[:, 2]).argmax(), 2])
        print(f"{name:18} {' '.join(f'{v:6.1f}' for v in np.degrees(q)):>32} {' '.join(f'{v:8.4f}' for v in s):>26}"
              f" {w:9.1e} {cond:9.3g}   {' '.join(f'{v:5.2f}' for v in u)}")


def heat_map(joints, q0, n=77):
    """w over shoulder_lift x elbow_flex, with the other joints fixed at q0."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid = [np.linspace(joints[j]["lower"], joints[j]["upper"], n) for j in ("shoulder_lift", "elbow_flex")]
    W, Z = np.zeros((n, n)), np.zeros((n, n))        # manipulability, tip height
    R, P = np.zeros((n, n)), np.zeros(n)             # tip distance in front of the pan axis, planar w
    pan_xy = frames_at(joints, q0)["shoulder_pan"][:2, 3]
    ahead = np.array([np.cos(q0[0]), -np.sin(q0[0])])     # the way the arm points (+pan = clockwise)
    for a, lift in enumerate(grid[0]):
        for b, elbow in enumerate(grid[1]):
            q = np.array(q0, float)
            q[1], q[2] = lift, elbow
            J, tip = jacobian_analytic(joints, q), tool_position(joints, q)
            W[b, a] = manipulability(J)[0]
            Z[b, a] = tip[2]
            R[b, a] = (tip[:2] - pan_xy) @ ahead
            # lift, elbow and wrist_flex only, seen side-on: this part does not depend on lift
            side_on = np.vstack([ahead @ J[:2, 1:4], J[2, 1:4]])
            P[b] = np.prod(np.linalg.svd(side_on, compute_uv=False))

    lift_deg, elbow_deg = np.degrees(grid[0]), np.degrees(grid[1])
    b, a = np.unravel_index(W.argmin(), W.shape)
    print(f"\nHeat map: planar w min/max = {P.min() / P.max():.3f} (small = the arm gets nearly straight)")
    print(f"  lowest w = {W[b, a]:.2e} at lift {lift_deg[a]:.0f}, elbow {elbow_deg[b]:.0f} deg;"
          f"  highest w = {W.max():.2e}")

    fig, ax = plt.subplots(figsize=(7, 5.6))
    im = ax.pcolormesh(lift_deg, elbow_deg, W * 1000, cmap="Blues", vmin=0, shading="nearest", rasterized=True)
    fig.colorbar(im, ax=ax, label="manipulability w  [10$^{-3}$ m$^3$/rad$^3$]   (pale = stuck)")
    if Z.min() < 0 < Z.max():
        ax.contour(lift_deg, elbow_deg, Z, levels=[0], colors="#191919", linewidths=1.5, linestyles="--")
        ax.plot([], [], "--", color="#191919", lw=1.5, label="tip at base height (z = 0)")
    if R.min() < 0 < R.max():
        ax.contour(lift_deg, elbow_deg, R, levels=[0], colors="#c43d00", linewidths=1.5, linestyles="-")
        ax.plot([], [], "-", color="#c43d00", lw=1.5, label="tip over the pan axis")
    if P.min() < 0.1 * P.max():                      # with the wrist well bent the arm never gets straight
        ax.axhline(elbow_deg[P.argmin()], color="#c43d00", lw=1.5, ls=":", label="arm closest to straight")
    ax.plot(*np.degrees(q0[1:3]), "o", ms=9, mfc="#f47230", mec="white", mew=1.5, label="pose given by --q")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=9)
    pan, _, _, wf, wr = np.degrees(q0)
    ax.set_title(f"SO-101 manipulability (pan {pan:.0f}, wrist_flex {wf:.0f}, wrist_roll {wr:.0f} deg)", fontsize=11)
    ax.set_xlabel("shoulder_lift  [deg, URDF]")
    ax.set_ylabel("elbow_flex  [deg, URDF]")
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150)
    print(f"Saved {OUT}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", type=float, nargs=5, default=[0, 0, 0, 0, 0],
                    metavar=("PAN", "LIFT", "ELBOW", "WFLEX", "WROLL"), help="URDF joint angles [deg]")
    args = ap.parse_args()

    joints, _ = load_urdf()
    q = np.radians(args.q)
    poses = random_poses(joints, 200)
    print(f"q [deg] = {dict(zip(ARM, args.q))}")
    print(f"tip     = {np.round(tool_position(joints, q) * 1000, 1)} mm")

    steps = [
        ("1: numeric Jacobian", lambda: check_predicts_motion(joints, jacobian_numeric, poses)),
        ("2: analytic Jacobian", lambda: check_agree(joints, poses)),
        ("3: manipulability", check_manipulability),
    ]
    for title, check in steps:
        print(f"\n{title}")
        if not check():
            print("  Check failed, stopping here.")
            return

    J = jacobian_analytic(joints, q)
    print_jacobian(J)
    w, cond = manipulability(J)
    print(f"\nAt this pose: singular values {np.round(np.linalg.svd(J, compute_uv=False), 4)} m/rad,"
          f"  w = {w:.2e},  cond = {cond:.1f}")
    print_poses(joints, {"this pose": q, **singular_poses(joints)})
    heat_map(joints, q)


if __name__ == "__main__":
    main()
