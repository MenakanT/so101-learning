"""
Step 7 — Inverse kinematics with damped least squares (DLS), in simulation.  No hardware needed.

    Step 5 (FK):  joint angles -> tip position
    Step 7 (IK):  tip position -> joint angles

There is no formula to look up, so we walk there: look at how far the tip still is from the target, use
the Jacobian to pick a small joint move that shrinks that gap, make the move, and repeat.

The two functions that matter (the script checks both every time it runs):
    dls_step    one move: which way should the joints turn?
    solve_ik    the loop: repeat that move until the tip arrives

Units inside the script: metres and radians. Angles are in the URDF convention (as in steps 4b and 6).

Usage (conda activate lerobot first):
  python step7_ik.py                              # checks, then solves one target and prints every move
  python step7_ik.py --target 200 150 100         # your own target: x y z [mm] in the base frame
  python step7_ik.py --target 200 150 100 --lam 0.3        # more damping
  python step7_ik.py --experiments                # random targets + the two figures for the paper
Base frame: x forward, y left, z up. The experiments write to results/step07/.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from step4a_read_urdf import load_urdf
from step6_jacobian import ARM, TOOL, frames_at, jacobian_analytic, random_poses, tool_position

OUT = Path(__file__).parent / "results" / "step07"
LAMBDA = 0.05                        # damping [m/rad], compare with the singular values from step 6
TOL = 1e-4                           # stop when the tip is within 0.1 mm of the target
MAX_ITER = 100                       # give up after this many moves
MAX_STEP = np.radians(10)            # no joint turns more than this in one move


# ---------------- one move ----------------
def dls_step(J, e, lam):
    """One damped-least-squares move: joint change dq [rad] that moves the tip by about e [m].

    J is 3x5, e is the 3-vector still to go, lam is the damping (a number).

    We want  J @ dq = e,  but near a singular pose that can need an enormous dq. So we ask for a compromise,
    the dq that makes this cost smallest:
          |J dq - e|^2   +   lam^2 |dq|^2
          "get there"        "don't move the joints much"
    Setting its derivative to zero and tidying up gives
          dq = J^T (J J^T + lam^2 I)^-1 e
    """
    A = J @ J.T + lam**2 * np.eye(3)                 # 3x3; the lam^2 keeps it invertible even at a singular pose
    return J.T @ np.linalg.solve(A, e)               # solve(A, e) is A^-1 e without computing the inverse


# ---------------- keep each move small ----------------
def limit_step(dq, max_step=MAX_STEP):
    """Shrink dq so no joint turns more than max_step. The whole vector is scaled, so its direction is kept."""
    return dq * min(1.0, max_step / max(np.abs(dq).max(), 1e-12))


def joint_limits(joints):
    return (np.array([joints[j]["lower"] for j in ARM]), np.array([joints[j]["upper"] for j in ARM]))


# ---------------- the loop ----------------
def solve_ik(joints, target, q0, lam=LAMBDA, tol=TOL, max_iter=MAX_ITER):
    """Walk from the joint angles q0 to a pose whose tip is at target. Returns (q, errors).

    errors is the distance to the target [m] before every move, so errors[-1] is the final error.
    J is only true right where you are standing (step 6), so it has to be worked out again every time round.
    """
    lo, hi = joint_limits(joints)
    q = np.array(q0, float)
    errors = []
    for _ in range(max_iter + 1):
        e = target - tool_position(joints, q)        # arrow from where the tip is to where it should be
        errors.append(np.linalg.norm(e))
        if errors[-1] < tol:                         # arrived
            break
        dq = limit_step(dls_step(jacobian_analytic(joints, q), e, lam))
        q = np.clip(q + dq, lo, hi)                  # make the move, but never past the joint limits
    return q, errors


# ---------------- checks ----------------
def check_dls_step():
    """Compare with a different route to the same answer: ordinary least squares on a stacked system."""
    rng = np.random.default_rng(0)
    worst = 0.0
    for lam in (0.01, 0.05, 0.3):
        for _ in range(50):
            J, e = rng.normal(size=(3, 5)) * 0.3, rng.normal(size=3) * 0.05
            want = np.linalg.lstsq(np.vstack([J, lam * np.eye(5)]), np.r_[e, np.zeros(5)], rcond=None)[0]
            got = np.asarray(dls_step(J, e, lam))
            if got.shape != (5,):
                print(f"  dq should be 5 numbers, one per joint, but yours has shape {got.shape}: NOT YET")
                return False
            worst = max(worst, np.abs(got - want).max())
    ok = bool(worst < 1e-9)
    print(f"  150 random cases: largest difference from the right answer {worst:.1e} rad (want < 1e-9): "
          f"{'OK' if ok else 'NOT YET'}")
    if not ok:
        J, e = np.eye(3, 5), np.array([0.1, 0.0, 0.0])
        print(f"  Try it by hand: J = np.eye(3, 5), e = [0.1, 0, 0], lam = 2 should give dq = [0.02, 0, 0, 0, 0]."
              f"\n  Yours gives {np.round(dls_step(J, e, 2.0), 4)}")
    return ok


def check_solve_ik(joints):
    """Three targets that are certainly reachable, because they come from FK of known poses."""
    lo, hi = joint_limits(joints)
    ok = True
    for deg in ([0, 30, -30, 0, 0], [40, 10, 20, 30, 0], [-60, -20, 40, 20, 0]):
        target = tool_position(joints, np.radians(deg))
        q, errors = solve_ik(joints, target, np.zeros(5))
        real = np.linalg.norm(tool_position(joints, q) - target)
        if not errors:
            print("  the errors list is empty: NOT YET")
            return False
        inside = bool(np.all(q >= lo - 1e-9) and np.all(q <= hi + 1e-9))
        good = bool(real < TOL and inside and abs(errors[-1] - real) < 1e-12)
        ok = ok and good
        print(f"  target {np.round(target * 1000, 0)} mm: {len(errors) - 1:3d} moves, final error {real * 1000:7.3f} mm, "
              f"{'inside' if inside else 'OUTSIDE'} joint limits: {'OK' if good else 'NOT YET'}")
        if not good and real > np.linalg.norm(tool_position(joints, np.zeros(5)) - target):
            print("    The tip ended up further away than it started. Which way does your e point?")
    q, _ = solve_ik(joints, np.array([-0.4, 0.0, 0.1]), np.zeros(5))       # behind the base, out of reach
    inside = bool(np.all(q >= lo - 1e-9) and np.all(q <= hi + 1e-9))
    print(f"  target out of reach: joints stay {'inside their limits: OK' if inside else 'OUTSIDE their limits: NOT YET'}")
    return ok and inside


# ---------------- one target, shown move by move ----------------
def show_one(joints, target, lam):
    q, errors = solve_ik(joints, target, np.zeros(5), lam=lam)
    print(f"\nTarget {np.round(target * 1000, 1)} mm, starting from the zero pose, lam = {lam}")
    shown = [k for k in range(len(errors)) if k < 12 or k == len(errors) - 1]
    for k in shown:
        if k == len(errors) - 1 and k > 12:
            print("   ...")
        print(f"  after {k:3d} moves: {errors[k] * 1000:9.3f} mm to go")
    if errors[-1] < TOL:
        print("Arrived. Joint angles (URDF convention):")
        print("  " + "  ".join(f"{n} {v:.1f}" for n, v in zip(ARM, np.degrees(q))))
        print("  See this pose:  python step4b_frames.py --show --q " + " ".join(f"{v:.1f}" for v in np.degrees(q)))
    else:
        print(f"Did not arrive: {errors[-1] * 1000:.1f} mm short. Out of reach, blocked by a joint limit, or too much damping?")


# ---------------- experiments for the paper ----------------
def random_targets(joints, n, seed=1):
    """Tip positions of random poses inside the joint limits, so each one is reachable. Below-table ones are dropped."""
    points = np.array([tool_position(joints, q) for q in random_poses(joints, 3 * n, seed)])
    return points[points[:, 2] > 0.02][:n]


def random_target_test(job):
    """One line of the results table. job = (targets, damping, number of different starting poses allowed)."""
    targets, lam, tries = job
    joints, _ = load_urdf()
    starts = [np.zeros(5), *random_poses(joints, tries - 1, seed=2)]
    final, moves = [], []
    for target in targets:
        best = np.inf
        for q0 in starts:                            # stop at the first start that gets there
            _, errors = solve_ik(joints, target, q0, lam=lam)
            best = min(best, errors[-1])
            if best < TOL:
                break
        final.append(best)
        moves.append(len(errors) - 1)
    final, moves = np.array(final), np.array(moves)
    good = final < TOL
    return (f"  lam {lam:<5} {tries:2d} start{'s' if tries > 1 else ' '}: reached {good.sum():3d} of {len(targets)} "
            f"({100 * good.mean():.1f} %);  moves: median {np.median(moves[good]):.0f}, 95th percentile "
            f"{np.percentile(moves[good], 95):.0f};  misses: "
            + (f"median {np.median(final[~good]) * 1000:.0f} mm, worst {final.max() * 1000:.0f} mm short"
               if (~good).any() else "none"))


def follow_line(joints, lam, beyond=0.005, x0=0.35, z=0.2, speed=0.05, dt=0.02):
    """Slide the target straight forward to `beyond` metres past the arm's reach and back, one DLS move per
    time step. The arm goes through the "arm straight" singularity of step 6 on the way.

    Returns time [s], fastest joint speed [deg/s] and tip error [mm] at every step.
    """
    lo, hi = joint_limits(joints)
    F = frames_at(joints, np.zeros(5))
    p = [F[n][[0, 2], 3] for n in ("shoulder_lift", "elbow_flex", "wrist_flex", TOOL)]
    length = sum(np.linalg.norm(b - a) for a, b in zip(p, p[1:]))      # the arm stretched out straight
    x_max = p[0][0] + np.sqrt(length**2 - (z - p[0][1])**2) + beyond
    n = int((x_max - x0) / speed / dt)
    x = np.r_[np.linspace(x0, x_max, n), np.linspace(x_max, x0, n)[1:]]
    path = np.column_stack([x, np.zeros_like(x), np.full_like(x, z)])
    q, _ = solve_ik(joints, path[0], np.radians([0, 20, -30, 0, 0]), lam=0.05, tol=1e-6)
    speeds, errs = [], []
    for target in path[1:]:
        dq = dls_step(jacobian_analytic(joints, q), target - tool_position(joints, q), lam)
        q_new = np.clip(q + dq, lo, hi)              # no limit_step here, to see what each method asks for
        speeds.append(np.degrees(np.abs(q_new - q).max()) / dt)
        q = q_new
        errs.append(np.linalg.norm(target - tool_position(joints, q)) * 1000)
    return dt * np.arange(1, len(path)), np.array(speeds), np.array(errs)


def style(ax):
    ax.grid(color="#e4e4e4", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def experiments(joints):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(parents=True, exist_ok=True)
    print("\nRandom reachable targets (first start = the zero pose, extra starts = random poses):")
    targets = random_targets(joints, 200)
    jobs = [(targets, lam, 1) for lam in (0.0, 0.01, 0.05, 0.2)] + [(targets, LAMBDA, 10)]
    with ProcessPoolExecutor(max_workers=4) as pool:  # one job per processor core, to save time
        for line in pool.map(random_target_test, jobs):
            print(line, flush=True)

    print("\nTarget sliding forward to 5 mm beyond reach and back at 50 mm/s:")
    blue, orange = "#257de0", "#f47230"
    fig, axes = plt.subplots(2, 1, figsize=(7, 5.6), sharex=True)
    for lam, color, name in ((0.0, orange, "no damping (pseudo-inverse)"), (LAMBDA, blue, f"damped, $\\lambda$ = {LAMBDA}")):
        t, speeds, errs = follow_line(joints, lam)
        print(f"  lam {lam:<5}: fastest joint {speeds.max():6.0f} deg/s, largest tip error {errs.max():5.1f} mm")
        axes[0].plot(t, speeds, color=color, lw=2, label=name)
        axes[1].plot(t, errs, color=color, lw=2)
    axes[0].set_ylabel("fastest joint [deg/s]")
    axes[1].set_ylabel("tip error [mm]")
    axes[1].set_xlabel("time [s]")
    axes[0].legend(frameon=False, fontsize=9)
    for ax in axes:
        style(ax)
        ax.set_yscale("log")                         # the two methods differ by far too much for a plain axis
    fig.tight_layout()
    fig.savefig(OUT / "pinv_vs_dls.png", dpi=150)

    lams = np.geomspace(0.001, 0.3, 26)
    runs = [follow_line(joints, lam) for lam in lams]
    fig, axes = plt.subplots(2, 1, figsize=(7, 5.6), sharex=True)
    for ax, k, label in ((axes[0], 1, "peak joint speed [deg/s]"), (axes[1], 2, "largest tip error [mm]")):
        ax.loglog(lams, [r[k].max() for r in runs], "-o", color=blue, lw=2, ms=6)
        ax.axvline(LAMBDA, color="#666666", lw=1.2, ls="--")
        ax.set_ylabel(label)
        style(ax)
    axes[1].set_yticks([6, 10, 20, 40, 80], ["6", "10", "20", "40", "80"])
    axes[1].minorticks_off()
    axes[0].text(LAMBDA * 1.05, axes[0].get_ylim()[1] * 0.6, "used here", color="#666666", fontsize=9)
    axes[1].set_xlabel("damping $\\lambda$ [m/rad]")
    fig.tight_layout()
    fig.savefig(OUT / "lambda_sweep.png", dpi=150)
    print(f"Saved {OUT / 'pinv_vs_dls.png'}\nSaved {OUT / 'lambda_sweep.png'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=float, nargs=3, default=[250, 100, 150], metavar=("X", "Y", "Z"),
                    help="tip target in the base frame [mm]")
    ap.add_argument("--lam", type=float, default=LAMBDA, help="damping [m/rad]")
    ap.add_argument("--experiments", action="store_true", help="random targets and the paper's figures")
    args = ap.parse_args()

    joints, _ = load_urdf()
    for title, check in (("Check 1: one DLS move", check_dls_step),
                         ("Check 2: the IK loop", lambda: check_solve_ik(joints))):
        print(f"\n{title}")
        if not check():
            print("  Fix this one before moving on.")
            return

    if args.experiments:
        experiments(joints)
    else:
        show_one(joints, np.array(args.target) / 1000, args.lam)


if __name__ == "__main__":
    main()
