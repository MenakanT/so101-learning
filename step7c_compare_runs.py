"""
Step 7c — Compare the two full runs on the real arm.  No hardware needed.

    before   wrist_flex offset 4.57 deg (set by eye in step 4c)
    after    wrist_flex offset 0.48 deg (fitted to the "before" run), so this run is a real test of it

The arm took different shapes in the two runs, so their averages are not quite like for like. The fair check
is at the end: the SAME readings of the "after" run, with each of the two offsets.

Usage (conda activate lerobot first):
  python step7c_compare_runs.py
"""
import numpy as np

from step4a_read_urdf import load_urdf
from step6_jacobian import ARM, tool_position
from step7b_ik_arm import HERE, load, ruler_view, visit_names

RUNS = {"before": (HERE / "logs/step7b_20261227_214318.csv", 4.57),
        "after": (HERE / "logs/step7b_20261227_220517.csv", 0.48)}
ELBOW, WRIST = ARM.index("elbow_flex"), ARM.index("wrist_flex")


def view(rows, name):
    return np.array([[r[f"{name}_{k}_mm"] for k in "hfs"] for r in rows])


def angles(rows, name):
    return np.array([[r[f"{j}_{name}_deg"] for j in ARM] for r in rows])


def model_error(joints, rows, wrist_change):
    """Ruler - FK [mm] at every visit, if the wrist_flex angle were wrist_change [deg] larger."""
    q = angles(rows, "meas")
    q[:, WRIST] += wrist_change
    return view(rows, "ruler") - np.array([ruler_view(joints, tool_position(joints, np.radians(v))) for v in q])


def fit_wrist(joints, rows):
    """The wrist_flex change [deg] that suits the ruler readings best (least squares, by trying them all)."""
    tries = np.arange(-10, 10, 0.01)
    return tries[int(np.argmin([np.sum(model_error(joints, rows, t) ** 2) for t in tries]))]


def show(name, e):
    size = np.linalg.norm(e, axis=1)
    print(f"  {name:22} mean {size.mean():5.1f}   largest {size.max():5.1f} mm   average offset (h, f, s) = "
          + ", ".join(f"{v:+.1f}" for v in e.mean(axis=0)))


def main():
    joints, _ = load_urdf()
    lifted, lowered = [], []
    for run, (path, offset) in RUNS.items():
        rows = load(path)
        target, arrive, fk, ruler = (view(rows, k) for k in ("target", "arrive", "fk", "ruler"))
        print(f"\n{run}: wrist_flex offset {offset} deg, visits {' '.join(visit_names(rows))}")
        show("servo, on arrival", arrive - target)
        show("servo, corrected", fk - target)
        show("model", ruler - fk)
        show("total (ruler)", ruler - target)
        a = np.array([r["label"] == "A" for r in rows])
        print("  three visits to A spread over (h, f, s) = " + ", ".join(f"{v:.1f}" for v in np.ptp(ruler[a], axis=0))
              + " mm by ruler, " + ", ".join(f"{v:.1f}" for v in np.ptp(fk[a], axis=0)) + " mm by encoder")
        print(f"  best wrist_flex offset for this run alone: {offset - fit_wrist(joints, rows):.2f} deg")
        # which way did the elbow have to turn to get here? (a smaller angle lifts the forearm)
        goal, got, meas = (angles(rows, k)[:, ELBOW] for k in ("goal", "arrive", "meas"))
        for i in range(1, len(rows)):                # the elbow angle before the first move is not in the log
            (lifted if goal[i] < meas[i - 1] else lowered).append(got[i] - goal[i])

    print("\nElbow error on arrival, both runs:")
    for name, v in (("lifting", lifted), ("lowering", lowered)):
        print(f"  {name:9} {len(v)} moves: mean {np.mean(v):.1f} deg, from {min(v):.1f} to {max(v):.1f}")

    old, new = RUNS["before"][1], RUNS["after"][1]
    print("\nModel error with each offset, on the same readings:")
    for run, (path, offset) in RUNS.items():
        rows = load(path)
        for name, o in (("old", old), ("new", new)):
            show(f"{run} run, {name} offset", model_error(joints, rows, offset - o))


if __name__ == "__main__":
    main()
