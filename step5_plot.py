"""
Step 5b — Plot measured vs predicted wrist positions from the step 5 logs.  No hardware needed.

Compares two sets of joint offsets on the same nine ruler measurements:
  by hand   shoulder_lift / elbow_flex offsets from step 4c (the zero pose set by eye)
  fitted    offsets from the step 5 Gauss-Newton fit (urdf/joint_map.json), fitted on poses 1-6 ONLY
Poses 7-9 were measured after the fit, so they are a real test of it.

Heights are measured from the table, the URDF from its base frame, so each set needs a table height z0:
  fitted    z0 from the fit on poses 1-6
  by hand   the z0 that suits it best over all nine poses (this favours the hand offsets)

Usage (conda activate lerobot first):
  python step5_plot.py
Writes results/step05/fk_error.png
"""
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from step4a_read_urdf import load_urdf
from step5_fk_check import JOINTS, fit_offsets, to_urdf_deg, wrist_point

HERE = Path(__file__).parent
FIT_LOG = HERE / "logs/step5_20261226_141710_corrected.csv"
NEW_LOG = HERE / "logs/step5_20261226_143107.csv"
HAND_LOG = HERE / "logs/step4c_20261214_191842.csv"
OUT = HERE / "results/step05/fk_error.png"

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
HAND_COL, FIT_COL = "#f47230", "#257de0"


def load(path):
    with open(path) as f:
        return [dict(q_ours={j: float(r[f"{j}_ours_deg"]) for j in JOINTS},
                     h_meas=float(r["h_meas_mm"]), d_meas=float(r["d_meas_mm"])) for r in csv.DictReader(f)]


def predict(joints, jmap, poses, offsets):
    """Predicted (d, h) of the wrist_flex axis in mm, h above the URDF base frame."""
    return np.array([wrist_point(joints, to_urdf_deg(P["q_ours"], jmap, offsets))[:2] for P in poses])


def report(name, err):
    n = np.linalg.norm(err, axis=1)
    print(f"  {name:22} mean {n.mean():5.1f}   max {n.max():5.1f}   rms {np.sqrt(np.mean(n**2)):5.1f} mm"
          f"   mean (d, h) = ({err[:, 0].mean():+.1f}, {err[:, 1].mean():+.1f})")


def main():
    joints, _ = load_urdf()
    jmap = json.loads((HERE / "urdf/joint_map.json").read_text())["joints"]
    fit_poses, new_poses = load(FIT_LOG), load(NEW_LOG)
    poses, n_fit = fit_poses + new_poses, len(fit_poses)
    meas = np.array([[P["d_meas"], P["h_meas"]] for P in poses])

    (o_lift, o_elbow, z0), _, _ = fit_offsets(joints, jmap, fit_poses)
    with open(HAND_LOG) as f:
        zero = next(r for r in csv.DictReader(f) if r["capture"] == "zero_pose")
    hand = {j: float(zero[j]) for j in ("shoulder_lift", "elbow_flex")}

    fitted = predict(joints, jmap, poses, {"shoulder_lift": o_lift, "elbow_flex": o_elbow}) + [0, z0]
    by_hand = predict(joints, jmap, poses, hand)
    by_hand[:, 1] += np.mean(meas[:, 1] - by_hand[:, 1])
    e_fit, e_hand = meas - fitted, meas - by_hand

    print(f"fit on poses 1-{n_fit}: shoulder_lift {o_lift:+.2f} deg, elbow_flex {o_elbow:+.2f} deg, z0 {z0:+.1f} mm")
    print("position error, measured - predicted:")
    report("by hand, all poses", e_hand)
    report("by hand, new poses", e_hand[n_fit:])
    report("fitted, poses 1-6", e_fit[:n_fit])
    report("fitted, new poses", e_fit[n_fit:])

    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9, 5))

    # left: where the wrist was, and where each set of offsets says it was
    for pred, col, name in ((by_hand, HAND_COL, "predicted, offsets by hand"),
                            (fitted, FIT_COL, "predicted, fitted offsets")):
        for m, p in zip(meas, pred):
            ax.plot([m[0], p[0]], [m[1], p[1]], color=col, lw=1.2, zorder=2)
        ax.plot(*pred.T, "o", ms=8, mfc="white", mec=col, mew=1.8, label=name, zorder=3)
    ax.plot(*meas.T, "o", ms=5, color=INK, label="measured (ruler)", zorder=4)
    for i, m in enumerate(meas, 1):
        shift = {3: (3, 11), 5: (11, 0)}.get(i, (-11, 0))     # keep the number clear of the other markers
        ax.annotate(str(i), m, xytext=shift, textcoords="offset points", ha="center", va="center", color=INK)
    ax.set(xlabel="distance d from the pan axis [mm]", ylabel="height h above the table [mm]",
           title="Wrist position in nine poses", xlim=(20, 300), ylim=(0, 385))
    ax.set_aspect("equal")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=8, frameon=False)

    # right: the same errors, magnified
    for err, col, name in ((e_hand, HAND_COL, "by hand"), (e_fit, FIT_COL, "fitted")):
        bx.plot(*err[:n_fit].T, "o", ms=8, color=col, mec="white", label=f"{name}, poses 1-{n_fit}")
        bx.plot(*err[n_fit:].T, "D", ms=8, color=col, mec="white", label=f"{name}, new poses 7-{len(poses)}")
    bx.axhline(0, color=MUTED, lw=0.8, zorder=1)
    bx.axvline(0, color=MUTED, lw=0.8, zorder=1)
    bx.set(xlabel="error in d [mm]", ylabel="error in h [mm]", title="Error (measured - predicted)",
           xlim=(-40, 40), ylim=(-40, 40))
    bx.set_aspect("equal")
    bx.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8, frameon=False)

    for a in (ax, bx):
        a.grid(color=GRID, lw=0.7)
        a.set_axisbelow(True)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
