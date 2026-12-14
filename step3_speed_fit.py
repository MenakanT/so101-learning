"""
Step 3b — Speed sweep: does the ramp lag grow with speed?  No hardware (reads step 2 logs).

For each log, lag = how far the joint trails the command along its direction of motion,
averaged over the steady part of the out and back ramps (gravity cancels in the average).
Then fit a straight line  lag = c0 + c1 * v  with least squares and compare two models:

  Model A  q_dot = K * e            ->  lag = v / K            (line through zero, c0 = 0)
  Model B  k * e = f + b * v        ->  lag = f/k + (b/k) * v  (c0 = f/k: the friction part)

Also: P stiffness k from the ramps (load = k * err), and c0 * k as the friction it implies.

Usage (conda activate lerobot first):
  python step3_speed_fit.py logs/step2_wrist_roll_*.csv
Writes results/step03/speed_fit_<joint>.png and .csv
"""
import argparse, csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from step3_plot import OUT_DIR, analyse, joint_from_name, load_log, SKIP_S


def ramp_samples(d):
    """err and load on the steady part of all ramps (for the stiffness fit)."""
    t, cmd = d["t_s"], d["q_cmd_deg"]
    dcmd = np.r_[0.0, np.diff(cmd)]
    keep = np.zeros(len(t), bool)
    for ph in ("out", "back"):
        ramp = (d["phase"] == ph) & (np.abs(dcmd) > 1e-6)
        if ramp.any():
            keep |= ramp & (t >= t[ramp][0] + SKIP_S)
    return d["err_deg"][keep], d["load_pct"][keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    args = ap.parse_args()

    rows, errs, loads = [], [], []
    for p in args.logs:
        d = load_log(p)
        res = analyse(d)
        if "lag_dyn" not in res:
            print(f"skip {p}: needs both an out and a back ramp")
            continue
        e, l = ramp_samples(d)
        errs.append(e); loads.append(l)
        rows.append(dict(log=Path(p).stem, joint=joint_from_name(p), v=res["out"]["v"],
                         lag_out=res["out"]["lag"], lag_back=res["back"]["lag"],
                         lag=res["lag_dyn"], sag=res["lag_sag"], friction=res["friction"]))
    if not rows:
        raise SystemExit("no usable logs")
    joints = {r["joint"] for r in rows}
    if len(joints) > 1:
        raise SystemExit(f"mix of joints {joints}: fit one joint at a time")
    joint = joints.pop()
    rows.sort(key=lambda r: r["v"])

    v = np.array([r["v"] for r in rows])
    lag = np.array([r["lag"] for r in rows])
    print(f"{'v [deg/s]':>9} {'lag out':>8} {'lag back':>9} {'lag avg':>8} {'|load|':>7}   log")
    for r in rows:
        print(f"{r['v']:9.1f} {r['lag_out']:8.2f} {r['lag_back']:9.2f} {r['lag']:8.2f} "
              f"{r['friction']:6.1f}%   {r['log']}")

    # P stiffness: load = k * err over all steady ramp samples (sign: load opposes err)
    E, L = np.concatenate(errs), np.concatenate(loads)
    k = abs(np.polyfit(E, L, 1)[0])
    print(f"\nP stiffness from ramps: k = {k:.2f} % per deg  ({len(E)} samples)")

    if len(set(np.round(v, 1))) < 2:
        print("Need at least 2 different speeds for the line fit. Run more speeds.")
        return

    # Least squares line  lag = c0 + c1 v   (np.polyfit returns [slope, intercept])
    c1, c0 = np.polyfit(v, lag, 1)
    pred = c0 + c1 * v
    rms_B = np.sqrt(np.mean((lag - pred) ** 2))
    # Model A: best line THROUGH ZERO, lag = v / K  ->  1/K = sum(v*lag) / sum(v^2)
    invK = np.sum(v * lag) / np.sum(v * v)
    rms_A = np.sqrt(np.mean((lag - invK * v) ** 2))

    print(f"\nModel A (through zero): lag = v / {1/invK:.1f}          rms misfit {rms_A:.3f} deg")
    print(f"Model B (free line):    lag = {c0:.2f} + {c1:.4f} * v    rms misfit {rms_B:.3f} deg")
    print(f"  intercept c0 = {c0:.2f} deg  -> friction it implies: c0 * k = {c0 * k:.1f} % "
          f"(measured |load| on ramps: {np.mean([r['friction'] for r in rows]):.1f} %)")
    print(f"  slope c1 = {c1 * 1000:.1f} ms  (extra lag per deg/s; Model A would say 1/K = {invK * 1000:.0f} ms)")

    # plot
    fig, ax = plt.subplots(figsize=(7, 5))
    vv = np.linspace(0, v.max() * 1.1, 50)
    ax.plot(v, lag, "ko", ms=7, label="measured (out/back average)")
    ax.errorbar(v, lag, yerr=[r["sag"] for r in rows], fmt="none", ecolor="gray", capsize=3,
                label="± gravity sag (half of out/back difference)")
    ax.plot(vv, invK * vv, "--", label=f"Model A: lag = v/K, K = {1/invK:.1f} 1/s  (rms {rms_A:.2f})")
    ax.plot(vv, c0 + c1 * vv, "-", label=f"Model B: lag = {c0:.2f} + {c1*1000:.0f} ms · v  (rms {rms_B:.2f})")
    ax.set_xlim(0, None); ax.set_ylim(0, None)
    ax.set_xlabel("commanded speed v [deg/s]")
    ax.set_ylabel("ramp lag [deg]")
    ax.set_title(f"{joint}: ramp lag vs speed")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png = OUT_DIR / f"speed_fit_{joint}.png"
    fig.savefig(png, dpi=120)
    with open(OUT_DIR / f"speed_fit_{joint}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"\nSaved {png} (+ .csv)")


if __name__ == "__main__":
    main()
