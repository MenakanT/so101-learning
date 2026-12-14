"""
Step 3a — Plot q_target vs q_actual (and error, load) from step 2 logs. No hardware needed.

For each log:
  1) commanded vs measured angle of the moving joint (phases shaded)
  2) tracking error  e = q_cmd - q_meas
  3) load (% of max torque); in --hold-others logs also the held joints that did any work
and a summary of the numbers we derived by hand in step 2:
  ramp lag split into v/K and gravity sag (out/back average),  hold error,  friction f = (a+b)/2, gravity g = |a-b|/2
  where a, b = mean |load| on the out and back ramps.

Usage (conda activate lerobot first):
  python step3_plot.py logs/step2_wrist_roll_20261208_203719.csv     # one log
  python step3_plot.py logs/step2_*.csv                             # all of them
  python step3_plot.py logs/step2_*.csv --show                      # also open windows
PNGs go to results/step03/<log name>.png
"""
import argparse, csv
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
OUT_DIR = Path(__file__).parent / "results" / "step03"
SKIP_S = 0.2   # ignore the first 0.2 s of each ramp (start-up transient, ~2 time constants)


def load_log(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    cols = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    d = {k: v.astype(float) for k, v in cols.items() if k != "phase"}
    d["phase"] = cols["phase"]
    return d


def joint_from_name(path):
    stem = Path(path).stem  # step2_<joint>[_solo|_hold]_<date>_<time>
    return next(j for j in JOINTS if f"step2_{j}_" in stem + "_")


def analyse(d):
    """Split each phase into ramp / hold samples and compute the step 2 numbers."""
    t, cmd = d["t_s"], d["q_cmd_deg"]
    dt = np.median(np.diff(t))
    dcmd = np.r_[0.0, np.diff(cmd)]
    moving = np.abs(dcmd) > 1e-6
    res = {}
    for ph in ("out", "back"):
        in_ph = d["phase"] == ph
        ramp = in_ph & moving
        hold = in_ph & ~moving
        if ramp.any():
            t_start = t[ramp][0]
            steady = ramp & (t >= t_start + SKIP_S)
            if steady.sum() < 5:          # short ramp (5 deg moves): keep everything
                steady = ramp
            v = np.median(np.abs(dcmd[ramp])) / dt          # deg/s actually commanded
            e = d["err_deg"][steady].mean()
            direction = np.sign(np.median(dcmd[ramp]))      # +1 or -1
            res[ph] = dict(
                v=v, ramp_err=e, lag=e * direction,         # lag > 0 = joint trails behind the command
                K=v / abs(e) if abs(e) > 1e-3 else np.nan,
                ramp_load=np.abs(d["load_pct"][steady]).mean(),
                hold_err=d["err_deg"][hold][-1] if hold.any() else np.nan,
                hold_load=d["load_pct"][hold][-1] if hold.any() else np.nan,
            )
    if "out" in res and "back" in res:
        a, b = res["out"]["ramp_load"], res["back"]["ramp_load"]
        res["friction"] = (a + b) / 2
        res["gravity"] = abs(a - b) / 2
        res["harder"] = "out" if a > b else "back"
        # Same trick for the lag: lag = v/K +- sag (gravity adds lag one way, removes it the other)
        la, lb = res["out"]["lag"], res["back"]["lag"]
        res["lag_dyn"] = (la + lb) / 2                   # the part due to the controller: v/K
        res["lag_sag"] = abs(la - lb) / 2                # the part due to the steady load (gravity)
        res["K_split"] = res["out"]["v"] / res["lag_dyn"] if res["lag_dyn"] > 1e-3 else np.nan
    return res


def plot(path, d, joint, res):
    t = d["t_s"]
    fig, ax = plt.subplots(3, 1, sharex=True, figsize=(10, 8))
    fig.suptitle(Path(path).name, fontsize=11)

    # shade phases: ramps light, holds lighter
    dcmd = np.r_[0.0, np.diff(d["q_cmd_deg"])]
    for a in ax:
        for ph, col in (("out", "tab:blue"), ("back", "tab:orange")):
            m = d["phase"] == ph
            if m.any():
                a.axvspan(t[m][0], t[m][-1], color=col, alpha=0.07, lw=0)

    # 1) commanded vs measured
    ax[0].plot(t, d["q_goal_deg"], "k:", lw=1, label="goal (phase target)")
    ax[0].plot(t, d["q_cmd_deg"], lw=1.8, label="q_cmd (ramped command)")
    ax[0].plot(t, d["q_meas_deg"], lw=1.8, label="q_meas (encoder)")
    ax[0].set_ylabel(f"{joint} [deg]")
    ax[0].legend(loc="best", fontsize=8)

    # 2) tracking error, with the ramp-lag level marked
    ax[1].plot(t, d["err_deg"], color="tab:red", lw=1.5)
    ax[1].axhline(0, color="k", lw=0.6)
    for ph in ("out", "back"):
        if ph in res:
            ax[1].axhline(res[ph]["ramp_err"], color="tab:red", ls="--", lw=0.8)
    ax[1].set_ylabel("error = cmd - meas [deg]")

    # 3) load: moving joint, plus held joints that did something
    ax[2].plot(t, d["load_pct"], lw=1.8, label=joint)
    for j in JOINTS:
        col = f"{j}_load_pct"
        if j != joint and col in d and np.abs(d[col]).max() >= 1.0:
            ax[2].plot(t, d[col], lw=1, ls="--", label=f"{j} (held)")
    ax[2].axhline(0, color="k", lw=0.6)
    ax[2].set_ylabel("load [% max torque]")
    ax[2].set_xlabel("time [s]")
    ax[2].legend(loc="best", fontsize=8)

    # numbers in a text box
    lines = []
    for ph in ("out", "back"):
        if ph in res:
            r = res[ph]
            lines.append(f"{ph:4}: v={r['v']:.1f} deg/s  lag={r['ramp_err']:+.2f} deg  K={r['K']:.1f} 1/s  "
                         f"|load|={r['ramp_load']:.1f}%  hold err={r['hold_err']:+.2f} deg")
    if "friction" in res:
        lines.append(f"friction ~{res['friction']:.1f}%   gravity ~{res['gravity']:.1f}% "
                     f"(harder direction: {res['harder']})")
        lines.append(f"lag = v/K +- sag:  v/K = {res['lag_dyn']:.2f} deg -> K = {res['K_split']:.1f} 1/s,  "
                     f"sag = {res['lag_sag']:.2f} deg")
    # stats go under the plots so they never cover the data
    fig.text(0.01, 0.005, "\n".join(lines), fontsize=8, family="monospace", va="bottom")
    fig.tight_layout(rect=(0, 0.02 + 0.022 * len(lines), 1, 1))
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+", help="step2 CSV files")
    ap.add_argument("--show", action="store_true", help="open the figures as well as saving PNGs")
    args = ap.parse_args()
    if not args.show:
        matplotlib.use("Agg")  # no window needed, just files

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"{'log':48} {'v':>5} {'lag out':>8} {'lag back':>8} {'K':>5} {'sag':>5} "
          f"{'hold out':>8} {'hold back':>9} {'fric%':>6} {'grav%':>6}")
    for p in args.logs:
        d = load_log(p)
        joint = joint_from_name(p)
        res = analyse(d)
        fig = plot(p, d, joint, res)
        out_png = OUT_DIR / (Path(p).stem + ".png")
        fig.savefig(out_png, dpi=120)
        if not args.show:
            plt.close(fig)
        o, b = res.get("out", {}), res.get("back", {})
        print(f"{Path(p).stem:48} {o.get('v', np.nan):5.1f} {o.get('lag', np.nan):8.2f} "
              f"{b.get('lag', np.nan):8.2f} {res.get('K_split', np.nan):5.1f} {res.get('lag_sag', np.nan):5.2f} "
              f"{o.get('hold_err', np.nan):8.2f} {b.get('hold_err', np.nan):9.2f} "
              f"{res.get('friction', np.nan):6.1f} {res.get('gravity', np.nan):6.1f}")
    print(f"\nPNGs in {OUT_DIR}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
