"""
Step 5 — Forward kinematics, checked against a ruler.

FK:  T_tool(q) = product of the URDF joint transforms (step4b.forward_frames),
     fed with q_urdf = sign * (q_ours - offset)  (step 4c, urdf/joint_map.json).

Measured point: the wrist_flex servo horn screw (it lies ON the wrist_flex axis, and its position
depends only on shoulder_lift and elbow_flex). Per pose you measure, with the arm pointing straight
forward (pan ~ 0):
  h = height of the screw above the table [mm]
  d = horizontal distance from the pan axis (centre of the base turntable) to the screw,
      measured along the arm's forward direction [mm]
Then a Gauss-Newton fit finds o_lift, o_elbow and z0 (table -> URDF base frame height).

Per pose:  arm LIMP -> you position it -> Enter -> torque HOLDS the present position
           (goal = present, Torque_Limit capped, no motion commanded) -> you measure and type
           "h d" -> angles are read -> torque OFF.
Ctrl+C at any time: torque off, Torque_Limit restored.

Usage (conda activate lerobot first):
  python step5_fk_check.py              # 4-6 poses, then 'q' to finish and fit
  python step5_fk_check.py --torque 40  # more holding torque if a pose sags a lot (max 50)
Logs: logs/step5_<time>.csv
"""
import argparse, csv, json, select, sys, time
from datetime import datetime
from pathlib import Path

import draccus
import numpy as np
from lerobot.motors import Motor, MotorCalibration, MotorNormMode, SerialMotorsBus

from step4a_read_urdf import load_urdf
from step4b_frames import forward_frames

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
HOLD = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]  # gripper stays limp
PORT = "/dev/so101_follower"
CAL_PATH = Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower/junior.json"
HERE = Path(__file__).parent
DEG_PER_TICK = 360.0 / 4095
MAX_TORQUE_PCT = 50
MAX_TEMP_C, MIN_VOLT_V = 55, 4.5
HOLD_TIMEOUT_S = 180     # torque is released automatically if you take longer than this
RETRIES = 2


# ---------------- kinematics (no hardware) ----------------
def to_urdf_deg(q_ours, jmap, override=None):
    """q_urdf = sign * (q_ours - offset); override = {joint: offset} replaces map offsets."""
    out = {}
    for j in JOINTS[:5]:
        s = jmap[j]["sign"] or 1
        o = (override or {}).get(j, jmap[j]["offset_deg"])
        out[j] = s * (q_ours[j] - o)
    return out


def wrist_point(joints, q_urdf_deg):
    """FK for the measured point: (d, h) of the wrist_flex axis, in mm.
    d = forward distance from the pan axis along the arm direction, h = height above base frame z=0."""
    q = {j: np.radians(v) for j, v in q_urdf_deg.items()}
    F = forward_frames(joints, q)
    p = F["wrist_flex"][:3, 3] * 1000
    c = F["shoulder_pan"][:3, 3] * 1000                       # pan axis passes through here
    pan = q["shoulder_pan"]
    u = np.array([np.cos(pan), -np.sin(pan)])                 # +pan = clockwise from above
    return float((p[:2] - c[:2]) @ u), float(p[2]), F


def planar_model(joints):
    """Closed-form planar FK, with link vectors taken from the zero pose (cross-check of the matrices)."""
    F0 = forward_frames(joints, {})
    P = {n: F0[n][:3, 3] * 1000 for n in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex")}
    fu = lambda v: np.array([v[0], v[2]])                     # (forward, up) at pan = 0
    p_lift = fu(P["shoulder_lift"] - P["shoulder_pan"]) + [0, P["shoulder_pan"][2]]
    a = fu(P["elbow_flex"] - P["shoulder_lift"])
    b = fu(P["wrist_flex"] - P["elbow_flex"])

    def R(phi, v):   # tip "forward" by phi
        return np.array([v[0] * np.cos(phi) + v[1] * np.sin(phi), -v[0] * np.sin(phi) + v[1] * np.cos(phi)])

    def f(q_lift_deg, q_elbow_deg):
        t1, t2 = np.radians(q_lift_deg), np.radians(q_elbow_deg)
        return p_lift + R(t1, a) + R(t1 + t2, b)
    return f, a, b


def fit_offsets(joints, jmap, poses, iters=20):
    """Gauss-Newton on x = [o_lift, o_elbow, z0]:  r_i = measured - model.  Jacobian by finite differences."""
    def residuals(x):
        r = []
        for P in poses:
            qu = to_urdf_deg(P["q_ours"], jmap, {"shoulder_lift": x[0], "elbow_flex": x[1]})
            d, h, _ = wrist_point(joints, qu)
            r += [P["h_meas"] - (h + x[2]), P["d_meas"] - d]
        return np.array(r)

    x = np.array([jmap["shoulder_lift"]["offset_deg"], jmap["elbow_flex"]["offset_deg"], 0.0])
    for _ in range(iters):
        r = residuals(x)
        J = np.zeros((len(r), 3))
        for k, eps in enumerate((1e-3, 1e-3, 1e-3)):
            dx = np.zeros(3); dx[k] = eps
            J[:, k] = (residuals(x + dx) - r) / eps
        step = np.linalg.lstsq(J, -r, rcond=None)[0]           # J step = -r  (least squares)
        x = x + step
        if np.abs(step).max() < 1e-6:
            break
    return x, residuals(x), J


def rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


# ---------------- hardware helpers ----------------
def read_deg(bus, cal, n=1):
    acc = []
    for _ in range(n):
        raw = bus.sync_read("Present_Position", normalize=False)
        acc.append({j: (raw[j] - (cal[j].range_min + cal[j].range_max) / 2) * DEG_PER_TICK for j in JOINTS})
        if n > 1:
            time.sleep(0.02)
    return {j: float(np.mean([a[j] for a in acc])) for j in JOINTS}


def stdin_line(timeout):
    if select.select([sys.stdin], [], [], timeout)[0]:
        return sys.stdin.readline()
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--torque", type=float, default=30, help="holding Torque_Limit in %% (max 50)")
    args = ap.parse_args()
    if not 5 <= args.torque <= MAX_TORQUE_PCT:
        sys.exit(f"--torque must be 5..{MAX_TORQUE_PCT}")

    joints, _ = load_urdf()
    jmap = json.loads((HERE / "urdf" / "joint_map.json").read_text())["joints"]
    mid = {j: 0.0 for j in JOINTS[:5]}                         # hypothesis: URDF zero = our mid-range

    # Offline cross-check: matrix FK vs closed-form planar FK
    f_planar, a, b = planar_model(joints)
    worst = 0.0
    for ql, qe in [(0, 0), (30, -30), (-40, 70), (60, 20), (-80, 95)]:
        d, h, _ = wrist_point(joints, {"shoulder_pan": 0, "shoulder_lift": ql, "elbow_flex": qe,
                                       "wrist_flex": 0, "wrist_roll": 0})
        worst = max(worst, np.abs(np.array([d, h]) - f_planar(ql, qe)).max())
    print(f"Planar model: upper arm a = {np.round(a, 1)} mm, forearm b = {np.round(b, 1)} mm (forward, up)")
    print(f"Check matrix FK == closed-form planar FK: max diff {worst:.1e} mm\n")

    with open(CAL_PATH) as f:
        cal = draccus.load(dict[str, MotorCalibration], f)
    motors = {j: Motor(i + 1, "sts3215", MotorNormMode.DEGREES) for i, j in enumerate(JOINTS)}
    bus = SerialMotorsBus(port=PORT, motors=motors, calibration=cal)
    log_path = HERE / "logs" / f"step5_{datetime.now():%Y%m%d_%H%M%S}.csv"
    log_path.parent.mkdir(exist_ok=True)

    poses, power_up_limit = [], {}
    torque_on = False
    bus.connect()
    try:
        bus.disable_torque()
        for j in HOLD:
            power_up_limit[j] = bus.read("Max_Torque_Limit", j, normalize=False, num_retry=RETRIES)
        torque_raw = int(args.torque * 10)

        print("Arm is LIMP. For each pose: point the arm straight forward (pan ~ 0), put the wrist_flex")
        print("screw somewhere new (high/low, near/far), keep your hand near it, press Enter to HOLD.")
        print("Type 'q' + Enter (instead of Enter) when you have 4-6 poses.\n")
        while True:
            # 1) limp: live readout until Enter
            while True:
                q = read_deg(bus, cal)
                d1, h1, _ = wrist_point(joints, to_urdf_deg(q, jmap))
                d0, h0, _ = wrist_point(joints, to_urdf_deg(q, jmap, mid))
                sys.stdout.write(f"\rpan {q['shoulder_pan']:6.1f}  lift {q['shoulder_lift']:6.1f}  "
                                 f"elb {q['elbow_flex']:6.1f} | FK d,h: map {d1:5.0f} {h1:5.0f}  "
                                 f"mid {d0:5.0f} {h0:5.0f} mm   ")
                sys.stdout.flush()
                line = stdin_line(0.1)
                if line is not None:
                    break
            if line.strip().lower() == "q":
                print()
                break
            if abs(q["shoulder_pan"] - jmap["shoulder_pan"]["offset_deg"]) > 5:
                print("\n  pan is more than 5 deg off straight-ahead: d would be measured at an angle. Re-aim.")
                continue

            # 2) hold: goal = present position, capped torque, then torque on
            raw = bus.sync_read("Present_Position", normalize=False)
            for j in HOLD:
                bus.write("Torque_Limit", j, torque_raw, normalize=False, num_retry=RETRIES)
                bus.write("Goal_Position", j, int(raw[j]), normalize=False, num_retry=RETRIES)
            bus.enable_torque(HOLD, num_retry=RETRIES)
            torque_on = True
            for j in HOLD:
                bus.write("Torque_Limit", j, torque_raw, normalize=False, num_retry=RETRIES)
            print(f"\n  HOLDING (Torque_Limit {args.torque:.0f} %). Measure the wrist_flex screw, then type"
                  f"  h d  in mm (e.g. '245 180'), blank = skip:")

            # 3) wait for the numbers, watching temperature/voltage; auto-release on timeout
            t0, text = time.time(), None
            while text is None:
                text = stdin_line(0.5)
                temps = bus.sync_read("Present_Temperature", HOLD, normalize=False)
                volts = bus.sync_read("Present_Voltage", HOLD, normalize=False)
                if max(temps.values()) > MAX_TEMP_C or min(volts.values()) / 10 < MIN_VOLT_V:
                    print(f"  !! releasing: temp {max(temps.values())} C / voltage {min(volts.values())/10:.1f} V")
                    text = ""
                elif time.time() - t0 > HOLD_TIMEOUT_S:
                    print(f"  !! releasing after {HOLD_TIMEOUT_S} s without input")
                    text = ""
            q = read_deg(bus, cal, n=25)                      # angles AT the measured moment (sag included)
            loads = bus.sync_read("Present_Load", HOLD, normalize=False)
            bus.disable_torque(HOLD, num_retry=3)
            torque_on = False

            try:
                h_meas, d_meas = (float(v) for v in text.split())
            except ValueError:
                print("  skipped (torque off).\n")
                continue
            qu = to_urdf_deg(q, jmap)
            d1, h1, _ = wrist_point(joints, qu)
            d0, h0, _ = wrist_point(joints, to_urdf_deg(q, jmap, mid))
            poses.append(dict(q_ours=q, h_meas=h_meas, d_meas=d_meas, d_map=d1, h_map=h1, d_mid=d0, h_mid=h0,
                              loads={j: loads[j] / 10 for j in HOLD}))
            print(f"  pose {len(poses)}: measured h {h_meas:.0f} d {d_meas:.0f} | FK map h {h1:.0f} d {d1:.0f}"
                  f" | FK mid h {h0:.0f} d {d0:.0f}   (lift load {loads['shoulder_lift']/10:.0f} %). Torque off.\n")
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        torque_off_ok = True
        try:
            bus.disable_torque(HOLD, num_retry=3)
        except Exception as e:
            torque_off_ok = False
            print(f"!! could not disable torque cleanly: {e}  -> unplug follower power")
        if torque_off_ok and power_up_limit:
            for j, lim in power_up_limit.items():
                try:
                    bus.write("Torque_Limit", j, lim, normalize=False, num_retry=RETRIES)
                except Exception as e:
                    print(f"!! could not restore Torque_Limit on {j}: {e} (power-cycle before teleop)")
            print("Torque off, Torque_Limit restored.")
        bus.disconnect(disable_torque=True)
        if poses:
            with open(log_path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["pose"] + [f"{j}_ours_deg" for j in JOINTS] + ["h_meas_mm", "d_meas_mm",
                           "h_fk_map_mm", "d_fk_map_mm", "h_fk_mid_mm", "d_fk_mid_mm"]
                           + [f"{j}_load_pct" for j in HOLD])
                for i, P in enumerate(poses, 1):
                    w.writerow([i] + [f"{P['q_ours'][j]:.3f}" for j in JOINTS]
                               + [f"{P[k]:.1f}" for k in ("h_meas", "d_meas", "h_map", "d_map", "h_mid", "d_mid")]
                               + [f"{P['loads'][j]:.1f}" for j in HOLD])
            print(f"Log: {log_path}")

    if not poses:
        return
    # ---------------- analysis ----------------
    print(f"\n{'pose':>4} {'lift':>6} {'elbow':>6} | {'h meas':>6} {'d meas':>6} | {'map: dh':>7} {'dd':>5} |"
          f" {'mid: dh':>7} {'dd':>5}   (errors = measured - FK, mm; h errors include the unknown table offset z0)")
    for i, P in enumerate(poses, 1):
        print(f"{i:4d} {P['q_ours']['shoulder_lift']:6.1f} {P['q_ours']['elbow_flex']:6.1f} | {P['h_meas']:6.0f} "
              f"{P['d_meas']:6.0f} | {P['h_meas']-P['h_map']:7.1f} {P['d_meas']-P['d_map']:5.1f} | "
              f"{P['h_meas']-P['h_mid']:7.1f} {P['d_meas']-P['d_mid']:5.1f}")
    for name, kh, kd in (("joint_map.json", "h_map", "d_map"), ("all offsets 0 (mid-range)", "h_mid", "d_mid")):
        dh = np.array([P["h_meas"] - P[kh] for P in poses]); dd = np.array([P["d_meas"] - P[kd] for P in poses])
        print(f"  {name:28}: d rms {rms(dd):5.1f} mm;  h rms after removing mean z0 ({dh.mean():+.1f}) "
              f"{rms(dh - dh.mean()):5.1f} mm")

    if len(poses) >= 3:
        x, r, J = fit_offsets(joints, jmap, poses)
        sv = np.linalg.svd(J, compute_uv=False)
        print(f"\nGauss-Newton fit over {len(poses)} poses ({2*len(poses)} equations, 3 unknowns):")
        print(f"  o_lift  = {x[0]:+6.1f} deg   (4c by hand: {jmap['shoulder_lift']['offset_deg']:+.1f})")
        print(f"  o_elbow = {x[1]:+6.1f} deg   (4c by hand: {jmap['elbow_flex']['offset_deg']:+.1f})")
        print(f"  z0      = {x[2]:+6.1f} mm    (table -> URDF base frame z = 0)")
        print(f"  residual rms {rms(r):.1f} mm (ruler error is ~2-3 mm, so expect about that)")
        print(f"  Jacobian singular values {np.round(sv, 2)} (a tiny one = poses too similar, spread them out)")
    else:
        print("\nNeed at least 3 poses for the offset fit.")


if __name__ == "__main__":
    main()
