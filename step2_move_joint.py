"""
Step 2 — Command ONE joint of the follower, safely.

Motion: q0 -> q0 + delta (ramped) -> hold -> back to q0 (ramped) -> hold -> torque off.

Two modes:
  default        only the selected joint gets torque; every other joint stays limp.
  --hold-others  every joint gets torque; the others hold their starting position
                 (needed for shoulder_lift / elbow_flex, where a limp neighbour would flop).

Safety layers (applied to EVERY torqued joint):
  1. Torque_Limit (RAM register, 0.1 % units) set low before and after enabling torque.
  2. Software speed cap: q_cmd moves at most v_max*dt per loop (rate limiter).
  3. Joint limits: never command outside [min(lo, q0), max(hi, q0)], where [lo, hi] is the
     calibrated range minus a margin. A joint resting on its stop may only move inward.
  4. Goal_Position = present position BEFORE torque on  -> no jump at enable.
  5. Abort on stall (error too big for too long), saturation (load at the torque limit),
     overheating, or low voltage.
  6. try/finally: Ctrl+C or any crash -> torque disabled (the arm goes limp and drops!).

Usage (conda activate lerobot first):
  python step2_move_joint.py --joint wrist_roll --delta 15 --dry-run   # nothing moves
  python step2_move_joint.py --joint wrist_roll --delta 15
  python step2_move_joint.py --joint shoulder_lift --delta 5 --hold-others --dry-run
"""
import argparse, csv, time
from datetime import datetime
from pathlib import Path

import draccus
from lerobot.motors import Motor, MotorCalibration, MotorNormMode, SerialMotorsBus

TICKS_PER_REV = 4096
DEG_PER_TICK = 360.0 / (TICKS_PER_REV - 1)  # same convention as step 1

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
NEEDS_HOLD = {"shoulder_lift", "elbow_flex"}  # moving these with limp neighbours is unsafe
PORT = "/dev/so101_follower"
CAL_PATH = Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower/junior.json"

# Hard caps: the CLI cannot go above these.
MAX_DELTA_DEG = 30.0
MAX_SPEED_DEG_S = 30.0
MAX_TORQUE_PCT = 50.0

MARGIN_DEG = 5.0          # stay this far inside the calibrated range
STALL_ERR_DEG = 10.0      # |goal - q_meas| above this ...
STALL_TIME_S = 0.5        # ... for this long -> abort
SAT_FRAC = 0.9            # |load| >= 90 % of the torque limit ...
SAT_TIME_S = 0.25         # ... for this long -> abort (blocked joint)
MAX_TEMP_C = 55
MIN_VOLT_V = 4.5
RETRIES = 2               # extra tries for one-off setup writes (a dropped packet is not a fault)


def deg_to_ticks(d):
    return d / DEG_PER_TICK


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joint", choices=JOINTS, required=True)
    ap.add_argument("--delta", type=float, default=10.0, help="deg, signed")
    ap.add_argument("--speed", type=float, default=10.0, help="deg/s cap")
    ap.add_argument("--torque", type=float, default=30.0, help="%% of max torque, every torqued joint")
    ap.add_argument("--hold", type=float, default=1.0, help="s to hold at each end")
    ap.add_argument("--hz", type=float, default=50.0)
    ap.add_argument("--hold-others", action="store_true", help="torque all joints; others hold still")
    ap.add_argument("--dry-run", action="store_true", help="read + plan only, torque stays off")
    args = ap.parse_args()

    if abs(args.delta) > MAX_DELTA_DEG:
        raise SystemExit(f"|delta| must be <= {MAX_DELTA_DEG} deg")
    if not 0 < args.speed <= MAX_SPEED_DEG_S:
        raise SystemExit(f"speed must be in (0, {MAX_SPEED_DEG_S}] deg/s")
    if not 0 < args.torque <= MAX_TORQUE_PCT:
        raise SystemExit(f"torque must be in (0, {MAX_TORQUE_PCT}] %")
    if args.joint in NEEDS_HOLD and not args.hold_others:
        raise SystemExit(f"{args.joint} needs --hold-others (limp neighbours would flop).")

    with open(CAL_PATH) as f:
        cal = draccus.load(dict[str, MotorCalibration], f)
    motors = {
        j: Motor(i + 1, "sts3215", MotorNormMode.RANGE_0_100 if j == "gripper" else MotorNormMode.DEGREES)
        for i, j in enumerate(JOINTS)
    }
    bus = SerialMotorsBus(port=PORT, motors=motors, calibration=cal)

    J = args.joint
    torqued = list(JOINTS) if args.hold_others else [J]
    mid = {j: (cal[j].range_min + cal[j].range_max) / 2.0 for j in JOINTS}
    margin = deg_to_ticks(MARGIN_DEG)
    lo, hi = cal[J].range_min + margin, cal[J].range_max - margin   # safe band in ticks

    def to_deg(j, ticks):
        return (ticks - mid[j]) * DEG_PER_TICK

    dt = 1.0 / args.hz
    step_max = deg_to_ticks(args.speed) * dt               # ticks per loop
    torque_raw = int(round(args.torque * 10))               # 0.1 % units
    sat_load = SAT_FRAC * args.torque                       # % load that counts as saturated

    mode = "hold" if args.hold_others else "solo"
    log_path = Path(__file__).parent / "logs" / f"step2_{J}_{mode}_{datetime.now():%Y%m%d_%H%M%S}.csv"
    torque_on = False

    bus.connect()
    try:
        bus.disable_torque()  # start from a known state: everything limp

        # ---- pre-flight: read state, check health, plan ----
        volts = bus.sync_read("Present_Voltage", normalize=False)
        temps = bus.sync_read("Present_Temperature", normalize=False)
        raw = bus.sync_read("Present_Position", normalize=False)
        print(f"{'joint':14} {'V':>5} {'T':>4} {'ticks':>6} {'deg':>7}")
        for j in JOINTS:
            print(f"{j:14} {volts[j]/10:5.1f} {temps[j]:4d} {raw[j]:6d} {to_deg(j, raw[j]):7.1f}")
        for j in torqued:
            if volts[j] / 10 < MIN_VOLT_V or temps[j] > MAX_TEMP_C:
                raise SystemExit(f"{j}: voltage too low or motor too hot; not starting.")

        q_start = {j: float(raw[j]) for j in JOINTS}
        q0 = q_start[J]
        # Allowed range: the safe band, widened to include where the joint already is.
        # A joint resting on its stop (outside the band) can only move inward from there.
        lo_eff, hi_eff = min(lo, q0), max(hi, q0)
        if not lo <= q0 <= hi:
            print(f"NOTE: {J} starts outside the safe band [{lo:.0f}, {hi:.0f}] (on its stop?); "
                  "only moves towards the band are allowed.")
        q_target = min(max(q0 + deg_to_ticks(args.delta), lo_eff), hi_eff)
        if abs(q_target - q0) < 1:
            raise SystemExit(f"No room to move {J} by {args.delta:+.1f} deg from here "
                             "(it would leave the safe band). Try the other sign.")
        if abs(q_target - (q0 + deg_to_ticks(args.delta))) > 0.5:
            print(f"NOTE: target clipped to {to_deg(J, q_target):.1f} deg")

        move_time = abs(q_target - q0) / (step_max * args.hz)
        held = [j for j in torqued if j != J]
        print(f"\nPlan: {J} {to_deg(J, q0):.1f} -> {to_deg(J, q_target):.1f} deg -> back, "
              f"{args.speed} deg/s ({step_max:.2f} ticks/loop at {args.hz:.0f} Hz), "
              f"~{move_time:.1f} s each way")
        print(f"Torque ON for: {', '.join(torqued)}  (limit {args.torque:.0f} % each)")
        print(f"Holding still: {', '.join(held) if held else '(none, others limp)'}")
        print(f"Max_Torque_Limit (EEPROM): {bus.read('Max_Torque_Limit', J, normalize=False)/10:.0f} %, "
              f"P gain: {bus.read('P_Coefficient', J, normalize=False)}")
        if args.dry_run:
            print("Dry run: nothing was moved.")
            return

        # ---- arm the joints: torque limit, goal = present, then torque on ----
        raw = bus.sync_read("Present_Position", normalize=False)    # re-read just before enable
        goal = {j: float(raw[j]) for j in torqued}                   # held joints keep these
        if abs(goal[J] - q0) > deg_to_ticks(2):
            raise SystemExit(f"{J} moved {to_deg(J, goal[J]) - to_deg(J, q0):.1f} deg since planning; rerun.")
        for j in torqued:
            bus.write("Torque_Limit", j, torque_raw, normalize=False, num_retry=RETRIES)
            bus.write("Goal_Position", j, int(round(goal[j])), normalize=False, num_retry=RETRIES)
        bus.enable_torque(torqued, num_retry=RETRIES)
        torque_on = True
        for j in torqued:
            bus.write("Torque_Limit", j, torque_raw, normalize=False, num_retry=RETRIES)  # in case enabling reset it
            readback = bus.read("Torque_Limit", j, normalize=False, num_retry=RETRIES)
            if readback != torque_raw:
                raise RuntimeError(f"{j}: Torque_Limit readback {readback} != {torque_raw}; aborting.")
        print(f"Torque ON ({len(torqued)} joint(s)), limit {args.torque:.0f} %. Ctrl+C = limp "
              f"{'(arm will drop: hand under the forearm!)' if args.hold_others else ''}\n")

        # Phases: (name, goal for J in ticks, hold time after reaching it)
        q0 = goal[J]
        phases = [("out", q_target, args.hold), ("back", q0, args.hold)]

        log_path.parent.mkdir(exist_ok=True)
        with open(log_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_s", "phase", "q_goal_deg", "q_cmd_deg", "q_meas_deg", "err_deg", "load_pct"]
                       + [f"{j}_ticks" for j in JOINTS]
                       + [f"{j}_err_deg" for j in JOINTS]
                       + [f"{j}_load_pct" for j in JOINTS])
            q_cmd = q0
            t0 = time.perf_counter()
            next_tick = t0
            stall_since = {j: None for j in torqued}
            sat_since = {j: None for j in torqued}
            k = 0
            for name, phase_goal, hold in phases:
                reached_at = None
                while True:
                    # 1) rate limiter on the moving joint, from the LAST COMMAND
                    if abs(phase_goal - q_cmd) <= step_max:
                        q_cmd = phase_goal    # snap exactly, so `q_cmd == phase_goal` is reliable
                    else:
                        q_cmd += step_max if phase_goal > q_cmd else -step_max
                    q_cmd = min(max(q_cmd, lo_eff), hi_eff)               # joint-limit clip
                    goal[J] = q_cmd
                    bus.sync_write("Goal_Position", {J: int(round(q_cmd))}, normalize=False)
                    # (held joints keep the Goal_Position written before torque-on)

                    # 2) measure all joints
                    raw = bus.sync_read("Present_Position", normalize=False)
                    loads = bus.sync_read("Present_Load", normalize=False)  # signed, 0.1 % units
                    t = time.perf_counter() - t0
                    errs = {j: to_deg(j, goal[j]) - to_deg(j, raw[j]) if j in goal else 0.0
                            for j in JOINTS}
                    lp = {j: loads[j] / 10 for j in JOINTS}
                    w.writerow([f"{t:.4f}", name, f"{to_deg(J, phase_goal):.3f}", f"{to_deg(J, q_cmd):.3f}",
                                f"{to_deg(J, raw[J]):.3f}", f"{errs[J]:.3f}", f"{lp[J]:.1f}"]
                               + [raw[j] for j in JOINTS]
                               + [f"{errs[j]:.3f}" for j in JOINTS]
                               + [f"{lp[j]:.1f}" for j in JOINTS])

                    # 3) safety checks on every torqued joint
                    for j in torqued:
                        if abs(errs[j]) > STALL_ERR_DEG:
                            stall_since[j] = stall_since[j] or t
                            if t - stall_since[j] > STALL_TIME_S:
                                raise RuntimeError(f"STALL on {j}: error {errs[j]:.1f} deg for > "
                                                   f"{STALL_TIME_S} s (load {lp[j]:.0f} %).")
                        else:
                            stall_since[j] = None
                        if abs(lp[j]) >= sat_load:
                            sat_since[j] = sat_since[j] or t
                            if t - sat_since[j] > SAT_TIME_S:
                                raise RuntimeError(f"SATURATED on {j}: load {lp[j]:.0f} % >= "
                                                   f"{SAT_FRAC:.0%} of the {args.torque:.0f} % limit for > "
                                                   f"{SAT_TIME_S} s (err {errs[j]:.1f} deg).")
                        else:
                            sat_since[j] = None
                    if k % 25 == 0:  # every 0.5 s at 50 Hz
                        temps = bus.sync_read("Present_Temperature", torqued, normalize=False)
                        volts = bus.sync_read("Present_Voltage", torqued, normalize=False)
                        for j in torqued:
                            if temps[j] > MAX_TEMP_C or volts[j] / 10 < MIN_VOLT_V:
                                raise RuntimeError(f"Health abort on {j}: {temps[j]} C, {volts[j]/10:.1f} V")
                        line = (f"t={t:5.2f}s {name:4} cmd={to_deg(J, q_cmd):7.2f} meas={to_deg(J, raw[J]):7.2f} "
                                f"err={errs[J]:6.2f} deg load={lp[J]:5.1f}%")
                        if held:
                            jw = max(held, key=lambda j: abs(lp[j]))
                            line += f" | busiest held: {jw} err={errs[jw]:5.2f} load={lp[jw]:5.1f}%"
                        print(line + f" | max {max(temps.values())}C min {min(volts.values())/10:.1f}V")
                    k += 1

                    # 4) phase done once the command reached the goal and we've held long enough
                    if q_cmd == phase_goal and reached_at is None:
                        reached_at = t
                    if reached_at is not None and t - reached_at >= hold:
                        if abs(errs[J]) > 2.0:   # small deltas never trip the stall/saturation aborts
                            print(f"!! {name}: {J} ended {errs[J]:+.1f} deg from its command "
                                  f"(load {lp[J]:.0f} %): target NOT reached. Blocked or too heavy?")
                        break

                    # 5) fixed-rate sleep
                    next_tick += dt
                    time.sleep(max(0.0, next_tick - time.perf_counter()))
        print(f"\nDone. Log: {log_path}")
    except KeyboardInterrupt:
        print("\nCtrl+C: disabling torque.")
    finally:
        if torque_on:
            try:
                bus.disable_torque(torqued, num_retry=3)
            except Exception as e:
                print(f"!! could not disable torque cleanly: {e}  -> unplug follower power")
        bus.disconnect(disable_torque=True)


if __name__ == "__main__":
    main()
