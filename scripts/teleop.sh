#!/usr/bin/env bash
# Teleoperate the SO-101: leader (alfred) drives follower (junior).
# Needs the udev rule in setup/99-so101.rules installed (gives /dev/so101_*).
# Run:  ./scripts/teleop.sh      (extra args are passed through to lerobot)
# At "Press ENTER to use provided calibration file" -> press ENTER, never c.
set -euo pipefail

for dev in /dev/so101_follower /dev/so101_leader; do
  [[ -e $dev ]] || { echo "Missing $dev - is that arm plugged in and powered?"; exit 1; }
done

eval "$(conda shell.bash hook)"
conda activate lerobot

lerobot-teleoperate \
  --robot.type=so101_follower --robot.port=/dev/so101_follower --robot.id=junior \
  --teleop.type=so101_leader  --teleop.port=/dev/so101_leader  --teleop.id=alfred \
  "$@"
