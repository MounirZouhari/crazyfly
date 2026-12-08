# Flight day: TD-MPC2 on the real Crazyflie with OptiTrack

Script: `fly_tdmpc2.py` (this folder). Models: `outputs/flight_pack/models/`
- `medium_w256_seed04`: first choice, with the small planner (about 13 ms per decision).
- `small_w128_seed03`: backup, faster (about 6 ms).

Run everything from the repo root with `.venv/bin/python`.

## Flight deck (browser interface)

    .venv/bin/python code/src/tdmpc2_training/hardware/flight_ui.py     # then open http://127.0.0.1:8050

Pick model, planner, height, hover time and thrust; live yaw/tracking check; Prepare -> FLY;
STOP button or Space/Esc; live height and top-view charts; past flights with replay.
It runs the same fly_tdmpc2.py (with --ui), so all its safety stops apply.

## Once on this laptop

1. Crazyradio USB permission (needs your password):
   ```bash
   echo 'SUBSYSTEM=="usb", ATTRS{idVendor}=="1915", ATTRS{idProduct}=="7777", MODE="0664", GROUP="plugdev"' | sudo tee /etc/udev/rules.d/99-crazyradio.rules
   echo 'SUBSYSTEM=="usb", ATTRS{idVendor}=="0483", ATTRS{idProduct}=="5740", MODE="0664", GROUP="plugdev"' | sudo tee /etc/udev/rules.d/99-crazyflie.rules
   sudo udevadm control --reload-rules && sudo udevadm trigger
   ```
   Then unplug the Crazyradio and plug it back in.
2. NatNet SDK: DONE (4.3, installed Dec 7 in `~/NatNetSDK`). Was: download from https://optitrack.com/support/downloads/developer-tools.html,
   unzipped to `~/NatNetSDK` (the script looks in `~/NatNetSDK/Samples/PythonClient`).

## In the lab

1. Motive PC: cameras on, red USB key in, open Motive. Join Wi-Fi **TP-Link** on both computers.
   Run `ip -4 addr` on the laptop to read its TP-Link IP.
2. Motive → View → Data Streaming: Broadcast on, Local Interface = Motive's TP-Link IP,
   Transmission Type = **Unicast**, up axis stays **Y-up**.
3. Drone flat on the table, **nose along Motive +X** (red axis). Select its markers →
   Rigid Body → Create from Selected Markers. Write down its **Streaming ID**.
   Pick the drone up: the axes must move with it.
4. Check the stream: `cd ~/NatNetSDK/Samples/PythonClient && python PythonSample.py`
   (1 = unicast, client = laptop IP, server = Motive IP).
5. Check the radio address in cfclient if unsure (`~/.venvs/crazyflie-tools/bin/cfclient`).
   The lab drone was `radio://0/80/2M/E7E7E7E703`.

## The three runs, in order

Replace `<ID>` with the Streaming ID. Add `--mocap-client <laptop IP>` and
`--mocap-server <Motive IP>` if they are not .161 and .160. Laptop plugged in, other programs closed.

**1. Simulation (no hardware), must print PASS:**
```bash
.venv/bin/python code/src/tdmpc2_training/hardware/fly_tdmpc2.py --sim-test
```

**2. Dry run (motors never start).** Lift and tilt the drone by hand and watch:
- tilt it hard to one side: the roll or pitch rate should mostly push back toward level;
- move it above 1 m: thrust % should drop; below: thrust % should rise;
- move it far sideways: you should see "(dry run) would stop the motors".
```bash
.venv/bin/python code/src/tdmpc2_training/hardware/fly_tdmpc2.py --mocap-rb-id <ID> --dry-run --duration 40
```

**3. Flight** (8 s hover at 1 m above the floor, about 28 cm above the table, then glides down).
Spotter ready, hand near Ctrl+C:
```bash
.venv/bin/python code/src/tdmpc2_training/hardware/fly_tdmpc2.py --mocap-rb-id <ID> --hover-pct 60
```
- Does not leave the table: raise `--hover-pct` by 2 (62, 64, ...). The lab's drones hovered at about 64%.
- Shoots up / hovers too high: lower it by 2.
- Shakes or wobbles: try the small model (`--model small`), then `--mode no_planner`.

Every run writes `outputs/flights/<time>_*.csv` (every 20 ms: pose, command, thrust, timing)
and a `_settings.json`. Nothing is overwritten.

## Simulation results of this script (Dec 7, `--sim-test --duration 8`, all landed)

| Run | Off target, last 3 s | Commands at their limit | Thrust change per step |
|---|---:|---:|---:|
| medium, averaged plan (default) | 1.4 cm | 0% | 10.9 points |
| medium, best candidate | 1.5 cm | 14-27% | 13.0 |
| small, averaged plan | 1.6 cm | 5-9% | 13.1 |
| small, best candidate | 2.6 cm | 53-55% | 25.6 |
| medium, drone really hovers at 66% (script told 60%) | 2.3 cm | 0% | 7.8 |
| medium, drone really hovers at 54% (script told 60%) | 1.3 cm | 0% | 11.6 |
| medium, no planner, drone at 66% | 0.9 cm | 0% | 7.8 |

So: the averaged plan (`--command averaged`, the default) is as precise and far smoother, and a
thrust guess off by about 10% still hovers in simulation.

## What stops the motors at once

Ctrl+C; tilt > 50°; > 0.8 m sideways from the hover point; > 1.8 m high; OptiTrack pose frozen
for 0.25 s (body lost); no gyro over the radio for 0.25 s; 10 late decisions in a row.
Before take-off it refuses if yaw is more than 15° off +X, tilt > 20°, or the battery is under 3.75 V.

## Known risks (simulation never covered these)

- The models never practised taking off from a table (they start in the air), so the first
  half-second may be rough.
- The thrust % gain (`--hover-pct`) is a guess from the lab's PPO flights; it must be tuned.
- The real motor delay and OptiTrack latency are unknown; the models were trained with up to
  one step (20 ms) of delay.
