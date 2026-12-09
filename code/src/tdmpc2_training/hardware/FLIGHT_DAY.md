# Flight day: TD-MPC2 on the real Crazyflie with OptiTrack

Script: `fly_tdmpc2.py` (this folder). Models: `outputs/flight_pack/models/`
- **`delay4_w256_seed03`: first choice since Dec 8** (trained with the real delay), small planner,
  about 11-13 ms per decision. Hovered at 1.3 cm on the real drone; also the model for paths.
- `follow4_w256_seed04`: following a moving object (better than delay4 only at about 1 m/s).
- `delay8_w256_seed09`: backup for larger delays (slower to react).
- `medium_w256_seed04`, `small_w128_seed03`: the Dec 7 models (oscillate on the real drone).

Lab reports: `reports/FLIGHT_DAY_2026-12-07.md`, `reports/FLIGHT_DAY_2026-12-08.md`.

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
2. Motive → View → Data Streaming (Motive 3: Edit → Settings → Streaming): Broadcast on,
   **Local Interface = Motive's TP-Link IP (192.168.50.x), not `loopback`** (Dec 8: loopback = no data
   reaches the laptop), Transmission Type = **Unicast**, up axis stays **Y-up**.
   The TP-Link Wi-Fi has no internet; the laptop may switch back to eduroam on its own.
3. Markers in a clearly **asymmetric** pattern, stuck down firmly (a symmetric pattern lets Motive
   match them the wrong way round after a loss: wrong yaw/tilt, false 140° tilt on Dec 8).
   Drone flat on the table, **nose along Motive +X** (red axis). Select its markers →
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

## Paths and following (added Dec 8)

- **Fly a path** (flight deck box, or `--waypoints "0.5,0,0  0,0,0"`): offsets in metres from the hover
  point, x,y,z with z up. **Glide speed 0 = jump**: the target point jumps to each waypoint and the
  model picks its own speed (0.5 m in about 1 s on the real drone, held within 1 cm). Glide speed > 0:
  the target point moves at that speed. Start with 0.5 m jumps, then 0.8 m, then 1 m.
- **Follow an object** (flight deck box, or `--follow-rb-id 90`): the target point sits 0.5 m above
  the object and moves toward it at most at "max target speed" (up to 1.5 m/s; about 1 m/s is the
  practical limit). This limit only smooths jerks; the drone flies faster on its own if needed.
  "Stay within" = circle the target point stays in (0 = no circle, fence only). Move the object
  smoothly, no sharp U-turns, inside the camera coverage. Check the object with
  `show_pose.py --mocap-rb-id 90` (x y z must move, tracked about 100 %).
- **Map the camera coverage first** with the live check (carry the drone by hand): the corner around
  y = -2.1 to -2.6 lost the drone three times on Dec 8.

## What stops the motors at once

Ctrl+C; tilt > 50° (max tilt); higher than the max height (flight deck default 3 m, Dec 8 set to 2 m);
farther than the **fence** from the take-off spot (default 2 m, 0 = off); farther than "stop if this
far from the dot" from the target point (`--bound`, flight deck default **off** since Dec 8: it cut the
motors while the drone was recovering); OptiTrack pose frozen for 0.25 s (body lost); no gyro over the
radio for 0.25 s; 10 late decisions in a row.
Before take-off it refuses if yaw is more than 15° off +X, tilt > 20°, or the battery is under 3.75 V.

## Known risks (simulation never covered these)

- The models never practised taking off from a table (they start in the air), so the first
  half-second may be rough.
- The thrust % gain (`--hover-pct`) is a guess from the lab's PPO flights; it must be tuned.
- (Dec 7) The real delay is about 3 steps beyond the simulator; the wave 9 models (delay4, follow4)
  are trained for it.
- (Dec 8) Use max thrust about 95 %: at 85 % the drone sat at the cap up to half the time. A battery
  that sags to about 3.0 V in flight cannot hold the drone up high, even if it reads over 4 V at rest.
