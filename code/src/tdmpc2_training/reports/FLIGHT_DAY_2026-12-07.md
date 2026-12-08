# First real flights of the TD-MPC2 hover models: 7 December 2026

The trained TD-MPC2 hover models flew a real Crazyflie in the lab, with OptiTrack for position. This
document records the setup, every attempt, what went wrong and why, the code that changed, and what
to do next. Every number comes from the flight logs in `outputs/flights/`; the last section explains
how to read them.

## Results in brief

- **Both models flew the real drone.** The longest flights were 17.4 s in the air (small model) and
  11–12 s (medium model). The drone stayed within about 10 cm sideways and bobbed about ±10–15 cm in
  height around the target.
- **Real-world delay is the main difference from simulation.** The real drone answers a rotation
  command about **80 ms (4 control steps)** later. In the simulator it answers in 20 ms (1 step). The
  models were trained with at most 1 step of delay, so they over-correct. With the 80 ms delay added
  to the simulator, the up-down bouncing seen in the lab appears there too. **Retraining with 3–4 steps
  of delay is the obvious next step.**
- **The medium model with the small planner was the most reliable combination.** The full planner is
  too slow on the laptop (18–33 ms per decision instead of 7–14 ms), and both full-planner flights
  ended in a crash or a tilt stop.
- **The hardware side caused most of the failed attempts, not the models:**
  - the OptiTrack rigid body flipped front-to-back between flights;
  - one battery sagged badly under load;
  - the laptop slowed down in one flight;
  - after a crash the drone locked its motors until it was restarted.

  Each one now has a check in the flight script and in the interface.

## 1. Setup

| Item | Value |
|---|---|
| Drone | Crazyflie 2.x, radio `radio://0/80/2M/E7E7E7E703`, old firmware (CRTP protocol 10; the arming request uses cflib's legacy fallback) |
| Position | OptiTrack Motive on the lab PC `192.168.50.160`, NatNet unicast to this laptop `192.168.50.192` over the TP-Link Wi-Fi (no internet on it). Rigid body **Streaming ID 86** (ID 90 = the target object, unused). Motive is Y-up; conversion to our Z-up frame: `(x, −z, y)` (`hardware/motive_frame.py`) |
| NatNet SDK | 4.3, in `~/NatNetSDK` (not in git: OptiTrack licence) |
| Table | marker height on the table ≈ 0.725 m above the floor |
| Models (`outputs/flight_pack/models/`) | **medium** = `outputs/batch3/w4_rate_idr_nofix/seed_04` (width 256); **small** = `outputs/batch3/w4_rate_idr_w128/seed_03` (width 128). Both: rate commands (thrust + body rates, max 2 rad/s), history 5, trained with lag 0–1 step |
| Planner modes | `small_planner` (64 samples × 2 iterations, used for most flights), `full_planner`, `no_planner` |
| Command sent | the plan's first action averaged over samples (`--command averaged`), via cflib `send_setpoint_manual(roll_rate, pitch_rate, yaw_rate, thrust %, rate=True)` at 50 Hz |
| Thrust mapping | the simulator hovers at 52.69 % cflib thrust; real % = model % × (`--hover-pct` / 52.69). `--hover-pct 62` worked best |

The model always flies to (0, 0, 1) in its own frame. The script shifts positions so that the real
hover point becomes (0, 0, 1). The real hover point is the drone's starting x, y and `--hold-height`
above the floor.

## 2. How to fly (for next time)

**Browser interface (easiest):**

    .venv/bin/python code/src/tdmpc2_training/hardware/flight_ui.py     # open http://127.0.0.1:8050

1. Click "Use the first-success settings".
2. Run the live check: turn the drone until yaw is within ±15° and "tracked" is about 100 %.
3. Click **Prepare flight** and check the readings it shows.
4. Tick the "area clear" box and press **FLY**.
5. To stop at any time: the STOP button, Space or Esc.

Past flights can be replayed in the interface.

**Command line, same settings as the best medium flight:**

    .venv/bin/python code/src/tdmpc2_training/hardware/fly_tdmpc2.py --model medium \
        --mocap-rb-id 86 --mocap-server 192.168.50.160 --mocap-client 192.168.50.192 \
        --hover-pct 62 --hold-height 1.3 --duration 10

**Checklist:**
- **Laptop:** charger plugged in, and `powerprofilesctl set performance`.
- **Battery:** freshly charged. Use `check_battery.py` or the "read" button in the interface.
- **Restart the drone after any crash or flip.** Switch it on flat and still for 3 s (gyro calibration).
- **Rigid body:** build it with the drone's front (blue LEDs at the back) along Motive's red +X arrow.
  Don't use `--nose-flip` unless the rigid body is known to be backwards.
- **Hover thrust:** start at 62 %. If the drone doesn't lift off, raise it by 2–4 points.

## 3. Every attempt

Times are lab time on 7 Dec. "Air" is the time the model was flying (after the scripted lift-off).
"Batt" is the voltage at rest → its lowest point in flight. "ms" is the median model decision time.

| Time | Model / planner | Hover % | Height | Air | What happened | Cause |
|---|---|---|---|---|---|---|
| 16:43 | medium / small | 60 | 1.0 | – | refused before take-off | battery check (then 3.75 V refusal, now only a warning) |
| 16:46 | small / small | 62 | 1.0 | 0.7 s | flipped (49°) right after the motors started | rigid body 180° off: gyro and OptiTrack correlation −0.99 on roll and pitch |
| 17:23–17:27 | medium / small | 62 | 1.0 | <0.3 s | refused, or stopped within 0.3 s on the table | yaw ≈ ±180° after rebuilding the rigid body; the new gyro/OptiTrack agreement check fired while the drone rocked on its legs (now only checked in the air) |
| 17:30 | medium / small, nose-flip | 62 | 1.0 | 0.5 s | flipped on the table (42°) | model commands wound up the firmware's rate controller while the legs were still on the table → added the level scripted take-off |
| **17:40** | **medium / small, nose-flip** | 62 | 1.0 | **5.7 s** | **first real flight**; held 0.73–1.04 m, then crashed | model thrust often at its top; 28 ms per decision (35 Hz) |
| 17:46–18:04 | small / medium, nose-flip | 62–66 | 1.0 | 0 | tipped over on the table at lift-off (≈ −7° roll, +9° pitch) | tipped the same way every time. Gyro and OptiTrack agreed (correlation ≈ 0.9), so it was a real rotation and not a sensor fault. Likely a corner losing thrust after the crash, or the rigid-body flip below. Later flights did not repeat it |
| 18:25–18:40 | small / small | 64 | 1.0 | ≤0.1 s | refused (yaw −170°, −84°, +102°, …) or stopped in the air ("gyro and OptiTrack turn opposite ways") | **Motive flipped the rigid body front-to-back between flights** (symmetric marker layout), and OptiTrack dropped 41 % of frames in one run. Fixed by rebuilding the rigid body with the front along +X, no nose-flip; added `show_pose.py` |
| 18:43 | small / small | 64 | 1.0 | 3.3 s | rose to 1.02 m, cut thrust, fell, hit the table, fell to 0.44 m | model at its thrust limit, battery 2.84–2.93 V under load |
| 18:52 | small / small | 76 | 1.0 | 5.9 s | long but strong up-down bouncing (thrust 0 % ↔ 95 %, rates at limit 63 % of steps) | the 80 ms real delay (see §4); hover % too high made each thrust step bigger |
| 19:07 | medium / small | 62 | 1.3 | – | stopped just after lifting to 0.79 m | reason not logged (before result files existed) |
| **19:10** | **medium / small** | 62 | 1.3 | **11.7 s** | **best medium flight**: 8.4 s at full height, 11.5 cm median error, 0.99–1.33 m, ≤ 8 cm sideways; rates at limit 5 % | ended during the descent when OptiTrack lost the drone for 0.25 s (safety stop, ~25 cm drop) |
| 19:13 | medium / small | 62 | 1.3 | 6.4 s | bounced, drifted 75 cm sideways, fell off the table | **the laptop slowed down mid-flight**: decision time 14 → 29 ms. The battery was also weaker (3.12 V under load vs 3.26 V) |
| 19:40 | medium / **full** | 62 | 1.3 | 1.0 s | crashed, tilt 107° | full planner: 32 ms per decision, about 30 Hz |
| 19:43–19:45 | medium / small | 62, 70, 82 | 1.3 | 0 | "did not lift off" at every hover % | **the motors never spun**: battery stayed at 4.04 V with no load. The drone had locked itself after the 19:40 crash and needed a restart. New check added |
| 19:50 | medium / small | 62 | 1.5 | 11.1 s | 8.8 s at full height, 15 cm median error, 1.13–1.53 m, ≤ 8 cm sideways | stopped when OptiTrack lost tracking for 0.26 s |
| **19:52** | **small / small** | 62 | 1.5 | **17.4 s** | **longest flight**: 12 s at full height, 12.9 cm median error, 1.19–1.49 m, ≤ 10 cm sideways. Went through the whole landing phase (rough: dropped onto the table from about 1 m, bounced, stop reason "landed") | rates at their limit 63 % of steps (bang-bang), but the height held |
| 19:54 | small / **full** | 62 | 1.5 | 14.5 s | 31 cm median error, dropped to 0.78 m, ended with tilt 58° | full planner 18 ms per decision; much worse than the small planner |

There were also 66 simulator runs (`*_sim_*`) and 3 dry runs (`*_dry_*`) on the laptop that day.

## 4. Findings

1. **Delay.**
   - The rotation command → gyro response peaks **4 steps (80 ms)** later on the real drone and
     1 step later in the simulator (cross-correlation, flight 18:52).
   - The models were trained with lag 0–1, so they over-correct. In the simulator with `--sim-lag 3`,
     the small model shows 41° tilt and 37 % of rates at their limit, like in the lab. The medium model
     gets 24° tilt and 0 % at the limit.
   - A gentler command scale (0.5 or 0.7) did **not** fix it in simulation and was removed.
   - Next step: train with lag up to 3–4 steps. The task's `QUEUE = 4` already allows it.
2. **Medium vs small model.**
   - The medium model is calmer: its rates were at their limit 5 % of steps, against 60 %+ for the
     small model, which flies bang-bang.
   - The small model still produced the longest flight once the setup was right (19:52).
3. **Planner speed.**
   - Small planner: 7 ms (small model) or 13 ms (medium model) per decision when the laptop runs at
     full speed.
   - Full planner: 18–33 ms per decision. Both full-planner flights were the worst of their model.
   - When the laptop was in "balanced" power mode, the decision time drifted up mid-flight.
4. **Thrust and battery.**
   - `--hover-pct 62` works.
   - The drone lifts off the table at about 66 % because the table boosts the props' lift (ground
     effect). In open air it needs more, and the model's top thrust maps to only about 80 %. So when it
     drops, it recovers slowly.
   - Under load one battery sagged from 3.9 V to about 2.9 V. The best battery held about 3.25 V. The
     resting voltage didn't predict this; only the in-flight voltage did.
5. **OptiTrack.**
   - Motive identifies the drone by the distances between its markers. With a symmetric layout it can
     re-attach the rigid body front-to-back after a fast move or a crash.
   - Fix: make the marker pattern asymmetric, then build the rigid body once with the front along +X.
   - Short tracking dropouts (≥ 0.25 s) ended two of the best flights during the descent.
6. **Take-off from a table.**
   - The models never practised starting from the ground. Their tilt commands, sent while the legs
     touch the table, wind up the firmware's rate controller, and the drone flips as it lifts.
   - The script therefore does its own level take-off: a thrust ramp from 0.85 to 1.15 × hover with
     zero tilt commands, holding the resting attitude once off the table.
   - The model takes over 8 cm above the table. The target then climbs at 0.3 m/s to the hover height.
7. **Crash lock.**
   - After a tumble, the firmware ignores thrust commands until it is restarted.
   - The script now spots this: the battery voltage doesn't drop when the motors should be running. It
     stops after 1 s with "restart the drone".

## 5. Code written or changed (all in `code/src/tdmpc2_training/`)

| File | What |
|---|---|
| `hardware/fly_tdmpc2.py` (new) | Main flight script: model + OptiTrack + radio at 50 Hz, the level take-off, climbing target, 8 s+ hover, glide-down landing. Safety stops: tilt, sideways bound, max height, OptiTrack frozen, gyro missing, gyro/OptiTrack disagreement (rigid body turned), charger unplugged, no lift-off, motors not spinning, 10 late decisions, Ctrl+C. Pre-flight refusals: yaw > 15°, tilt > 20°. `--sim-test` runs the whole chain in the simulator, `--sim-lag N` adds delay, `--dry-run` never starts the motors. Logs every step to CSV |
| `hardware/flight_ui.py` + `hardware/flight_ui/index.html` (new) | Browser interface (Flask, 127.0.0.1 only): settings, live drone check, Prepare → FLY, STOP (Space/Esc), live charts, past flights with replay. Runs `fly_tdmpc2.py --ui` underneath |
| `hardware/show_pose.py` (new) | Live yaw / tilt / position / tracking % from OptiTrack (`--json` for the interface) |
| `hardware/check_battery.py` (new) | Reads the battery over the radio with the motors off |
| `hardware/read_radio_config.py` (new) | Reads the drone's radio channel and address over USB |
| `hardware/mocap_stream.py` | Shazia Dewan's Dec 5 version, plus: SDK 4.3 needs `run("d")`; shutdown in a thread with a timeout (the SDK could hang); no process-wide stdout redirect |
| `hardware/motive_frame.py` | Shazia's Dec 5 version (Y-up → Z-up), unchanged apart from a comment |
| `deploy_controller.py` | `mean_weight`: send the averaged plan's first action |
| `hardware/FLIGHT_DAY.md` | Lab checklist |

**Differences from Shazia Dewan's MAPPO flight code:**
- the policy is ours (TD-MPC2, rate commands);
- the take-off is a scripted level ramp instead of the policy;
- the extra safety checks listed above;
- the mocap shutdown and SDK 4.3 fixes;
- no thrust floor (hers keeps thrust ≥ 0.6 × hover; ours does not).

## 6. Open problems and next steps

1. **Retrain with real delay** (lag 3–4 steps; maybe observation delay too). Check in `--sim-test
   --sim-lag 3` before flying. This is the main research result of the day.
2. Make the OptiTrack marker layout asymmetric, then build the rigid body once.
3. Smooth landing: the model drops the last ~30 cm. Consider a slower `--land-speed`, or a scripted
   touchdown (ramp the thrust down near the table) like the scripted take-off.
4. Thrust headroom: the model's top thrust ≈ 1.28 × hover. Consider training with a higher thrust
   limit, or using a thrust floor like Shazia's.
5. Consider a short tracking-loss tolerance during landing. Two good flights were cut by 0.25 s
   OptiTrack dropouts (safety trade-off: keep the stop in the hover phase).
6. Update the drone firmware (protocol 10 is old; the supervisor and arming need ≥ 12).

## 7. The data

`outputs/flights/` (force-added to git, since `outputs/` is otherwise ignored). For each run
`<date>_<time>_<kind>` with kind `flight`, `sim` or `dry`:

- `…_settings.json`: every argument, plus the thrust gain and the measured decision time.
- `…_result.json` (from 19:40 on): the stop reason.
- `…_<model>_<mode>_<command>.csv`: one row per control step (20 ms). Columns:
  - time and phase: `t`, `phase` (takeoff / hover / land);
  - position and velocity, floor frame in metres: `x y z`, `vx vy vz`;
  - attitude quaternion: `qx qy qz qw`;
  - gyro in deg/s: `gx gy gz`;
  - target and error: `target_z`, `err_m`, `tilt_deg`;
  - the model's raw command: `thrust_N`, `rate_x rate_y rate_z` (−1 to 1);
  - what was sent: `roll_dps pitch_dps yaw_dps`, `pct` (cflib thrust %);
  - timing: `decide_ms`, `loop_ms`;
  - battery: `vbat`.

`outputs/flight_pack/models/` holds the two flown models (Hydra config + checkpoint), so the flights can
be reproduced exactly.
