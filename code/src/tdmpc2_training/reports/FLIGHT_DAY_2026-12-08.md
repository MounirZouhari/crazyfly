# Second flight day: delay-trained models, paths and object following, 8 December 2026

On 7 December the first real flights showed that the drone answers commands about 60–80 ms later
than the simulator, and the hover models oscillated because of it (`FLIGHT_DAY_2026-12-07.md`).
Overnight and during the day the models were retrained with that delay (wave 9). This document records
the second lab session: the delay-trained models on the real drone, the new path (waypoint) and
object-following modes, every flight, what went wrong and why, the code that changed, and what to do
next. Every number comes from the flight logs in `outputs/flights/20261208_*`.

## Results in brief

- **Retraining with the real delay fixed the oscillation.** With identical settings, the
  delay-trained model `delay4` hovered with a **1.3 cm median error** (90th percentile 2.3 cm, height
  standard deviation 1.9 cm, thrust at 0 % or max 2 % of the time). The old model hovered at 8.8 cm
  (90th percentile 24 cm), with the thrust slamming between 0 % and max 81 % of the time. The
  simulator had predicted 1.2–2.0 cm at the real delay.
- **The planner matters for precision, not for stability.** Without the planner, `delay4` hovers
  just as smoothly but sits about 4 cm too high (4.8 cm total error). The small planner removes this
  steady offset.
- **The model flies to other points by itself.** New *jump* mode: the target point jumps to a
  waypoint and the model chooses its own speed. On the real drone a 0.5 m jump took 0.9–1.0 s at a
  peak of 0.8 m/s, overshot by under 3 cm, then held within **0.7–0.9 cm**. This matches the
  simulator closely (1.06 s, 0.87 m/s). In simulation, jumps of 1 m and 2 m also work (peaks of
  1.8 and 2.6 m/s).
- **Following a moving object works at moderate speed.** `follow4` followed object 90 for 22 s.
  The error was 14 cm median at 0.8 m/s, about 4 cm when the object moved slowly.
- **Most failures came from the set-up, not the models:**
  - OptiTrack streaming on loopback;
  - the drone flying out of camera coverage;
  - Motive matching the markers the wrong way round;
  - an empty or worn battery;
  - one safety rule that cut the motors while the drone was recovering.

## 1. Setup

Same hardware as on 7 December: drone `radio://0/80/2M/E7E7E7E703`, OptiTrack Motive at
`192.168.50.160`, laptop at `192.168.50.192` on the TP-Link Wi-Fi, drone rigid body **86**, target
object **90**. Flown from the browser flight deck
(`hardware/flight_ui.py`, http://127.0.0.1:8050).

| Name in the flight deck | Model directory | Training |
|---|---|---|
| medium (old) | `medium_w256_seed04` | lag 0–1 step (the 7 Dec model) |
| **delay4** | `delay4_w256_seed03` | wave 9 `w9_lag4`: lag 0–4 steps, motor time constant 10–100 ms |
| delay8 | `delay8_w256_seed09` | wave 9 `w9_lag8`: lag 0–8 steps |
| **follow4** | `follow4_w256_seed04` | wave 9 `w9_follow_lag4`: lag 0–4 + moving targets up to 1 m/s |
| Follow mix / mix+acc | `mix10_w256_seed08`, `mixacc10_w256_seed03` | wave 10 (not flown; worse than follow4 in simulation) |

All flights below used hover thrust 69 % and max thrust 85 %. The small planner took 11–13 ms per
decision, well under the 20 ms limit, except in the first flight.

## 2. Every flight

"Air" is the time under model control. "Vmin" is the lowest battery voltage in flight. Errors are
medians: hover = distance from the hover point after the climb; hold = while holding at waypoints;
follow = distance from the moving target point.

| Time | Model / planner | Task | Air | Vmin | Result | How it ended / cause |
|---|---|---|---|---|---|---|
| 20:35 | medium / small | hover | 0.6 s | 3.26 | – | **"10 late decisions"**: 40 ms per decision. A background diagnostic script was running on the laptop during the flight (removed); the laptop rebooted at 20:38 |
| 20:42 | medium / small | hover | 9.6 s | 3.15 | **8.8 cm** | landed; thrust 0 ↔ max 81 % of the time, height swings ±15 cm every 1.2 s |
| **20:45** | **delay4 / small** | hover | 15.6 s | 3.13 | **1.3 cm** | landed; thrust at a limit 2 % of the time |
| 20:58 | delay4 / small | path (glide 0.3 m/s): 0.5 m, then 0.5 m + up 0.2, then home | 22.8 s | 3.28 | hold **1.6 cm**, glide 2.1 cm | landed |
| 21:01 | delay8 / none | hover | 24.7 s | 3.20 | 11.9 cm | landed; 9 cm too high, height wobbling 5.5 cm |
| 21:03 | delay4 / none | hover | 24.7 s | 3.15 | 4.8 cm | landed; smooth but 3.8 cm too high (sideways 2.8 cm) |
| 21:06 | delay4 / none | path | – | 3.86 | – | motors locked after an earlier hard landing; restarted the drone |
| 21:07 | delay4 / none | path (same as 20:58) | 23.0 s | 3.08 | hold 4.2 cm, glide 5.1 cm | landed |
| 21:16 | follow4 / small | follow 90, limit 0.8 m/s | 25.5 s | 3.06 | **14.4 cm** (3.7 cm while slow) | landed; target at its 0.8 m/s limit 97 % of the time and at the 1.5 m ceiling 94 % |
| **21:35** | **delay4 / small** | **jump** 0.5 m and back | 13.8 s | 3.37 | hold **0.9 cm** | landed; 1.0 s to arrive, 0.8 m/s, overshoot 0.3 / 2.9 cm |
| 21:50 | follow4 / small | follow | – | 3.96 | – | motors locked; restarted the drone |
| 21:51 | follow4 / small | follow, limit 1.0 m/s | 4.5 s | 3.28 | 23 cm | **stopped by the "0.8 m from target" rule** while braking to come back (see §3.4) |
| 21:59 | follow4 / small | follow, "stay within" = 0 | 17.7 s | 3.02 | 11 cm | only followed height (zero-size circle, §3.5); battery empty, fell twice, **tilt 80°** |
| 22:09 | follow4 / small | follow, no circle, max height 3 m | 3.4 s | 3.02 | – | **OptiTrack lost the drone** at 2 m height, x 1.1, y −2.1 (out of camera coverage) |
| 22:14 | follow4 / small | follow, no circle | 7.5 s | 3.04 | 17.5 cm | **OptiTrack lost the drone** at x 2.1 m, y −1.5 (out of coverage) |
| 22:15 | follow4 / small | follow, max height 2 m | 8.0 s | 3.06 | 11.5 cm | **false 140° tilt**: Motive re-matched the markers wrongly after a one-frame dropout at y −2.55 (§3.6) |
| 22:23 | follow4 / small | hover | 1.1 s | 3.18 | – | tilt 52° stop during the climb |
| 22:29 | follow4 / small | hover | 31.5 s | **2.94** | 2.6 cm | landed; the longest flight of the day |
| 22:30 | follow4 / small | follow | – | 3.07 | – | "OptiTrack and gyro turn opposite ways about y": rigid body orientation wrong after the marker change |
| 22:32 | follow4 / small | follow | 3.1 s | 2.96 | – | OptiTrack lost the drone at x 0.6, y −1.3, 1.7 m |
| 22:34 | delay4 / small | hover | 7.4 s | **2.89** | 5.0 cm | **no gyro over the radio for 0.33 s** (radio dropout) |

There were also about 25 simulator runs (`*_sim_*`) for the new modes. A few of them, started in the
same second, overwrote each other's logs; this is fixed (§4).

![Old model vs delay4](figures/flight_2026-12-08/hover_old_vs_delay4.png)

![Jump mode](figures/flight_2026-12-08/jump_0p5m.png)

## 3. Findings

### 3.1 Delay-trained models on the real drone

- **delay4 is the hover model to use.** 1.3 cm median with the small planner, and 0.9–1.6 cm while
  holding waypoints in two more flights (the 22:34 hover gave 5.0 cm on a nearly empty battery). The thrust command
  varies smoothly around 66 % instead of switching between 0 % and max (figure 1).
- **The planner removes a steady offset.** Without it, delay4 is equally stable but 3.8 cm too high.
- **delay8** (trained for up to 8 steps of delay) is worse without the planner (11.9 cm, wobbling).
  This agrees with simulation: it reacts too slowly when the real delay is only about 3 steps.
- **Hover thrust:** with a fresh battery the drone hovers at 66–67 % cflib thrust, so the 69 % setting
  is right.

### 3.2 Paths (waypoints) and jump mode

New in `fly_tdmpc2.py --waypoints "x,y,z x,y,z …"`: offsets from the hover point. There are two ways
to move between waypoints:

- **Glide** (`--waypoint-speed > 0`): the target point moves at that speed and the drone follows it.
  This is our speed choice, not the model's.
- **Jump** (`--waypoint-speed 0`): the target point moves to the next waypoint at once and the model
  decides how to fly there. The next waypoint starts once the drone itself is within 5 cm and has held
  there for `--waypoint-hold` seconds.

The models were trained on one target, (0, 0, 1). Their starts were spread up to about 1 m away
(x, y in ±0.75 m, height 0.2–1.5 m). They only see their position *relative to* the target, so a moved
target looks like a different start. That is why waypoints work without retraining.

Simulation, with the real delay (lag 3 steps, motor time constant 50 ms), delay4 and small planner:

| Jump | Time to arrive (< 5 cm) | Peak speed | Overshoot | Max tilt | Hold after |
|---|---|---|---|---|---|
| 0.5 m | 0.8–1.1 s | 0.9–1.0 m/s | 0–7 cm | 22° | 1.7 cm |
| 0.8 m | 0.8–1.2 s | 1.4–1.6 m/s | 4–19 cm | 27° | 1.8 cm |
| 1.0 m (diagonal) | 1.0–2.0 s | 1.6–1.8 m/s | 4–11 cm | 33° | 1.8 cm |
| 2.0 m (corner to corner) | 2.1 s | 2.6 m/s | 15 cm | 38° | 1.8 cm |

The 2 m jump is outside the training starts and still works in simulation. On the real drone only the
0.5 m jump has been flown. The thrust margin is the main risk for bigger jumps: the drone hovers at
about 66 % of a max of 85 %, while the simulator has more spare thrust.

In the gliding mode (20:58, 21:07) follow4 was worse than delay4 in simulation: 2.8–7.4 cm against
1.7–1.8 cm while holding. So delay4 is the model for paths.

### 3.3 Following a moving object

- In wave 9's simulations at the real delay, **delay4 also follows slow targets as well as or better
  than follow4**:

  | Target | delay4 | follow4 |
  |---|---|---|
  | still | 1.2 cm | 2.9 cm |
  | 0.25 m/s | 1.3 cm | 3.0 cm |
  | 0.5 m/s | 2.4 cm | 3.1 cm |

  follow4 is better only at about 1 m/s (line: 9.7 vs 10.9 cm; circle: 19 vs 24 cm). **Not yet
  tested on the real drone:** following with delay4.
- **Why the target point has a speed limit.** In follow mode the target point (0.5 m above the object)
  moves toward the object at most at `--follow-speed`. An uncapped version (target = object) was
  tried in simulation and reverted. The target then jumps and reverses instantly, unlike the smooth
  training paths:
  - circle at 0.5 m/s: 5.2 cm instead of 3.0 cm;
  - line at 1 m/s: the drone climbed until the 1.8 m height stop.

  The limit only smooths the target. The drone still chooses its own speed and reached 2.2 m/s with a
  0.8 m/s limit.
- **Higher limits.** Simulation with the "0.8 m from target" stop turned off:
  - limit 1.5 m/s, circle at 1.0 m/s: 15.5 cm;
  - line at 1.5 m/s: the drone falls about 0.5 m behind, but comes back and lands;
  - circle at 1.5 m/s: the drone tilts past 50°.

  About 1 m/s with smooth motion is the practical ceiling of the current model.

### 3.4 The "0.8 m from target" safety stop caused a crash

At 21:51 the object left the 1 m "stay within" circle at about 1 m/s. The target point stopped dead at
the circle's edge, then came back the other way. The drone, still moving at 1 m/s, needed about 0.4 s
and 30 cm to brake, with thrust at its 85 % maximum and 27° of tilt. The gap reached 0.8 m and the
rule cut the motors. Without the rule, the drone would have turned back. The rule is now optional
and off by default; a fence around the take-off spot replaces it (§4).

### 3.5 "Stay within = 0" meant a circle of zero size

At 21:59 the target point could not move sideways at all and only followed the object's height. Now 0
means "no circle": the target stays 0.3 m inside the fence.

### 3.6 OptiTrack: coverage and wrong marker matches

- **Loopback.** At the start of the session Motive's streaming *Local Interface* was set to
  `loopback`, so nothing reached the laptop. It must be the Motive PC's TP-Link address (192.168.50.x).
- **Coverage.** With the limits opened up (no circle, 2–3 m height), the drone followed the object out
  of good camera coverage. Tracking was lost at:
  - (1.1, −2.1) at 2 m height;
  - (2.1, −1.5);
  - (0.6, −1.3) at 1.7 m.

  The corner around y ≈ −2.1 to −2.6 failed three times. The camera coverage should be mapped by hand
  with the live check, and the fence and "stay within" set inside it.
- **Wrong marker match.** At 22:15 OptiTrack froze for one frame, then reported a 140° tilt. In those
  20 ms the drone's gyro measured under 200°/s, whereas a real flip would need about 6000°/s. Motive
  had re-matched the markers the wrong way round after a short loss. This is the same effect as the
  yaw/tilt offsets seen after flights, which had to be fixed by rebuilding the rigid body. The drone
  had also turned about 100° in yaw while following, so the cameras saw its markers from a new angle.
  The markers were made more asymmetric between the 22:15 and 22:23 flights. The 22:30 flight then stopped with
  "OptiTrack and gyro turn opposite ways", which suggests the rebuilt rigid body's axes did not match
  the drone at that point.
- **Resting orientation between flights.** On 7 Dec, without rebuilding, the resting tilt drifted to
  1–2° and the yaw to 8° between flights. On 8 Dec the rigid body was rebuilt before almost every flight
  (resting tilt 0.1°). Our code keeps no state between runs. It shows exactly the orientation Motive
  sends.
- **Stale NatNet clients.** The NatNet SDK's Python client never tells Motive that it is leaving. Every
  live check and flight left a stale unicast client in Motive. The client now sends `NAT_DISCONNECT`
  on shutdown. It is unknown whether this was related to the Motive problems.

### 3.7 Battery and thrust

- One battery read 4.13 V at rest and still dropped to 2.9–3.0 V under load. A healthy battery sags
  much less. The battery may be worn.
- With an empty battery (21:59) the thrust sat at the 85 % cap about half the time, and the drone fell
  from 1.7 m to 0.4 m while at full commanded thrust.
- Recommended: max thrust 95 %, as on 7 Dec, and charge or swap the battery when the in-flight
  voltage drops below about 3.1 V.

### 3.8 Other observations

- The drone's **yaw drifts** by 45–100° during long follow flights. The models command a yaw rate, but
  holding the heading is not part of their reward. A turned drone changes which markers each camera
  sees, which makes the matching problems above more likely.
- **After a hard landing the drone locks its motors** (4 times today). The script detects this
  ("motors are not spinning") and asks for a restart.
- **Radio dropout** (22:34): no gyro data for 0.33 s, safety stop. This is the first time it happened.

## 4. Code changes (branch `research/batch3-small-dr`)

| Commit | Change |
|---|---|
| 13e6166 | Live check says *which* problem it is: no OptiTrack data at all, data for other IDs only, or the client IP is not this laptop's |
| 62eb36d | Waypoint mode: `--waypoints`, glide at `--waypoint-speed`, hold `--waypoint-hold`, then return and land. Flight deck box "Fly a path" |
| b5cec48 | NatNet client sends `NAT_DISCONNECT` on shutdown |
| 5957129 | **Jump mode** (`--waypoint-speed 0`) with a safety corridor along the jump; unique log names for parallel runs; flight deck allows max height 3.5 m and radius 3 m |
| 9d4c1cb | Distance-from-target stop optional (`--bound 0`, flight deck default off); **fence** around the take-off spot (`--fence`, default 2 m); flight deck default max height 3 m; follow speed up to 1.5 m/s |
| 0afd534 | "Stay within" 0 = no circle (target stays 0.3 m inside the fence) |
| (this report) | `FLIGHT_DAY_2026-12-08.md`, figures (`make_flight_2026_12_08_figs.py`), `hardware/FLIGHT_DAY.md` updated |

Safety stops that always stay on: tilt above the max tilt (50°), height above the max height,
OptiTrack frozen for 0.25 s, no gyro over the radio for 0.25 s, 10 late decisions in a row, and the
fence (unless set to 0).

## 5. Next steps

1. **Repeat the old model.** delay4 with the small planner flew well four times today: hover 1.3 cm,
   gliding path 1.6 cm, jump 0.9 cm, and a short hover at 5.0 cm on a battery at 2.89 V. The old model
   flew only once with the same settings (8.8 cm). Two or three more old-model flights would make the
   comparison solid.
2. **Bigger jumps on the real drone** (0.8 m, 1 m diagonal), with max thrust 95 % and a fresh battery.
   Watch for height loss during the move.
3. **Follow with delay4 vs follow4** at 0.3–0.5 m/s, staying inside camera coverage.
4. **Map the camera coverage** with the live check, then set the fence (about 1.5 m), "stay within"
   (about 1.2 m) and max height (2 m) to match it.
5. **Reject impossible OptiTrack frames.** If the orientation jumps much faster than the gyro
   allows, treat the frame as a short tracking dropout instead of a real tilt. This would have saved
   the 22:15 flight. Not implemented yet.
6. **Battery:** compare batteries by their in-flight voltage. Retire the one that sags to 2.9 V.
7. **Retraining ideas for fast targets (wave 11):**
   - give the model the target's future path (0.1–0.3 s ahead);
   - add targets that stop and turn sharply;
   - reward matching the target's velocity;
   - hold the heading (yaw) in the reward.

## How to read the logs

Each flight writes three files in `outputs/flights/`:
- `<time>_flight_settings.json`: every option;
- `<time>_flight_result.json`: the stop reason;
- `<time>_flight_<model>_<mode>_averaged.csv`: one row per control step (50 per second).

The CSV columns include:
- `phase`: takeoff, hover, path, follow, return, land;
- position, velocity and quaternion, in the floor frame, Z up;
- `target_x/y/z`: the target point; `target_vx/vy/vz`: its velocity;
- `err_m`: distance from the target;
- `tilt_deg`;
- `pct`: thrust %;
- `decide_ms`;
- `vbat`;
- the drone's gyro (`gx/gy/gz`).
