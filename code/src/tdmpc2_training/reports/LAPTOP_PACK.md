% Laptop test pack
% The small and medium models that can fly from this laptop: speed, accuracy, wind, delays and limits
% Mounir Zouhari, honours research, supervisor Prof. Colin Bellinger
% December 2026. Everything here is simulation: no drone was flown.

[[TOC]]

# 1. The answer in one page

**The question.** Which of our trained models can control the drone from this laptop, and which is best?

**The limit.** The drone needs a new command every 20 ms. This laptop has no graphics card, so the model must decide on the processor in well under 20 ms.

**The options tested.** Our small model (network width 128) and medium model (width 256), each run three ways: no planner (it answers directly), small planner (it imagines 64 short futures twice before each command) and full planner (128 futures, three times, as trained). The final width-512 model is left out: with any planner it is too slow for this laptop (section 2).

**What each number means (the same names everywhere in this report):**

- **Ended within 2 cm:** share of 550 test flights (110 starting points × 5 training runs, calm conditions) that end, on average over their last 2 seconds, within 2 cm of the target. This is the accuracy number. The older 10 cm bar is passed by every option (99 to 100%), so it no longer tells them apart.
- **Precision:** typical distance from the target over the last 2 seconds of those flights.
- **Crashes:** share of those calm flights that crashed.
- **Hard-test success:** much harder conditions than anything the models practised (winds of 4 to 6 m/s, gusts of 8 to 12 m/s, 20 to 30% heavier, slow motors, 60 to 80 ms delays, several at once), passed = within 10 cm at the end without crashing. Some are close to impossible, so even a good model passes only part.

**The ranking** (average place on ending within 2 cm, precision and hard-test success; averages over the 5 training runs of each model):

| Rank | Model | Mode | Time per command | Ended within 2 cm | Precision | Crashes | Hard-test success | Fits this laptop? |
|---:|---|---|---:|---:|---:|---:|---:|---|
| 1 | Medium (width 256) | small planner | 13.2 ms | 100% | 1.1 cm | 0.0% | 60% | yes, less margin |
| 2 | Medium (width 256) | full planner | 29.5 ms | 99% | 1.1 cm | 0.6% | 58% | no (too slow) |
| 3 | Small (width 128) | small planner | 6.4 ms | 89% | 1.3 cm | 0.0% | 58% | yes |
| 4 | Medium (width 256) | no planner | 0.3 ms | 62% | 1.6 cm | 0.9% | 58% | yes |
| 5 | Small (width 128) | full planner | 14.5 ms | 67% | 1.8 cm | 0.0% | 56% | yes, less margin |
| 6 | Small (width 128) | no planner | 0.3 ms | 75% | 2.3 cm | 0.0% | 53% | yes |

**Recommendation:**

- **First choice: Medium (width 256), small planner.** The most accurate: 100% of flights end within 2 cm, precision 1.1 cm, no crashes, 60% of the hard tests. 13.2 ms per command: fits, with less margin.
- **Second choice, the safest on time: Small (width 128), small planner.** 89% within 2 cm, 1.3 cm, no crashes, 58% of the hard tests, and only 6.4 ms per command, so it keeps working on a busier laptop.
- **Fallback if the laptop is too slow on the day: no planner** (under 1 ms), but less accurate (75% and 62% within 2 cm) and the medium one crashed in about 1% of the calm flights.
- **Not on this laptop:** the medium model with its full planner (about 30 ms, always late), even though it is almost as accurate as the first choice.

![The ranking: ending within 2 cm, precision, crashes and hard-test success of the six options.](code/src/tdmpc2_training/reports/figures/laptop_pack/ranking.png)

# 2. Why these models: time per command

Measured on this laptop (Intel Core i5-10310U, plugged in, nothing else running), through `deploy_controller.py`, the code a real flight uses: 500 commands each, replaying a simulated gusty flight.

![Time per command for every model and mode, with the 20 ms limit.](code/src/tdmpc2_training/reports/figures/laptop_pack/timing.png)

| Model | Mode | Typical | 99% of commands under | Slowest | Fits? |
|---|---|---:|---:|---:|---|
| Small (width 128) | no planner | 0.3 ms | 0.5 ms | 0.6 ms | yes |
| Medium (width 256) | no planner | 0.3 ms | 0.6 ms | 0.6 ms | yes |
| Final (width 512) | no planner | 0.6 ms | 0.8 ms | 0.9 ms | yes |
| Small (width 128) | small planner | 6.4 ms | 7.3 ms | 7.6 ms | yes |
| Medium (width 256) | small planner | 13.2 ms | 14.2 ms | 14.5 ms | yes, less margin |
| Small (width 128) | full planner | 14.5 ms | 15.6 ms | 18.6 ms | yes, less margin |
| Medium (width 256) | full planner | 29.5 ms | 31.3 ms | 32.3 ms | no (too slow) |
| Final (width 512) | small planner | 31.4 ms | 38.6 ms | 49.1 ms | no (too slow) |
| Final (width 512) | full planner | 69.7 ms | 255.7 ms | 385.5 ms | no (too slow) |

"Yes" = 99% of commands in under 10 ms (half the limit). "Less margin" = under 20 ms. The first command after loading takes 0.2 to 5 seconds (compiling); it happens once, before take-off.

**The same laptop on battery with a browser busy in the background** (measured by accident, kept because it is exactly what can happen in the lab):

| Model | Mode | Plugged in, quiet | On battery, busy |
|---|---|---:|---:|
| Small (width 128) | small planner | 6.4 ms | 24.0 ms |
| Small (width 128) | full planner | 14.5 ms | 61.6 ms |
| Medium (width 256) | no planner | 0.3 ms | 0.7 ms |
| Medium (width 256) | small planner | 13.2 ms | 46.3 ms |
| Medium (width 256) | full planner | 29.5 ms | 95.9 ms |

The planners became 3 to 4 times slower and went over the 20 ms limit; the no-planner modes stayed under 1 ms. **In the lab: keep the laptop plugged in and close other programs.**

# 3. Accuracy in detail

Calm test flights, 550 per option (110 starting points: 50 in the practice area, 30 in a corner never used for practice, 30 outside the area; 5 training runs each). Share of flights ending within each distance:

| Model | Mode | within 10 cm | within 5 cm | within 2 cm | within 1 cm | Precision | Crashes |
|---|---|---:|---:|---:|---:|---:|---:|
| Medium (width 256) | small planner | 100% | 100% | 100% | 39% | 1.1 cm | 0.0% |
| Medium (width 256) | full planner | 99% | 99% | 99% | 29% | 1.1 cm | 0.6% |
| Small (width 128) | small planner | 100% | 100% | 89% | 23% | 1.3 cm | 0.0% |
| Medium (width 256) | no planner | 99% | 99% | 62% | 13% | 1.6 cm | 0.9% |
| Small (width 128) | full planner | 100% | 98% | 67% | 7% | 1.8 cm | 0.0% |
| Small (width 128) | no planner | 100% | 83% | 75% | 12% | 2.3 cm | 0.0% |

With a moderate disturbance (wind 2 m/s, 15% heavier, 10% weaker motors, 40 ms delay), passed = within 10 cm. These tests were never run with the small planner ("–").

| Model | Mode | Wind 2 m/s | +15% weight | −10% motors | 40 ms delay | Hard-test success |
|---|---|---:|---:|---:|---:|---:|
| Medium (width 256) | small planner | –% | –% | –% | –% | 60% |
| Medium (width 256) | full planner | 100% | 100% | 100% | 100% | 58% |
| Small (width 128) | small planner | –% | –% | –% | –% | 58% |
| Medium (width 256) | no planner | 98% | 100% | 100% | 100% | 58% |
| Small (width 128) | full planner | 100% | 100% | 100% | 99% | 56% |
| Small (width 128) | no planner | 100% | 100% | 100% | 100% | 53% |

- Small model: `outputs/batch3/w4_rate_idr_w128/` (new commands, random physics, 16 drones, learning slowed at the end). Medium model: `outputs/batch3/w4_rate_idr_nofix/` (the same at width 256, without the six code fixes, which hurt with these commands). The videos use run `seed_03` of the small model and `seed_04` of the medium model.
- These are the newest models at these sizes. The full final recipe (32 drones, wind up to 3 m/s, wider random physics) was only trained at width 512; training it at width 128 or 256 would probably do better (about 1 hour per run on Narval).

# 4. Wind and delay tests

**How wind works in the simulator.** MuJoCo moves the air at the wind's speed and direction; the drone feels drag from the air moving past it. A 3 m/s wind pushes with about a tenth of the drone's weight, so it has to lean into the wind to stay in place.

**The test.** Every flight starts at rest on the target, 1 m up. Then the wind (and, in some scenarios, a command delay or a heavier drone) changes as described. One flight per option and scenario.

## Wind on off

*Steady 3 m/s wind from 2 s to 6 s, then calm.*

| Model | Mode | Pushed at most | Average distance in the wind | Distance at the end | Most lean | Back within 10 cm |
|---|---|---:|---:|---:|---:|---|
| Medium (width 256) | small planner | 4.5 cm | 3.0 cm | 1.0 cm | 15° | never left |
| Medium (width 256) | full planner | 7.0 cm | 3.3 cm | 1.2 cm | 21° | never left |
| Small (width 128) | small planner | 5.8 cm | 3.5 cm | 0.9 cm | 16° | never left |
| Medium (width 256) | no planner | 4.4 cm | 3.5 cm | 1.2 cm | 9° | never left |
| Small (width 128) | full planner | 5.5 cm | 3.7 cm | 1.6 cm | 17° | never left |
| Small (width 128) | no planner | 4.7 cm | 3.8 cm | 1.1 cm | 11° | never left |

![Wind on off: path seen from above with the wind direction, height, wind, distance from the target and lean.](code/src/tdmpc2_training/reports/figures/laptop_pack/wind_wind_on_off.png)

## Strong wind

*Steady 5 m/s wind from 2 s to 6 s (stronger than any practice).*

| Model | Mode | Pushed at most | Average distance in the wind | Distance at the end | Most lean | Back within 10 cm |
|---|---|---:|---:|---:|---:|---|
| Medium (width 256) | small planner | 14.7 cm | 9.7 cm | 0.8 cm | 27° | 0.0 s after the wind |
| Medium (width 256) | full planner | 12.4 cm | 9.8 cm | 1.3 cm | 24° | 0.0 s after the wind |
| Small (width 128) | small planner | 12.8 cm | 10.5 cm | 0.9 cm | 23° | 0.0 s after the wind |
| Medium (width 256) | no planner | 56.6 cm | 27.5 cm | 1.0 cm | 19° | 0.9 s after the wind |
| Small (width 128) | full planner | 16.7 cm | 11.9 cm | 1.9 cm | 27° | 0.0 s after the wind |
| Small (width 128) | no planner | 14.3 cm | 11.6 cm | 0.9 cm | 20° | 0.2 s after the wind |

![Strong wind: path seen from above with the wind direction, height, wind, distance from the target and lean.](code/src/tdmpc2_training/reports/figures/laptop_pack/wind_strong_wind.png)

## Gust

*8 m/s gust for 1 s at 3 s.*

| Model | Mode | Pushed at most | Average distance in the wind | Distance at the end | Most lean | Back within 10 cm |
|---|---|---:|---:|---:|---:|---|
| Medium (width 256) | small planner | 68.6 cm | 38.5 cm | 0.9 cm | 35° | 0.8 s after the wind |
| Medium (width 256) | full planner | 75.7 cm | 41.2 cm | 1.1 cm | 35° | 0.9 s after the wind |
| Small (width 128) | small planner | 52.5 cm | 27.0 cm | 1.3 cm | 30° | 0.7 s after the wind |
| Medium (width 256) | no planner | 61.5 cm | 36.3 cm | 1.1 cm | 36° | 0.8 s after the wind |
| Small (width 128) | full planner | 59.2 cm | 31.4 cm | 0.9 cm | 33° | 0.9 s after the wind |
| Small (width 128) | no planner | 32.1 cm | 19.0 cm | 0.6 cm | 33° | 0.5 s after the wind |

![Gust: path seen from above with the wind direction, height, wind, distance from the target and lean.](code/src/tdmpc2_training/reports/figures/laptop_pack/wind_gust.png)

## Turning wind

*2.5 m/s wind turning a full circle every 8 s, from 1 s.*

| Model | Mode | Pushed at most | Average distance in the wind | Distance at the end | Most lean | Back within 10 cm |
|---|---|---:|---:|---:|---:|---|
| Medium (width 256) | small planner | 2.7 cm | 1.5 cm | 1.4 cm | 12° | never left |
| Medium (width 256) | full planner | 3.4 cm | 1.7 cm | 1.4 cm | 17° | never left |
| Small (width 128) | small planner | 4.5 cm | 2.0 cm | 1.6 cm | 16° | never left |
| Medium (width 256) | no planner | 3.8 cm | 2.4 cm | 2.5 cm | 8° | never left |
| Small (width 128) | full planner | 4.2 cm | 1.9 cm | 1.8 cm | 15° | never left |
| Small (width 128) | no planner | 5.9 cm | 2.4 cm | 3.5 cm | 10° | never left |

![Turning wind: path seen from above with the wind direction, height, wind, distance from the target and lean.](code/src/tdmpc2_training/reports/figures/laptop_pack/wind_turning_wind.png)

## Gusty

*2 m/s wind with random gusts in every direction, from 1 s.*

| Model | Mode | Pushed at most | Average distance in the wind | Distance at the end | Most lean | Back within 10 cm |
|---|---|---:|---:|---:|---:|---|
| Medium (width 256) | small planner | 3.5 cm | 1.4 cm | 0.9 cm | 14° | never left |
| Medium (width 256) | full planner | 4.9 cm | 1.8 cm | 1.4 cm | 21° | never left |
| Small (width 128) | small planner | 7.2 cm | 2.2 cm | 2.0 cm | 20° | never left |
| Medium (width 256) | no planner | 3.6 cm | 1.7 cm | 1.8 cm | 8° | never left |
| Small (width 128) | full planner | 6.8 cm | 2.7 cm | 2.2 cm | 15° | never left |
| Small (width 128) | no planner | 3.8 cm | 1.9 cm | 2.1 cm | 11° | never left |

![Gusty: path seen from above with the wind direction, height, wind, distance from the target and lean.](code/src/tdmpc2_training/reports/figures/laptop_pack/wind_gusty.png)

## Delay40 wind

*Commands arrive 40 ms late, 3 m/s wind from 2 s to 6 s.*

| Model | Mode | Pushed at most | Average distance in the wind | Distance at the end | Most lean | Back within 10 cm |
|---|---|---:|---:|---:|---:|---|
| Medium (width 256) | small planner | 6.2 cm | 4.5 cm | 2.4 cm | 20° | never left |
| Medium (width 256) | full planner | 5.9 cm | 4.4 cm | 2.3 cm | 18° | never left |
| Small (width 128) | small planner | 10.2 cm | 5.4 cm | 4.7 cm | 29° | 0.0 s after the wind |
| Medium (width 256) | no planner | 6.0 cm | 4.7 cm | 1.9 cm | 11° | never left |
| Small (width 128) | full planner | 10.8 cm | 5.6 cm | 3.8 cm | 27° | 0.0 s after the wind |
| Small (width 128) | no planner | 6.0 cm | 4.2 cm | 2.6 cm | 19° | never left |

![Delay40 wind: path seen from above with the wind direction, height, wind, distance from the target and lean.](code/src/tdmpc2_training/reports/figures/laptop_pack/wind_delay40_wind.png)

## Delay60 wind

*Commands arrive 60 ms late, 3 m/s wind from 2 s to 6 s.*

| Model | Mode | Pushed at most | Average distance in the wind | Distance at the end | Most lean | Back within 10 cm |
|---|---|---:|---:|---:|---:|---|
| Medium (width 256) | small planner | 11.2 cm | 6.7 cm | 4.7 cm | 28° | 2.9 s after the wind |
| Medium (width 256) | full planner | 18.1 cm | 9.4 cm | 5.4 cm | 28° | 1.4 s after the wind |
| Small (width 128) | small planner | 17.4 cm | 5.7 cm | 8.5 cm | 33° | 3.1 s after the wind |
| Medium (width 256) | no planner | 11.3 cm | 4.3 cm | 3.3 cm | 15° | 0.0 s after the wind |
| Small (width 128) | full planner | 23.4 cm | 10.2 cm | 7.1 cm | 31° | – |
| Small (width 128) | no planner | 17.0 cm | 8.0 cm | 4.6 cm | 36° | 0.0 s after the wind |

![Delay60 wind: path seen from above with the wind direction, height, wind, distance from the target and lean.](code/src/tdmpc2_training/reports/figures/laptop_pack/wind_delay60_wind.png)

## Heavy weak wind

*15% heavier drone, 10% weaker motors, 2 m/s wind from 2 s to 6 s.*

| Model | Mode | Pushed at most | Average distance in the wind | Distance at the end | Most lean | Back within 10 cm |
|---|---|---:|---:|---:|---:|---|
| Medium (width 256) | small planner | 12.2 cm | 4.4 cm | 1.7 cm | 9° | 0.0 s after the wind |
| Medium (width 256) | full planner | 6.3 cm | 1.7 cm | 2.3 cm | 10° | never left |
| Small (width 128) | small planner | 18.0 cm | 6.2 cm | 4.2 cm | 10° | 0.4 s after the wind |
| Medium (width 256) | no planner | 8.9 cm | 2.6 cm | 2.7 cm | 6° | never left |
| Small (width 128) | full planner | 12.4 cm | 3.6 cm | 2.6 cm | 11° | 0.0 s after the wind |
| Small (width 128) | no planner | 96.3 cm | 84.9 cm | 46.7 cm | 8° | CRASHED |

![Heavy weak wind: path seen from above with the wind direction, height, wind, distance from the target and lean.](code/src/tdmpc2_training/reports/figures/laptop_pack/wind_heavy_weak_wind.png)

## Everything

*40 ms delay, 10% heavier, 10% weaker motors and gusty 2 m/s wind, all at once.*

| Model | Mode | Pushed at most | Average distance in the wind | Distance at the end | Most lean | Back within 10 cm |
|---|---|---:|---:|---:|---:|---|
| Medium (width 256) | small planner | 10.5 cm | 4.3 cm | 4.6 cm | 16° | – |
| Medium (width 256) | full planner | 11.9 cm | 4.7 cm | 3.1 cm | 21° | – |
| Small (width 128) | small planner | 17.8 cm | 5.5 cm | 3.9 cm | 18° | – |
| Medium (width 256) | no planner | 8.8 cm | 3.5 cm | 2.9 cm | 9° | never left |
| Small (width 128) | full planner | 6.7 cm | 3.4 cm | 3.6 cm | 16° | never left |
| Small (width 128) | no planner | 8.0 cm | 3.1 cm | 2.2 cm | 18° | never left |

![Everything: path seen from above with the wind direction, height, wind, distance from the target and lean.](code/src/tdmpc2_training/reports/figures/laptop_pack/wind_everything.png)

## Leaning into the wind

Left: during a steady 3 m/s wind every option tips about 4 to 6 degrees towards the wind, what the physics needs. Right: when the wind turns a full circle, the direction the drone leans follows it.

![The drone leans into the wind, and follows it when it turns.](code/src/tdmpc2_training/reports/figures/laptop_pack/lean_into_wind.png)

# 5. Finding the limits

Three tests that keep making things harder until the drone cannot hold the 10 cm zone ("limit reached" = outside 10 cm for a full second, or a crash):

## Wind ramp

*Calm for 2 s, then the wind grows by 0.25 m/s every second, up to 7 m/s at 30 s.*

| Model | Mode | Step | Pushed at most | Average distance | Limit reached? |
|---|---|---|---:|---:|---|
| Medium (width 256) | small planner | ramp | 40.8 cm | 7.3 cm | wind 5.1 m/s |
| Small (width 128) | small planner | ramp | 44.2 cm | 8.8 cm | wind 5.1 m/s |

## Delay ladder

*3 m/s wind; commands 0, 20, 40, 60, then 80 ms late (6 s each).*

| Model | Mode | Step | Pushed at most | Average distance | Limit reached? |
|---|---|---|---:|---:|---|
| Medium (width 256) | small planner | commands 0 ms late | 3.6 cm | 2.7 cm | no |
| Medium (width 256) | small planner | commands 20 ms late | 4.2 cm | 3.1 cm | no |
| Medium (width 256) | small planner | commands 40 ms late | 6.7 cm | 4.0 cm | no |
| Medium (width 256) | small planner | commands 60 ms late | 14.1 cm | 6.9 cm | no |
| Medium (width 256) | small planner | commands 80 ms late | 21.7 cm | 10.4 cm | no |
| Small (width 128) | small planner | commands 0 ms late | 5.8 cm | 3.3 cm | no |
| Small (width 128) | small planner | commands 20 ms late | 5.1 cm | 3.2 cm | no |
| Small (width 128) | small planner | commands 40 ms late | 8.5 cm | 4.1 cm | no |
| Small (width 128) | small planner | commands 60 ms late | 25.1 cm | 9.1 cm | no |
| Small (width 128) | small planner | commands 80 ms late | 34.5 cm | 15.8 cm | no |

## Weight ladder

*2 m/s wind; the drone 0, 10, 20, 30, then 40% heavier (6 s each).*

| Model | Mode | Step | Pushed at most | Average distance | Limit reached? |
|---|---|---|---:|---:|---|
| Medium (width 256) | small planner | 0% heavier | 2.5 cm | 1.4 cm | no |
| Medium (width 256) | small planner | 10% heavier | 2.5 cm | 1.4 cm | no |
| Medium (width 256) | small planner | 20% heavier | 2.3 cm | 1.3 cm | no |
| Medium (width 256) | small planner | 30% heavier | 13.0 cm | 4.2 cm | no |
| Medium (width 256) | small planner | 40% heavier | 100.8 cm | 69.1 cm | CRASHED |
| Small (width 128) | small planner | 0% heavier | 3.1 cm | 1.6 cm | no |
| Small (width 128) | small planner | 10% heavier | 3.7 cm | 2.0 cm | no |
| Small (width 128) | small planner | 20% heavier | 3.6 cm | 2.2 cm | no |
| Small (width 128) | small planner | 30% heavier | 36.3 cm | 20.6 cm | 1.0 s into the segment |
| Small (width 128) | small planner | 40% heavier | 97.3 cm | 67.3 cm | CRASHED |

The simulator can delay commands by 80 ms at most, so the delay test stops there.

# 6. The videos

In `outputs/laptop_pack/mujoco_videos/` (MP4, 1280×720). The simulator's own 3D view: the Crazyflie model, the target (red), the 10 cm zone (green ball), the path (dark blue dots), the wind as blue particles carried by the air (slowed down 3 times; they trace curves when the wind turns) and yellow arrows for the wind direction. The text gives the time, wind speed, distance, lean and any delay or weight change. In the limit videos a banner announces each new step and a red banner marks the moment the limit is reached.

- `medium256_plan64x2__delay40_wind.mp4`: Medium (width 256), small planner, commands arrive 40 ms late, 3 m/s wind from 2 s to 6 s.
- `medium256_plan64x2__delay_ladder.mp4`: Medium (width 256), small planner, 3 m/s wind; commands 0, 20, 40, 60, then 80 ms late (6 s each).
- `medium256_plan64x2__gust.mp4`: Medium (width 256), small planner, 8 m/s gust for 1 s at 3 s.
- `medium256_plan64x2__turning_wind.mp4`: Medium (width 256), small planner, 2.5 m/s wind turning a full circle every 8 s, from 1 s.
- `medium256_plan64x2__weight_ladder.mp4`: Medium (width 256), small planner, 2 m/s wind; the drone 0, 10, 20, 30, then 40% heavier (6 s each).
- `medium256_plan64x2__wind_on_off.mp4`: Medium (width 256), small planner, steady 3 m/s wind from 2 s to 6 s, then calm.
- `medium256_plan64x2__wind_ramp.mp4`: Medium (width 256), small planner, calm for 2 s, then the wind grows by 0.25 m/s every second, up to 7 m/s at 30 s.
- `small128_plan64x2__delay40_wind.mp4`: Small (width 128), small planner, commands arrive 40 ms late, 3 m/s wind from 2 s to 6 s.
- `small128_plan64x2__delay60_wind.mp4`: Small (width 128), small planner, commands arrive 60 ms late, 3 m/s wind from 2 s to 6 s.
- `small128_plan64x2__delay_ladder.mp4`: Small (width 128), small planner, 3 m/s wind; commands 0, 20, 40, 60, then 80 ms late (6 s each).
- `small128_plan64x2__everything.mp4`: Small (width 128), small planner, 40 ms delay, 10% heavier, 10% weaker motors and gusty 2 m/s wind, all at once.
- `small128_plan64x2__gust.mp4`: Small (width 128), small planner, 8 m/s gust for 1 s at 3 s.
- `small128_plan64x2__gusty.mp4`: Small (width 128), small planner, 2 m/s wind with random gusts in every direction, from 1 s.
- `small128_plan64x2__heavy_weak_wind.mp4`: Small (width 128), small planner, 15% heavier drone, 10% weaker motors, 2 m/s wind from 2 s to 6 s.
- `small128_plan64x2__strong_wind.mp4`: Small (width 128), small planner, steady 5 m/s wind from 2 s to 6 s (stronger than any practice).
- `small128_plan64x2__turning_wind.mp4`: Small (width 128), small planner, 2.5 m/s wind turning a full circle every 8 s, from 1 s.
- `small128_plan64x2__weight_ladder.mp4`: Small (width 128), small planner, 2 m/s wind; the drone 0, 10, 20, 30, then 40% heavier (6 s each).
- `small128_plan64x2__wind_on_off.mp4`: Small (width 128), small planner, steady 3 m/s wind from 2 s to 6 s, then calm.
- `small128_plan64x2__wind_ramp.mp4`: Small (width 128), small planner, calm for 2 s, then the wind grows by 0.25 m/s every second, up to 7 m/s at 30 s.

# 7. How to try them tomorrow (on this laptop)

All commands run from `~/leetcode/crazyfly`. Nothing here talks to a drone.

```
# 1. Check every option loads and how fast it decides (plugged in, browser closed; about 4 minutes)
.venv/bin/python code/src/tdmpc2_training/wind_demo.py bench --calls 500

# 2. Fly one option through one scenario in the simulator, then redraw the figures
.venv/bin/python code/src/tdmpc2_training/wind_demo.py fly --models medium256_plan64x2 --scenarios gust
.venv/bin/python code/src/tdmpc2_training/wind_demo.py plot

# 3. Make the MuJoCo video of it (about 1 minute)
.venv/bin/python code/src/tdmpc2_training/wind_demo.py render --models medium256_plan64x2 --scenarios gust

# 4. The limit tests and their videos
.venv/bin/python code/src/tdmpc2_training/wind_demo.py limits --models medium256_plan64x2
.venv/bin/python code/src/tdmpc2_training/wind_demo.py render --models medium256_plan64x2 --scenarios wind_ramp delay_ladder weight_ladder

# 5. The real-drone code path, checked against the simulator (about 10 minutes)
.venv/bin/python code/src/tdmpc2_training/check_deployment.py outputs/batch3/w4_rate_idr_nofix/seed_04
```

Options: `small128_policy`, `small128_plan64x2`, `small128_planner`, `medium256_policy`, `medium256_plan64x2`, `medium256_planner`. Scenarios: `wind_on_off`, `strong_wind`, `gust`, `turning_wind`, `gusty`, `delay40_wind`, `delay60_wind`, `heavy_weak_wind`, `everything`, `wind_ramp`, `delay_ladder`, `weight_ladder`.

In Python, one option as it would run in a flight:

```
from deploy_controller import TDMPC2Controller
c = TDMPC2Controller('outputs/batch3/w4_rate_idr_nofix/seed_04', use_planner=True, plan='64x2')
c.warm_up()                               # compile before take-off (about 3 s)
command = c.decide(state)                 # state: position, speed, orientation, gyro (DroneState)
radio = c.to_crazyflie_command(command)   # roll/pitch/yaw rate in deg/s + thrust %
```

# 8. What to do so it works on the real drone

1. **Approval and safety first.** Prof. Bellinger's OK for any hardware step, the lab's safety rules, the net or cage, someone on the kill switch.
2. **Radio.** Install the Crazyradio permission rules (`sudo`, once), plug in the radio, check the laptop sees the drone at `radio://0/80/2M/E7E7E7E703`.
3. **OptiTrack.** Get from the MAPPO team: `NatNetClient.py`, the two IP addresses, the drone's ID in Motive (probably 81) and the flip settings. Their code is in `code/src/tdmpc2_training/hardware/`.
4. **Flight script.** Radio + OptiTrack + the 50-per-second loop + safety (box limit, automatic landing, kill switch), built from the MAPPO team's working script with our model and command conversion. Test it against the simulator first.
5. **Bench checks, propellers off:** readings arrive 50+ times per second; tilting by hand moves the commands the right way; measure the radio delay; measure the thrust per command on a scale.
6. **Check the numbers are inside what the model practised** (delays up to about 40 ms, weight and motors within ±5 to ±15%).
7. **First flights:** the drone's own autopilot takes off to about 0.5 m, the model flies for a few seconds, the autopilot lands. Then longer. Record everything.
8. **If it does not work:** change one thing at a time, check it in simulation, try again.

# 9. Issues and limits

- **Everything here is simulation.** No real flight yet.
- **The 10 cm success bar is too easy now.** Every option passes it; use the 2 cm numbers and precision.
- **Busy laptop = slow planner.** On battery with a browser running, the small planner went from 6 to 24 ms and the medium one from 13 to 46 ms, over the limit. Plug in, close programs, or use no planner.
- **Thrust calibration is unknown.** The thrust conversion uses the simulator's motor curve; the lab had to scale thrust by 0.72 before. Measure it on the bench.
- **The models wobble a little.** Their lean changes by a few degrees all the time, even in calm air. Real motors may react differently: watch for it on the bench and in the first flights.
- **Real wind is not simulator wind.** The simulator's wind is a simple drag on the body; real air also pushes on the propellers, swirls, and bounces off walls and the floor.
- **Position from OptiTrack is not perfect.** Speed is computed from successive positions, which adds noise; the models practised with almost perfect information.
- **Delays add up.** Decision time + radio + OptiTrack. Measure the real total; the limit tests show where each option starts to struggle.
- **5 training runs per model.** Differences of a few points on the hard tests may be luck.
- **Older recipe at these sizes.** The best recipe was only trained at width 512 (too slow here).
- **Take-off and landing are not the model's job.** It only practised hovering near a target 1 m up.
