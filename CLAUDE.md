# CLAUDE.md: Crazyflie hover with TD-MPC2 (Mounir's project)

A plain-language guide to this project, for Mounir and for Claude. Current as of Dec 3, 2026.
The last experiments (Batch 3, waves 1 to 8) finished on Nov 23. Nothing has been flown on a real drone.

---

## 1. The project in five sentences

1. A tiny drone (a Crazyflie) must fly to a point 1 m above the ground and hover there, within 10 cm, for 10 seconds.
2. Everything happens in a simulator (MuJoCo MJX, a physics "video game"), not on the real drone.
3. The drone is flown by a learned "brain" trained with **TD-MPC2**: it learns a model of how the drone moves and uses it to plan.
4. It learns by trial and error from the lab's **reward** (points for being close to the target, −1 for a crash).
5. The goal is a controller that is tough enough to work on the real drone later, which is never exactly like the simulator.

Supervisor: Prof. Colin Bellinger (University of Ottawa). Mounir's code is in `code/src/tdmpc2_training/`.
The rest of the repo is the lab's other work (MAPPO); leave it alone.

---

## 2. Where we are now: the final model

Folder: `outputs/batch3/w6_combo_nofix/` (10 training runs, seeds 0 to 9). Launched by `cluster/launch_b3w6.sh`.

**Its settings**

| What | Setting |
|---|---|
| Commands it sends | thrust + how fast to turn (up to 2 rad/s), through the Crazyflie's own built-in controller ("rate mode") |
| Network size | 512 (`encoder.encoder_dim=512 world_model.latent_dim=512`) |
| Memory | sees the last 5 moments (0.1 s) |
| Training | 1 million steps, 32 drones at once, about 1.2 h on one Narval GPU slice |
| Learning speed | slowed down over the second half of training, to 10% at the end ("LR decay") |
| Random physics in practice | weight ±15%, motors ±10%, motor reaction 10 to 50 ms, controller strength ×0.7 to ×1.4, command delay 0 to 40 ms, wind 0 to 3 m/s |
| Reward | the lab's reward, unchanged (no penalty, no bonus) |
| The six code fixes | off (they hurt with these commands) |

**Its results** (averages over the 10 runs)

| Test | Result |
|---|---|
| Normal tests (train area / never-seen corner / outside the area) | 100 / 100 / 100% |
| Distance from the target while hovering | 0.9 cm |
| Wind 2 m/s | 100% (last time: 1%) |
| Hard "stress" tests, all | 72% (hand-tuned classic PID: 47%) |
| Hard tests every controller can take | 80% (Nov 19 model: 27%) |

A backup version also exists: `outputs/batch3/w8_final_lag3/`. It practised with longer delays. It is tougher with late
commands and slow motors (hard tests 76%) but less precise (2.0 cm). Use it only if the lab shows long delays.

---

## 3. The story so far

- **Batch 1 (October):** every practice flight started from the same spot. The brain memorised one route and crashed from anywhere else.
- **Batch 2 (early November):** random starting spots, 1M steps, 11 runs. The small model ("D") was best:
  78% at the end of training (97% with its best saved copy), about 7 cm from the target, but only 1% in a 2 m/s wind.
  It sent motor forces, which the real Crazyflie does not accept.
- **Prof. Bellinger asked (Nov 9):** a reward-per-step plot, a penalty for jumpy commands, and random physics with small ranges plus a command delay.
- **Batch 3 (Nov 18 to 23):** about 460 trainings in eight "waves":

| Wave | When | What we tried | Runs | What we learned |
|---|---|---|---:|---|
| 1 | Nov 18 | random physics, delay, memory, smoothness penalty, sizes, 8 drones | 35 | brains got worse near the end of training; width 256 was best |
| reviews | Nov 19 | two code reviews | – | no bugs in the task; six small differences from official TD-MPC2, made into on/off "fixes" |
| 2 | Nov 19 | the fixes; 1 to 128 drones at once; benchmark | 98 | 16 to 32 drones = 3.5× faster; our TD-MPC2 copy matches the published one |
| 3 | Nov 19 to 20 | random physics × fixes at 16 drones, plus LR decay | 25 | slowing the learning at the end stops the forgetting |
| fix test | Nov 22 | which of the six fixes matters | 60 | crash prediction helped most (not certain, 5 runs) |
| 4 | Nov 22 | **new commands (rate mode)** | 90 | wind 2 m/s: 3% → 100%. The biggest win |
| 5 | Nov 22 | one change at a time | 50 | normal tests all ~100%, so we wrote harder "stress" tests |
| 6 | Nov 22 | precision bonus; all good changes combined | 35 | combined, without fixes = **the final model** |
| 7 | Nov 22 | small refinements | 50 | observation fix and slow-motor practice help; precision bonus hurts in the combo |
| 8 | Nov 23 | final recipe ± delay practice | 20 | delay practice: toughest (76%) but less precise (2 cm) |

---

## 4. What made the difference

Each "+ points" number = change in hard tests passed, one setting changed at a time, 5 runs each.

1. **New commands.** The brain now sends "thrust + how fast to turn" (what the real Crazyflie takes over the radio),
   and the drone's own built-in controller turns that into motor speeds, like on the real drone. Same model, same training,
   same 10 runs: wind 2 m/s went from 3% to 100%.
2. **Slowing the learning at the end (LR decay).** Stops the brain from getting worse near the end. Without it: −14.
3. **Random physics in practice + memory of the last 5 moments.** About 3× better with extra weight, weak motors and delays.
   Slightly wider ranges: +8.
4. **Practising in wind up to 3 m/s.** +9. Wind 4 m/s now passes 100% too.
5. **Bigger network (512 instead of 256).** +10. Costs speed (see section 7).
6. **32 drones at once.** 3.5× faster training, and +9 (more variety in each round).
7. **Leaving out the six code fixes.** +8. They helped the old commands but hurt the new ones, mostly with delays.
8. **Planner setting "temperature 0.5"** (minor, +6): the planner blends its best plans more evenly.

All together: hard tests 51% → 72%.

## 5. What did not help (so it is off)

- **Penalty for jumpy commands:** commands 5× smoother, but worse with delays and slow motors. Off for now; can be turned back on.
- **Bonus for being very precise:** helped alone, hurt inside the full recipe.
- **Training twice as long (2M steps):** no gain.
- **Bigger planner, planning further ahead:** no clear gain.

---

## 6. How things work, simply

### The commands (before vs now)
- **Before:** the brain sent the twisting forces itself, 50 times a second. Nobody corrected anything in between.
  Also, in the lab's simulator file (`cf2.xml`) those twist commands are scaled by 0.00001, so they were about 1000× weaker than the real motors.
- **Now:** the brain sets a target ("turn right at this speed"). The drone's built-in controller (copied from the Crazyflie
  firmware into `rate_control.py`) checks the gyroscope 500 times a second and adjusts the 4 motors to hit that target.
  Like a thermostat: you set 21 degrees, it keeps checking and correcting by itself.
- What did **not** change: the simulator, the drone model, the task, the reward, what the brain sees, and TD-MPC2 itself.

### Many drones at once on the GPU
A GPU is thousands of small workers doing the same calculation at the same time. We stack 32 drones into one table. One round:
1. **Decide** (GPU, all 32 at once): the brain picks a command for each drone.
2. **Move** (GPU, all 32 at once): the simulator moves all drones 0.02 s. Each drone has its own physics.
3. **Remember:** the 32 experiences go into one shared memory.
4. **Learn** (one after another): 32 small learning steps, one per experience.

Steps 1 and 2 cost about the same for 1 or 32 drones; step 4 cannot be shared. So it gets faster up to about 16 to 32 drones, then stops:
1 drone 3.5 h, 8 drones 1.3 h, 16 drones 1.0 h, 32 drones 0.9 h. The final reward is the same (about 5.2 to 5.3).

### Random physics (domain randomisation)
| | Last time's pilot (failed, 13%) | Final model (works) |
|---|---|---|
| Weight | +0 to +15% (only heavier) | −15 to +15% |
| Motors | −10 to 0% (only weaker) | −10 to +10% |
| Wind | 0 to 3 m/s | 0 to 3 m/s |
| Delay, motor speed, controller strength | not varied | varied |
| Memory of last moments | no | yes, 5 steps |

We started small (±5%, as Prof. Bellinger said), made it work, then widened it once it helped.

### The reward
At every step (50 per second): +0.001 for flying, up to +0.01 for being close to the target, + how many metres closer it got,
−1 for a crash. A flight is 500 steps. A perfect flight scores about 5.5 + the distance it closed at the start, so about 6.
A crash right away scores about −1. That is why the training curve goes from −1 to about 6. The final model gets about 5.9.

### The graphs
- **Learning curve (the normal RL graph):** practice steps on the bottom, reward per practice flight on the side.
  Line goes up = it learns. Data: TensorBoard `episode/return` in each run's `tensorboard/` folder.
- **Reward per step inside one flight:** the bottom axis is the time inside one 10 s test flight, the side axis is the points
  at that moment. Each line is the same model tested after a little, some, or full training. Data: `snapshot_evaluation/reward_per_step.csv`.

### The tests
- **Success:** no crash, and within 10 cm of the target on average over the last 2 seconds.
- **Normal tests:** 50 starts in the practice area, 30 in a corner it never practised from, 30 outside the area. Written as 100/100/100.
- **Disturbance tests:** the 50 practice-area starts with wind, gusts, extra weight, weak motors or delay.
- **Stress tests (`stress_eval.py`):** much harder, beyond anything it practised, written down before seeing any results.
  "Stress score" = share of stress flights passed.
- **"+4 [+1, +8]"** means: best guess +4 points, 95% sure the real difference is between +1 and +8. Range above zero = surely helps;
  range crossing zero = can't tell.

### The classic PID (`pid_baseline.py`)
Three fixed rules, tuned by hand: pull back toward the target, brake when moving fast, and slowly add extra push if it stays off
(capped at about 20% of the drone's weight). It is very precise (0.3 cm) and handles delays and slow motors well. It fails when the
drone is heavier, the motors weaker or the wind stronger, because it needs more extra push than its cap: it drifts 40 to 50 cm away.
Caveat: it was tuned partly after seeing test results, so it is a strong reference.

---

## 7. Speed on Mounir's laptop (open issue)

The drone needs a new command every 20 ms. Measured on this laptop's CPU (Intel i5-10310U) with `bench_latency.py`:

| Model | Full planner (128×3) | Small planner (64×2) | No planner (policy network only) |
|---|---:|---:|---:|
| width 128 (last time's model) | 15 ms ✅ | 6 ms ✅ | < 1 ms ✅ |
| width 256 | 29 ms ❌ | 13 ms ✅ | < 1 ms ✅ |
| **width 512 (final model)** | **175 ms ❌** | **79 ms ❌** | **0.6 ms ✅** |

- The final model **without the planner** runs in 0.6 ms and still passes 99.8% of the normal tests (1.7 cm).
  Its score on the hard tests in that mode is **not measured yet**.
- Mounir wanted a small model that runs on his laptop. Width 512 was chosen for its hard-test score, without checking laptop speed. That was a mistake.
- Width 512 vs 256 (one change, 5 runs): +10 on hard tests, same on normal tests. The full final recipe at width 256 or 128 was **never trained**.
- **To settle it:** train the final recipe at width 256 and 128 (10 runs each), then run every candidate through the hard tests
  in the laptop modes (no planner, small planner). Needs a Narval login.

---

## 8. Short glossary

- **Step:** one decision, every 0.02 s. 1M steps ≈ 5.5 hours of simulated flying.
- **Run / seed:** one independent training. Same recipe, different random numbers. We average over 5 or 10.
- **Arm:** one recipe being tested. **Wave:** a group of arms launched together.
- **Snapshot / checkpoint:** a saved copy of the brain during training.
- **Planner:** before each command, the brain imagines many possible futures with its learned model and picks a good one. Slow.
- **Policy network:** a fast shortcut that answers directly without imagining.
- **Rate mode / torque mode:** new commands (thrust + turn speed) / old commands (thrust + twist forces).
- **Domain randomisation (DR):** changing the physics a little in every practice flight.
- **LR decay:** making the learning steps smaller near the end of training.
- **utd:** learning steps per new experience (we use 1).
- **Saturation:** asking for the maximum command, like flooring the gas pedal.

---

## 9. Where everything is

**Code** (`code/src/tdmpc2_training/`)
- `hover_task.py`: the drone task (random physics, wind, delay, memory, rate/torque switch).
- `rate_control.py`: the copy of the Crazyflie's built-in rate controller.
- `train_hover.py`: training entry point. Settings are Hydra files `tdmpc2_jax/config_b3_*.yaml`.
- `tdmpc2_jax/`: TD-MPC2 (vendored). Changes: LR decay, many-drone memory fix, six optional fixes (all off by default).
- `task_eval.py`, `stress_eval.py`: the tests. `pid_baseline.py`: the classic controller. `bench_latency.py`: speed timing.
- `analyze_wave4.py`, `analyze_stress.py`, `analyze_fixabl.py`, `analyze_parallel.py`: the analyses (print every table).
- `check_hover_task.py`, `check_rate_control.py`: automatic checks. Run them after touching the task or the controller.
- `cluster/launch_b3w*.sh`: the exact launch script of each wave. `cluster/pull_b3.sh`: copy results from Narval.

**Documents** (`code/src/tdmpc2_training/reports/`)
- `BATCH3_EXPLAINED.pdf`: 30-page plain-language explainer of every wave and run (source `BATCH3_EXPLAINED.md`).
- `Mounir_Crazyflie_Weekly_Update_2026-11-23.pptx`: the slides for Prof. Bellinger (built by `make_update_2026_11_23.py`).
- `RESEARCH_LOG.md`: the day-by-day lab notebook. `experiment_registry.json`: every experiment, its question and result.
- Older: `HANDOFF.md`, `NEXT_STEPS.md`, `RESULTS_SUMMARY.md`, `GUIDE.pdf` (Batches 1 and 2).
- Online report (Claude Docs, private): https://claude.ai/artifact/6ZEdebUdxyyQF2a3gD66Yy

**Data**
- Laptop: `outputs/batch3/` (4.4 GB, all test results and learning curves, no trained models). Gitignored.
- Narval scratch: `/scratch/mounirz/tdmpc2/batch3/<arm>/seed_XX/` (purged after 60 days).
- Narval backup with trained models: `/project/def-cbelling-ab/mounirz/tdmpc2_batch3_2026-11-22/batch3/` (121 GB).
- Each seed folder: `evaluation/` (normal tests), `disturbances/`, `stress/`, `snapshot_evaluation/`, `learning_curve.csv`,
  `tensorboard/`, and the exact settings in `.hydra/`.

---

## 10. How to run things (from `~/leetcode/crazyfly`)

```bash
# Analyses (print all the tables)
.venv/bin/python code/src/tdmpc2_training/analyze_wave4.py
.venv/bin/python code/src/tdmpc2_training/analyze_stress.py --ref "w6: COMBINED, no fixes"

# Checks after changing the task or the controller (CPU, slow: run in the background)
.venv/bin/python code/src/tdmpc2_training/check_rate_control.py
.venv/bin/python code/src/tdmpc2_training/check_hover_task.py

# Speed of one decision on this computer
JAX_PLATFORMS=cpu .venv/bin/python code/src/tdmpc2_training/bench_latency.py

# Copy results from Narval (after Mounir logs in with `ssh narval`)
bash code/src/tdmpc2_training/cluster/pull_b3.sh

# Rebuild the PDF or the slides: reportlab / python-pptx / matplotlib are not in .venv
pip3 install --target /tmp/pylib reportlab matplotlib python-pptx
PYTHONPATH=/tmp/pylib python3 code/src/tdmpc2_training/reports/make_guide.py code/src/tdmpc2_training/reports/BATCH3_EXPLAINED.md
PYTHONPATH=/tmp/pylib python3 code/src/tdmpc2_training/reports/make_update_2026_11_23.py
```

---

## 11. Next steps

1. Decide the model size for the laptop (section 7): train the final recipe at width 256 and 128, and test the laptop modes on the hard tests.
2. Measure the real drone on the bench, **no flying**: command delay over the radio, how fast the motors react, thrust per command.
3. Check those numbers are inside what the model practised (delay up to 40 ms, motor reaction 10 to 50 ms).
4. Careful first hover tests in the lab, only with Prof. Bellinger's approval.
5. If it does not work: change one thing at a time, check it in simulation, try again.

---

## 12. Rules for Claude on this project

**Explaining**
- Mounir is new to RL, TD-MPC2 and JAX. Explain from the basics, in plain words, with everyday comparisons. Define every term.
- Tie every claim to a number, file or run. Say clearly what is measured and what is a guess. Correct wrong statements openly.
- Before showing results, say which model, which test group and which snapshot (end of training or best copy) a number comes from.
- Slides for Prof. Bellinger: simple, few words, no jargon, say "last time" rather than dates.

**Working**
- Run anything slower than about 30 s (training, tests, rsync, LibreOffice renders) in the background. Never make Mounir do it.
- Ask before launching new training runs on Narval, before broad rewrites, and before changing lab code outside `code/src/tdmpc2_training/`.
- Every hardware step (flights, firmware, motor commands) needs Prof. Bellinger's approval and the lab's safety rules.
- GPU training is not bit-for-bit repeatable: report averages over runs with 95% ranges. The CPU is the exact referee for code changes.

**Machines**
- Laptop (Linux): repo `~/leetcode/crazyfly`, Python `.venv/bin/python` (3.11, CPU jax 0.7.2, mujoco 3.4.0).
  The VS Code folder `~/CrazyFly` is empty: open the repo folder to work on the project.
- Narval: `ssh narval` (user `mounirz`, account `def-cbelling-ab`, ControlMaster). Every new connection needs Mounir's password + Duo.
  The laptop going to sleep drops the connection. Jobs use `a100_2g.10gb` slices, pieces of at most 3 h.
  Narval copy of the repo: `~/multi-agentCrazyflieLift`. Sync: `git push ssh://narval/home/mounirz/multi-agentCrazyflieLift
  research/batch3-small-dr:refs/heads/from-laptop`, then on Narval `git merge --ff-only from-laptop`.

**Git**
- Branch: `research/batch3-small-dr`. Remote `origin` = `github.com/MounirZouhari/crazyfly`, Mounir's **personal** GitHub.
- Commit as `Mounir Zouhari <zouharimounir1@gmail.com>` (set repo-local). Plain messages in his voice, no AI attribution lines, no long dashes.
- Claude has no GitHub login. Mounir pushes. VS Code's terminal signs in with his work account (403), so push from a normal terminal with
  a personal token: `GIT_ASKPASS= git -c credential.helper= push https://MounirZouhari@github.com/MounirZouhari/crazyfly.git research/batch3-small-dr`.
- `outputs/` (results) is gitignored and too big for GitHub; the data lives on the laptop and on Narval `/project`.
