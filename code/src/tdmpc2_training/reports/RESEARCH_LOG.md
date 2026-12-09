# Research log: TD-MPC2 Crazyflie hover

Chronological record of hypotheses, experiments, results, decisions and
failures. Times are EST. The experiment registry is `experiment_registry.json`;
the full experiment descriptions are in `../EXPERIMENTS.md`.

## 2026-11-01 (Sunday)

**Afternoon: audit after Prof. Bellinger's Oct 12 feedback.**
- Verified in code:
  - The PPO learning-rate schedule never anneals: it is counted in environment steps but stepped per optimizer update, so PPO ran at a constant 3e-3.
  - The PPO auto-reset carries the previous position and previous action into the next episode.
  - The observation divides the target offset by the start distance.
  - Only the final TD-MPC2 checkpoint is kept.
  - The real-drone code skips PPO observation normalisation and caps body rates at 1 deg/s.
- Decision: TD-MPC2 is the focus. PPO stays a historical baseline, its bugs are documented, and it is not rerun.

**Afternoon: measurements that need no training.**
- Decision latency (home, RTX 3060 under WSL2): published planner 10.7 ms median, policy network only under 1 ms; on the CPU 589 ms and 0.26 ms.
- Planner vs policy only on the 11 small 50k agents: planning gave 0.32 m late error vs 0.48 m (better in 7 of 11 seeds, not significant), but 11 vs 3 crashes over 198 flights. A bigger 512x6 planner added nothing (0.31 m).
- Training-step profile (home): one simulated drone about 10 ms per step, GPU busy 25-28% of the time.
- Learning curves of the 1M runs: after first reaching 10 cm, 13-39% of later test points were worse again. Typical late error 6-8 cm; best single points 1.2-1.8 cm.

**Evening: Batch 2 built and validated (commits 8edab5b, 8612881).**
- New code:
  - random starts in an area with a held-out block, and the target offset in metres (both off by default);
  - fixed test groups;
  - snapshots every 100k steps;
  - tests with and without planning;
  - cluster jobs.
- Validation:
  - 23 automatic checks pass.
  - Testing old agents with the old and new code gives identical results, step by step.
  - Training on the CPU gives identical results with old and new code. The GPU is not bit-repeatable: two runs of the old code also differ once learning starts.
  - End-to-end runs at home and on Narval pass.
- Backup of Narval scratch to /project verified.

**20:41-21:44: launch.**
- Test job 7659264 passed (15 min).
- R1 job 7659438 and C1 job 7659439 were submitted with a 10 h limit. They waited in the queue about 50 min: low fairshare, and 10 h jobs are hard to backfill. Plan B was prepared and validated: 3 h pieces that resume from checkpoints, with a fix so a resumed run draws fresh starts and noise (commit 52873af). It was not needed: R1 started 21:38-21:44 and C1 at 21:44.
- R4 job 7659440 finished: Batch 1 agents on the Batch 2 test starts.
  - The 1M single-start agents crash far more often **with** planning than with their policy network only: 66% vs 15% on training-area starts, 91% vs 54% in the held-out block, 3 seeds.
  - Hypothesis H1 (model exploitation): out of the states seen in training, the world model is wrong and MPPI selects actions it wrongly predicts as good, while the policy network is smoother. R1 tests whether training on diverse starts removes this.
- P job 7659441, Narval A100 2/7 slice, native Linux:
  - Published planner 6.1 ms median, 11.7 ms worst; policy only 0.37 ms; 516 ms on 2 CPU cores.
  - One training step: simulate 6.8 ms, plan 10.2 ms, update 2.6 ms (overlapped), 49 steps/s.
  - nvidia-smi reports no utilisation on MIG slices.
- Disturbance tests: Batch 1 1M agents (job 7660609); R1 and C1 queued to start after each seed (jobs 7660720, 7660721, `aftercorr`).
  - `check_disturbances.py` validated the physics: wind drag grows about with speed squared; +15% mass sinks 0.62 m in 1 s (0.64 m predicted).

**21:50: overnight program started** (priorities in `../EXPERIMENTS.md` and the handoff).
- A1 started: re-fly 33 Batch 1 agents with 5 noise seeds x 4 flights each, to split the seed-to-seed spread into evaluation noise vs real agent differences (Q1).

**22:00-22:40.**
- **D pilot launched:** small TD-MPC2 with random starts, 3 seeds x 1M (`config_batch2_random_start_small`), in two pieces of at most 3 h (jobs 7661493, then 7661496 with `aftercorr`), disturbance tests chained (job 7661497). The pieces started immediately: jobs of 3 h or less are scheduled at once on Narval, while 10 h jobs waited about 50 min.
- **Disturbance tests of the Batch 1 1M agents done** (job 7660609, 30 min per seed). Success from 50 training-area starts, planning vs policy only:
  - none: 21% vs 46%
  - wind 1 m/s: 15% vs 15%; wind 2 m/s and above: 0% vs 0%
  - gust 2 m/s: 17% vs 41%; gust 4 m/s and above: 0% vs 0%
  - mass x1.15: 9% vs 36%
  - motors x0.9: 12% vs 40%
  - delay 40 ms: 12% vs 41%

  So for single-start agents, planning is worse under every disturbance. Caveat: these starts are already new for these agents, so this is a combined shift. "Crash" includes leaving the bounds; `eval_disturbances.py` now also records `end_cause` (ground / out_of_bounds) and final height, checked by `check_disturbances.py`.
- **R1 learning check at 75k steps:** crash share falling (home 91% to 64%, training area 99% to 83%). Training speed 46-49 steps/s, expected end about 04:20 plus final tests. C1 learns its single start faster (0% home crashes at 75k).
- **A2 (within-run fluctuations vs training logs), 3 Batch 1 1M runs:** step-to-step changes in test late error do not correlate with changes in any logged training statistic (consistency, reward, value and policy losses, policy log std, value scale). Spearman rho between -0.14 and +0.10, all permutation p > 0.07 before correcting for 18 tests.
  - Level correlations up to ±0.34 in two seeds mostly reflect shared slow trends.
  - Conclusion: the training losses do not reveal when the controller gets worse, consistent with objective mismatch (Lambert et al. 2020).
  - Open question: each learning-curve point is only 3 flights with one noise seed, so part of the fluctuation may be evaluation noise. This motivates the snapshot evaluation (many flights per snapshot).
- **Literature checked** (`LITERATURE.md`): TD-MPC2, TD-MPC, MBPO (model exploitation), objective mismatch, Henderson 2018, Agarwal 2021, Molchanov 2019, Eschmann 2024, Peng 2018.
- **Deployment readiness** written (`DEPLOYMENT_READINESS.md`). New `deploy_controller.py` builds the observation from Crazyflie-style state estimates and refuses to produce a firmware command; `check_deployment.py` tests it in closed loop against the simulator.

**23:00-23:20.**
- **200k check of R1 (11 seeds), pilot criterion "learning occurs": passed.** Crash share at 100k vs 200k:
  - home 64% to 9%; training area 77% to 14%; held-out block 76% to 29%; outside 92% to 74%.
  - Precision not reached yet (median late error about 0.35 m, almost no successes).
- **C1 (single start) specialises.** Home error 0.12 m at 200k. Its held-out crash share went from 56% (150k) to 100% (200k), so generalisation peaks early and then declines. This is the "memorising" effect, now seen during training.
- **Small model with random starts (3 seeds) learns much faster.** About 0% crashes in all groups by 100k; outside crash share 0-6% at 200-225k (big R1 at 200k: 74%); success 17-42%.
  - Decision: scale the small model to 11 seeds (seeds 3-10, jobs 7662436 then 7662437, disturbance tests 7662438), for a credible small vs big comparison (Q9).
  - Snapshot evaluation chained to every Batch 2 seed (jobs 7662439-7662442).
- **Deployment checks pass** (`check_deployment.py`): the adapter's observation equals the simulator's over 300 closed-loop steps for a Batch 1 agent (offset divided by the start distance) and a Batch 2 agent (metres), with planning and without (largest difference 1.9e-6). Commands stay in the actuator limits. The first decision compiles for 20-44 s, so warm-up is required. The latencies in this run are inflated because the GPU was shared.
- **A1 result (Q1): the Batch 1 seed spread was real, not evaluation noise.** 33 agents x 20 flights from the training start:
  - small 50k (Narval): between-seed SD 0.32 m, within-seed SD 0.09 m, ICC 0.93;
  - small 50k (home): ICC 0.94;
  - published-size 50k: ICC 0.52 (many crashes, so flights vary a lot).
  - Batch 1's 3-flight estimate per seed had an SE of about 0.05 m, small next to the 0.32 m spread.
  - Home seed 0 is at 2.3 m on all 20 flights: its Batch 1 "collapse" is a property of the final agent.
  - With the 50k learning curves still improving and the 1M runs converging, this supports "short runs had not finished training".

**23:20-23:45: E, parallel drones (Q5), home RTX 3060, published settings (`bench_parallel.py`).**
- Simulating N drones in one batch costs 8-10 ms for any N from 1 to 128, so the physics parallelises perfectly.
- Planning grows with N: 10.6 ms for 1 drone, 57 ms for 8, 195 ms for 32, 735 ms for 128.
- One learning update (batch 256) takes 12.4 ms.
- Projected training speed with TD-MPC2's default of one update per simulated step: 32 steps/s with 1 drone, 49 with 8, 55 with 128, so at most about 1.7x faster.
  - With 1 update per 8 steps (a different algorithm): up to 136 steps/s.
  - The 1-drone projection (32) matches the measured home training speed (31 steps/s), which validates the cost model.
- Conclusion: TD-MPC2's per-sample costs (planning for every drone, one update per step) scale with the number of drones, unlike PPO, whose updates are shared over large batches. Larger speedups need fewer updates per sample or cheaper planning during data collection. Both change the algorithm and need their own sample-efficiency check.
- A Narval run of the same benchmark is next.

**23:45-00:05.**
- **Model error, validation run:** `model_error.py` on one Batch 1 small agent (50k, seed 4), 3-step latent error:
  - planner flights: training area 0.0003, held-out block 0.0005, outside 0.0009;
  - policy-only flights from the same starts: 0.0003, 0.0003, 0.0006;
  - reward error outside: 0.0055 planner vs 0.0022 policy;
  - crashes outside: 21/30 planner vs 2/30 policy.
  - This fits H1: the model is less accurate on new starts and the planner steers into its weak regions. One agent only.
- **Submitted:** model error for all 25 Batch 1 runs (job 7663280); chained after R1, C1 and small (7663281-7663284); parallel benchmark on Narval (7663279). All 11 small seeds are in piece 1.
- **Mid-run learning curves** (`outputs/batch2/midrun/random_start_1M/analysis/learning_curves_comparison.png`), R1 at about 325k, C1 300k, small 150k-450k:
  - Random-start training generalises to the held-out block: R1 held-out crash share about 10% at 300k, close to its training-area level. The single-start control C1 crashes 40-60% from training-area starts and 70-100% from the held-out block.
  - The small model leads at equal steps: about 0% crashes in the training area and held-out block from 50k, 0-20% outside. R1 is at about 50% outside at 325k.
  - Small-model success is rising, but the points after 175k come from only 1-3 seeds, so they are noisy.
  - To be confirmed by the final 128-flight evaluations.

**00:00-00:15: model error of all 25 Batch 1 runs (job 7663280; `outputs/batch2/model_error_summary_batch1/`).**
- 1M single-start agents (3 seeds):
  - The planner's flights have 2.8 ± 0.7x (training area) and 2.4 ± 0.2x (held-out block) the 3-step latent prediction error of the policy-only flights from the same starts, paired per seed. Outside, 1.1x: both fail there.
  - Crashes, planner vs policy: training area 99/150 vs 22/150; held-out 83/90 vs 48/90.
  - In the last 0.5 s before a crash, the model error is 4.0x that of completed flights.
- Small 50k agents (11 seeds):
  - Planner / policy error ratio 1.4, 1.9 and 1.3; error 7.0x higher before crashes.
  - Error on outside starts is 2.5x that on training-area starts.
- Published-size 50k agents: almost every flight crashes, so this is uninformative.
- **H1 (model exploitation) supported, correlationally:** the planner drives the drone into states where its world model is wrong, and crashes follow rising model error.
  - Alternative explanation: unusual states near a crash are hard to predict whatever caused them.
  - Causal test started: `eval_planner_variants.py` keeps the trained weights but plans more conservatively (sampling spread 0.5 instead of 2, or half the candidates from the policy network). If exploitation is the cause, these should crash less than the default planner.

**00:05: planner variants, validation run.** Small 50k agent, seed 4, same starts and noise for every variant. Success / crash share in training area, held-out block, outside:
- policy only: 0/0%, 0/0%, 0/7%
- planner as trained: 70/6%, 50/23%, 10/67%
- narrower sampling (max_plan_std 0.5): 64/8%, 63/20%, 10/67%, no change
- half the candidates from the policy network: 76/0%, 90/0%, 13/43%

So anchoring the planner to the policy network's proposals removes most of its extra crashes and keeps (even raises) its precision; only narrowing the search does not. One agent only. Submitted for all 25 Batch 1 runs (job 7663755) and chained after R1, C1 and small (7663756-7663773).
- If it holds across seeds, it is a test-time, no-retraining improvement, and causal evidence for exploitation: the crashes come from candidates far from the policy prior.

**00:35: planner variants on all 25 Batch 1 runs** (job 7663755, `outputs/batch2/planner_variants_summary_batch1/`). Paired change vs the planner as trained, mean ± SE across seeds:
- **1M agents (3 seeds), training-area starts:**
  - half the candidates from the policy network: success +15 ± 2 points, crashes -19 ± 1;
  - narrower sampling: +9 ± 2 / -13 ± 1;
  - policy network only: +21 ± 8 / -49 ± 12.
  - In the held-out block and outside, all changes have the same direction but are smaller and noisier.
- **Small 50k agents (11 seeds):** half-policy candidates reduce crashes by 3-7 points (SE 2-4); success changes are within noise.
- **Published-size 50k agents:** crash 95-100% whatever the planner setting.
- **Revised conclusion:** more conservative planning reliably removes part of the planner's extra crashes, consistent in all 3 1M seeds. So exploitation of model errors is one mechanism. It is not the whole story: for single-start 1M agents the policy network alone remains far more robust (63% vs 15% crashes).
  - The seed-4 result (23% to 0% crashes) was an extreme case.
  - Remaining candidates: the value function is wrong off the training data (MPPI ranks plans by model reward plus value); 256 free candidates still allow exploitation.

**00:35: parallel projection on Narval** (job 7663279, 36 min, `outputs/batch2/parallel_projection_narval/`), with 1 update per simulated step:
- **Published size:** simulate 6.0 ms for any N; plan 6.4 ms (1 drone) to 475 ms (128); update 9.7 ms. Projected 45 steps/s with 1 drone, 68 with 8, 74 with 128 (1.6x).
- **Small size:** plan 1.2 to 16.6 ms; update 3.5 ms. Projected 93, 223 and 271 steps/s (2.9x).
- The 1-drone projections match the measured training speeds (46-49 and 88 steps/s), so the cost model holds.

**00:35: health check.** 84 jobs completed, 25 running, none failed. Small pilot piece 1 took 104-112 min per 500k steps; piece 2 is running.

**00:40-00:45: H2 pilot launched.**
- **Hypothesis H2:** planning helps when the world model has trained on the relevant variation (interpolation) and hurts when it has not (H1, extrapolation).
- **Setup:** `crazyflie_hover_dr.py` (new env id `CrazyflieHoverRandomized-v0`, registered lazily so existing runs are untouched). The small model with random starts, plus in every training flight: mass and inertia x1.0-1.15, motor strength x0.9-1.0, steady wind 0-3 m/s from a random direction. The agent does not observe these values.
- **Validated:**
  - the draws stay in range;
  - the flight state matches the draws;
  - the wind in training pushes the drone exactly as in the disturbance tests (0.417 m in 1 s at 3 m/s, both);
  - a 1,500-step training run works.
- **Launched:** 3 seeds x 1M in two 3 h pieces (7664888 then 7664889), with disturbance tests (7664892) and planner variants (7664893) chained.
- **Comparison:** the same tests on the nominal-trained small agents. In-range disturbances: mass, motors, wind up to 3 m/s. Beyond the range: wind 4 m/s, gust 6 m/s, delays.

**02:07: first fully trained Batch 2 agents.** Small model, random starts, seeds 0-2, 1M steps (job 7661496); final tests of 128 flights each (`outputs/batch2/random_start_small_1M/analysis/`). Success / crash share:

| Decision rule | training area | held-out block | outside | Batch 1 starts |
| --- | --- | --- | --- | --- |
| with planning | 95 ± 4% / 0% | 97 ± 2% / 0% | 68 ± 10% / 2% | 94 ± 6% / 0% |
| policy network only | 1% / 0% | 0% / 0% | 8% / 0% | 6% / 0% |
| 64x2 planner | 94% / 0% | 88% / 0% | 69% / 2% | 94% / 0% |

- Median late error from training-area starts: 5.0-6.9 cm per seed.
- With planning vs the Batch 1 1M single-start agents: +75 to +94 points of success (95% bootstrap intervals all far above 0).
- **Planning vs policy only, paired:** +94 [+86, +100] (training area), +97 [+93, +100] (held-out), +60 [+27, +83] (outside). For the single-start 1M agents it was -26 [-46, -8].
- **Interpretation, for when and why the model helps (Q7):**
  - Trained on data covering the test situations, the policy network alone is safe but imprecise (no crashes, about 1% success), and planning with the world model adds the precision.
  - Trained on one start, planning off that data exploits model errors and crashes.
  - So the world model helps where its training data covers the situation, and hurts beyond it.
- 3 seeds; seeds 3-10 due about 03:30.
- **Where the precision comes from** (median late error of full flights from training-area and held-out starts, per seed):
  - planner: 5.1-7.4 cm (horizontal 4.1-7.4 cm, vertical 0.9-2.9 cm);
  - policy only: 15-41 cm (horizontal 13-16 cm, vertical 8-38 cm);
  - 64x2 planner: 5.1-8.7 cm.
- The policy network alone holds the wrong height. Planning corrects it almost entirely, mostly the thrust (hovering needs 76% of maximum thrust, so small biases matter).
- Hypothesis: the policy network, trained to maximise the value with an entropy bonus, has a biased mean thrust, and short-horizon planning against the model's predicted rewards removes the bias.

**02:19-02:27: horizon test (added after the main experiments, eval only).**
- **Question:** TD-MPC2 plans 3 steps (0.06 s) ahead. Would a longer horizon help, or do world-model errors compound beyond the horizon it was trained on?
- **Setup:** `eval_horizon.py` flies the same agent with horizons 1, 3, 5 and 10 (changed only at test time), from the 50 training-area and 30 outside starts, nominal, in 3 m/s steady wind and with 15% extra mass; same sensor noise for every horizon.
- **Validated:** the planner sizes its plan and warm start from the horizon setting (`tdmpc2.py` lines 196-201, `hover_eval.py` line 203), including horizon 1; the pilot ran without errors.
- **Pilot (Batch 1 small agent, seed 4, single start; 380 s at home).** Success / crash from training-area starts, nominal: horizon 1: 0% / 54%; 3: 64% / 10%; 5: 22% / 18%; 10: 2% / 42%. Same ranking with extra mass; everything fails in 3 m/s wind.
- **Reading:** the trained horizon is best for this agent; both shorter and longer horizons are worse. One agent only.
- **Launched:** `cluster/horizon_job.sh` on every Batch 2 agent (small 0-2 now; small 3-10, R1, C1 and randomized chained on their training). Commit b86b66b. `analyze_horizon.py` summarises across seeds.

**02:40-03:00: what the within-run swings consist of, and how the drone flies.** Small random-start agents (D), first finished seeds, all from existing test files.
- **Snapshots (seeds 0-2):** with planning, train-area success swings between about 0% and 100% from one 100k snapshot to the next (within-run SD 0.23-0.45 against 0.05-0.07 expected from 50 flights), but no snapshot of any seed crashed. What swings is the steady-state precision: the median late error of full flights moves between about 3 and 15 cm (once 55 cm), around the 10 cm success threshold, so a shift of a few cm flips almost every flight at once. Success is a threshold measure and amplifies small changes; the continuous late error is now reported next to it (`analyze_snapshots.py`).
- **Policy network alone across snapshots:** no crashes either, but its height offset changes sign between snapshots (-23 to +51 cm). One seed was precise with the policy alone at 300k-400k (100% success) and lost it later. So the policy's imprecision is an unstable offset, not a fixed bias.
- **Command jitter (`analyze_flight_quality.py`, new):** in steady hover (last 5 s), the planner's thrust changes by 31 ± 2% of its range per step and its moments by 34 ± 1%; 49 ± 2% of all steps have a command at its limit. Policy network alone: 7 ± 2%, 8 ± 0.3%, 2 ± 0.3%. The tests use the deterministic planner (`hover_eval.py` line 210: best elite's first action, no added noise), so the jitter is built into how the planner acts: it executes one sampled candidate, and many candidates sit at the limits after clipping. Same pattern for the Batch 1 agents (planner 24-27% thrust jitter, 47-51% saturated).
- **Why it matters:** a real Crazyflie's motors cannot follow commands that jump by a third of their range every 20 ms; the motor dynamics would filter them, which changes the closed loop. This is a deployment blocker not visible in success rates (Q10), and a cost of planning not visible in Q8.
- **Follow-up (eval only), `eval_smoothing.py`:** the same agents with (a) the planner as trained, (b) the first action of the planner's averaged plan, (c) the planner's commands through a 40 ms low-pass filter, (d) the policy alone; each with instant motors and with first-order motor lags of 30 and 60 ms (assumed values to probe sensitivity, not identified Crazyflie values).
- **Validation of `eval_smoothing.py` (Batch 1 small agent, seed 4, 50 starts):**
  - policy network alone: bit-identical to `DisturbedFlightTester`;
  - planner as trained: NOT bit-identical. The same program run twice is bit-identical (50/50 flights), but the new program first differs at steps 2-72 by 1e-8 to 2e-7 (one float32 rounding step) with identical positions before. Differently compiled GPU programs round differently, and the planner's choice between near-tied candidates amplifies it;
  - statistically equivalent over 4 noise seeds: success 66/66, 68/68, 66/68, 64/64%; crashes 10/8, 10/10, 10/10, 10/12%;
  - all variants of the smoothing test run in one compiled program (the variant, filter and lag are inputs), so their comparisons stay exactly paired;
  - the 40 ms filter reaches 63.2% of a step after 40 ms, as it should;
  - jitter on this agent: planner 30.7%, averaged plan 24.4%, filtered 8.8%.

**03:00: a hypothesis for the precision drift (from the reward, not yet tested).** The reward per step (`gpu_training/crazyflie_env.py` lines 293, 321-327) is 0.001 + 0.01 (1 - tanh d) + (previous d - d) - 1 on a crash. Hovering still at 5 cm earns 0.0105 per step, at 15 cm 0.0095: a difference of 0.001 per step. With discount 0.99 the value of hovering is about 1.05, and the difference between 5 and 15 cm about 0.1. In TD-MPC2's value encoding (101 bins over symlog -10..10, bin width 0.2) that is 0.05, a quarter of a bin. Within the 3-step planning horizon the rewards differ by only 0.003. So precision within about 15 cm is weakly anchored by the reward, which may explain why the steady-state error drifts between 3 and 15 cm from checkpoint to checkpoint while crashes stay at zero. Testable next: retrain with a sharper proximity term near the target (for example a Gaussian of width 5 cm) and compare the snapshot-to-snapshot drift.

**03:06: two follow-ups launched (commit 3f9f21b, home and Narval identical, no uncommitted changes).**
- **Smoothing test** (`eval_smoothing.py`, eval only) on the 11 small and 11 R1 agents: jobs 7668917 (small 0-2), 7668921 (small 3-10, after 7662437), 7668922 (R1, after 7659438).
- **Sharp-reward pilot** (`config_batch2_sharp_small`, `crazyflie_hover_sharp.py`): 3 seeds x 1M of the small model, identical to D except an extra reward 0.01 exp(-d^2 / (2 x 0.05^2)) near the target. Tests the 03:00 hypothesis. Jobs 7668941 -> 7668942 (two 3 h pieces), snapshot evaluation 7668947. Validation: bonus values exact; observations, termination and physics identical to the plain task over 600 steps; reward = plain + bonus at every step; a 1,500-step training run with snapshots works. Prediction if the hypothesis holds: smaller final late error and less snapshot-to-snapshot drift than D, with crashes still near zero. Expected done about 07:15 (training) and 07:45 (snapshots).

**03:13: first smoothing-test results (small model, 4 seeds, preliminary).** Training-area and held-out starts; success, then thrust jitter and steps at a limit:
- instant motors: planner as trained 72%, 29.5%, 50%; averaged plan 72%, 23.6%, 1%; planner + 40 ms filter 73% (+2 ± 1 paired), 8.7%, 2%; policy only 25%, 7.2%, 2%.
- 30 ms motor lag: no change for any variant.
- 60 ms motor lag: planner 71%, averaged plan 72%, but planner + 40 ms filter 54% (-17 ± 8 paired): the filter's and the motors' lags add up.
- **Reading so far:** the planner does not need its jumpy commands. Filtering them (or acting on the averaged plan) keeps the precision while making the commands as smooth as the policy network's, and the agents tolerate slow motors. The filter must be sized together with the real motor lag. Waiting for all 11 small seeds and the R1 agents.

**03:20: learning curves at about 850k steps (R1, C1, D, H2; `random_start_1M/analysis/learning_curves_comparison.png`).**
- R1 (published, random starts): crashes from training-area starts near 0 after about 300k, from the held-out block after about 400k; from outside starts still about 30% at 850k, falling slowly. Success (10 cm) only 20-30%.
- C1 (published, single start): 40-60% crashes from training-area starts, 80-100% from the held-out block and outside, throughout.
- D (small, random starts): crashes near 0 everywhere by 50-100k (about 5% outside); success 60-75%.
- H2 (small, randomised physics): crashes like D; success more variable.
- **Reading (mid-run):** random starts remove crashes for both sizes, but the small model learns much faster and is more precise at equal steps. The published model may need more than 1M steps, or a different learning rate, to match it. Final tests will tell.

**03:25: follow-up tests on 8 of the 11 small random-start agents (D).**
- **Model error (H1 check):** along the planner's flights the world model is as accurate or more accurate than along the policy network's (paired ratio 0.73 ± 0.10 training area, 0.70 ± 0.07 held-out, 1.4 ± 0.8 outside), and its 3-step latent error is about 1e-5, 15-30 times below the Batch 1 small agents (3e-4). No sign of exploitation where the data covers the situation.
- **Planner variants:** restraining the planner now costs success (narrower search -10 ± 8, half the candidates from the policy -7 ± 6 points from the training area) instead of preventing crashes. Consistent with the above: nothing to exploit, so the full search is best.
- **Horizon:** 5 steps beats the trained 3 (+15 ± 9 points from the training area, +9 ± 6 outside); 10 steps is no better in the area (-2 ± 15) and crashes more outside (14% vs 5%); 1 step is much worse (-44 ± 16). With an accurate model a slightly longer look-ahead helps; for the inaccurate Batch 1 pilot agent every change from 3 was worse.
- 3 m/s steady wind: no horizon gives any success (0%), and crashes stay low (0-3% in the area): the drone is pushed off target but kept in the air.

**03:24: continuing a finished run elsewhere (prepared, not launched).** Question raised by the curves: is the published model just slower to learn, so that it would catch up with the small one given more steps? `cluster/copy_run_job.sh` copies a finished run (checkpoint with replay buffer, snapshots, history; not the tests) to a new batch folder, where `seed_job.sh` resumes it. Validated at home: a 1,500-step run copied and resumed to 3,000 steps continues from 1,500, extends its learning curve and adds snapshots next to the copied ones. Plan if R1 is still improving at 1M: seeds 0-2 to 2M in three 3 h pieces (1.35M, 1.7M, 2M), about 9 h per seed; it would finish around 13:30, after the handoff, and be reported as still running.

**03:26: R1 extension launched (commit 622b694).** At 850-875k the R1 curves were still improving (success rising from about 20% at 600k to 30% at 800k; outside crashes falling from about 50% to 35%), so seeds 0-2 continue to 2M: copy 7669541 (after R1), then 7669542 -> 7669543 -> 7669544 (to 1.35M, 1.7M, 2M; final tests in the last piece) in `batch2/random_start_2M`. Cost about 3 x 9 h on GPU slices. Expected done about 13:30, after the handoff; to be cancelled before it starts if R1's final tests make it pointless.

**03:30: experiment D final (small model, random starts, 11 seeds; job 7662437 all exit 0).** Success / crashes:
- with planning: training area 78 ± 10% / 0%, held-out 83 ± 10% / 0%, outside 59 ± 9% / 3 ± 2%, Batch 1 starts 80 ± 10% / 0%;
- policy network only: 9-12% success everywhere, no crashes;
- 64x2 planner: as good as the full planner (+2 [-2, +7] points, paired).
- vs Batch 1 small single-start agents: +59 [+35, +81] (training area), +72 [+48, +91] (held-out), +55 [+38, +72] (outside).
- planner - policy (paired): +69 [+30, +96], +74 [+36, +98], +48 [+18, +72].
- Seeds: 8 of 11 at 86-100% from the training area (median late error 4-8 cm); seeds 3, 8, 10 at 54%, 20%, 8% with no crashes (9-13 cm). The first three pilot seeds (95%) were among the good ones; the full set is lower, which is why the scale-up mattered.
- Precision of full flights (training area + held-out): planner 7.4 ± 0.9 cm (horizontal 7.1, vertical 1.6), policy 20.6 ± 3.0 cm (horizontal 15.1, vertical 11.9; height offset +7.9 ± 4.2 cm, but its sign changes between snapshots), 64x2 7.8 ± 0.9 cm.

**03:35: snapshots of 10 small seeds (seed 9 pending).**
- Within-run SD of training-area success from 500k on: 0.10-0.48 per seed, against 0.04-0.07 expected from 50 flights. The swings are real changes of the agent.
- Mostly precision: the median late error of full flights moves between about 4 and 15 cm, sometimes 20-60 cm. Crashes are rare, but not absent: seed 6's 500k snapshot crashed in 44% of the training-area flights (median error 89 cm), then recovered.
- **Best snapshot chosen on the 40 validation starts vs the final one** (test starts): training area +23 ± 12 points, held-out +10 ± 11, outside +8 ± 9. Mean test success from the training area: 96% at the validation-chosen snapshots vs 74% at the final ones. It rescues exactly the weak seeds: seed 8 14% -> 100%, seed 10 2% -> 100%, seed 3 44% -> 76%.
- Policy network alone: best vs final +32 ± 14 points, but from a low level (its error averages 25 cm from 500k on).
- **Reading:** longer training does not remove the within-run drift; choosing the checkpoint on validation starts does most of the job, at the cost of testing every snapshot.

**03:40: disturbances, small random-start agents (11 seeds, 50 training-area starts).**
- Success with planning: none 77%; wind 1 / 2 / 3 / 4 m/s: 60 / 1 / 0 / 0%; gusts 2 / 4 / 6 m/s: 66 / 15 / 0%; mass x1.05 / 1.10 / 1.15: 76 / 74 / 72%; motors x0.95 / 0.90: 76 / 73%; delay 20 / 40 ms: 77 / 76%. Policy alone: 9-10% everywhere (18% at 1 m/s wind).
- Planning minus policy (paired): +61 to +68 points under mass, motor and delay changes, +42 [+14, +69] at 1 m/s wind, +57 [+16, +91] for 2 m/s gusts.
- Crashes: none for either rule up to 3 m/s wind and 2 m/s gusts (0-1%; the drone is pushed off target but stays up). Beyond: planner 41% vs policy 29% at 4 m/s wind, 67% vs 21% for 6 m/s gusts; 71% of the planner's wind crashes are out of bounds.
- **Reading:** for random-start agents, planning keeps the precision under every moderate disturbance, but under strong wind (states never seen in training) it crashes more than the policy network alone, as H1 predicts. Compare the single-start 1M agents: planner 66-100% crashes in every wind condition vs policy 14-100%.

**03:47: snapshots, all 11 small seeds.** Best snapshot chosen on validation vs final, test success: training area +21 ± 11 points (97% vs 76% on average), held-out +9 ± 10, outside +7 ± 8. Within-run SD of training-area success from 500k: 0.34 ± 0.03 (test noise alone: 0.04-0.07). Seed 9 behaves like the good seeds (final = best = 100%). Experiment D is complete except seed 9's policy-only snapshot test.

**03:55: probing the value network near the target (`probe_value.py`, new; no flights).** The drone at rest and level on a grid of points within 30 cm of the target (three planes, 2 cm steps), exact observation (deploy adapter), previous command a plain hover; value = mean of the value networks for the policy's action. 9 snapshots of small random-start agents: precise ones (seed 10 at 400k, seed 8 at 700k, seed 2 at 400k, seed 5 at 1M; flown errors 3-7 cm) and imprecise ones (seed 10 and seed 8 at 1M, seed 2 at 500k, seed 3 at 500k and 1M; 10-56 cm).
- In every snapshot the value is almost flat around the target: it changes by 0.000-0.004 within 10 cm and 0.003-0.012 within 20 cm, on a value of about 1.06-1.11. It is even slightly higher away from the target (the reward's improvement term lets a drone that is away still collect that distance), but a value that matched the rewards would rise by about 0.1 per 10 cm; the learned one rises by a few thousandths.
- Precise and imprecise snapshots look the same, so the value's shape does not explain which checkpoints drift.
- **Reading:** the value network does not resolve positions within about 20 cm of the target. The precision must come from the world model's predicted rewards summed over the planning horizon (the improvement term gives about 1 per metre over the 3 steps). This fits three results at once: the policy network alone, trained against the value, is imprecise (21 cm); a horizon of 1 step, which leans on the value, is much worse (-35 points); a horizon of 5 is slightly better (+11). It also supports the sharp-reward pilot: a reward that is steep within 5 cm gives both the predicted rewards and the value something to resolve.

**08:45: final results of R1, C1, H2 and the reward pilot (pull + `analyze_all.sh`, 242 s, no errors).** 294 Slurm tasks completed since the launch, none failed; only the R1 extension (7669543 running, 7669544 queued) is left.

**R1 final (published model, random starts, 11 seeds; 7659438 all exit 0).** Success / crashes:
- with planning: training area 46 ± 8% / 0%, held-out 39 ± 9% / 2 ± 1%, outside 20 ± 6% / 26 ± 5%, Batch 1 starts 39 ± 10% / 0%;
- policy network only: 60 ± 11% / 0%, 64 ± 13% / 0%, 40 ± 10% / 6 ± 2%, 65 ± 11% / 0%;
- 64x2 planner: 58 ± 9% / 0%, 46 ± 12% / 0%, 32 ± 7% / 9 ± 2%.
- vs C1 (with planning): +20 [+1, +39], +34 [+17, +51], +20 [+9, +32]; vs Batch 1 published 1M: +26 [+7, +45], +37 [+20, +52], +17 [+7, +30].
- vs D (small model): -32 [-57, -5], -44 [-68, -18], -39 [-59, -18].
- planner - policy (paired): -15 [-37, +10], -25 [-47, -1], -20 [-40, +0]; planner - 64x2: -12 [-24, +3], -8 [-24, +10], -12 [-18, -6].
- Precision of full flights: planner 12.7 ± 1.5 cm (horizontal 12.4, vertical 1.6), policy 9.3 ± 1.4 cm, 64x2 9.9 ± 1.1 cm. Seeds: median late error 6.6-18.7 cm; 4 seeds above 15 cm.
- The learning curves and the snapshots still rise at 1M (training-area success of the snapshots 0.26 at 600k, 0.34 at 900k, 0.42 at 1M; late error falling from about 20 to 13 cm): R1 has not finished learning. The extension to 2M (seeds 0-2) is the right test and keeps running.
- **Reading:** random starts help the published model too (no crashes inside the area, +20 to +34 points over C1), but at 1M it is much less precise than the small model, and its full planner is worse than its own policy network and than a smaller search.

**R1 follow-ups.**
- Model error, planner / policy (paired): 1.17 ± 0.07 (training area), 1.49 ± 0.08 (held-out), 2.00 ± 0.14 (outside), and 4.4 times higher in the last 0.5 s before a crash. Between the small random-start agents (0.68) and the single-start agents (2.4-2.8).
- Planner variants: narrower search +10 ± 3 / +11 ± 6 / +8 ± 4 points, half the candidates from the policy +13 ± 8 / +8 ± 9 / +12 ± 4; outside crashes fall from 26% to 15% and 10%. Restraining the search helps: some exploitation even inside the training distribution.
- Horizon: 1 step -5 ± 6, 5 steps -0 ± 6, 10 steps -13 ± 7 (training area); in 3 m/s wind crashes grow with the horizon (11, 32, 41, 49% for 1, 3, 5, 10 steps).
- Smoothing: averaged plan +2 ± 2 (keeps precision, saturation 46% -> 1%); 40 ms filter -11 ± 3 (unlike D, where it is free); motor lag 30 / 60 ms costs the planner 8 / 19 points but the policy network nothing (61, 61, 59%).
- Disturbances: the planner is below the policy network under every condition (-17 to -37 points); in 3 m/s wind the planner crashes in 32% of the flights, the policy network in 0%.
- Snapshots: best (validation) vs final, planner +7 ± 4 points (49% vs 42% from the training area). **Policy network alone at its validation-chosen snapshot: 90 ± 6% / 81 ± 11% / 59 ± 8% test success (training area / held-out / outside), 0 / 0 / 6% crashes, median late error 7.2 cm**, vs 60 / 62 / 39% at the final snapshot (+30 ± 9 points). This is as good as the small model's planner at its final snapshot, at 0.3 ms per decision instead of 11 ms on a CPU.
- Value probe (seeds 7 and 3 at 1M): flat like the small model's (0.001-0.002 within 10 cm, 0.005-0.007 within 20 cm).

**C1 final (published model, single start, metric target; 3 seeds).** Planning: 26 ± 7% / 35 ± 10% (training area), 4 ± 3% / 82 ± 11% (held-out), 0% / 92 ± 4% (outside). Policy network: 47 / 15%, 18 / 54%, 0 / 98%. C1 - Batch 1 published 1M: +6 [-9, +21], +2 [-3, +8], -2 [-3, +0]: the metric target offset changes nothing; R1's improvement comes from the random starts. Same exploitation signature as Batch 1 (planner / policy model error 1.68 ± 0.35; narrower search -10 points of crashes).

**H2 final (small model, random starts + randomised mass, motors, wind; 3 seeds).**
- Without disturbance: planning 13 ± 7% / 0% (training area), 7 ± 4% / 0% (held-out), 4 ± 4% / 0% (outside); policy network 34 ± 31% / 0%. Precision of full flights 14.3 ± 2.0 cm (planner), 12.5 ± 2.9 cm (policy), vs 7.4 cm for D.
- H2 - D (planning): -65 [-86, -42], -76 [-94, -55], -55 [-73, -35].
- In wind: crashes at 4 m/s 34% (D 41%), 6 m/s gusts 55% (D 67%); late error of full flights at 3 m/s 47 cm (D 67 cm). At 2-3 m/s no success for either.
- Planner - policy: -21 [-80, +16] (3 seeds, wide).
- **Reading:** H2 not supported in this pilot. Training on varied physics bought a little robustness in strong wind but cost most of the precision in calm air, and the planner does not beat the policy network. A likely reason: the agent sees no history, so it cannot tell which mass or wind it is flying in, and its world model predicts an average; that average is wrong in every particular case. Testing this needs a history or an estimate of the disturbance in the observation.

**Reward pilot final (sharp reward near the target, small model, 3 seeds).**
- Final snapshots: planning 37 ± 19% / 0% (training area), 66 ± 33% / 0% (held-out), 23 ± 17% / 2 ± 2% (outside); D - pilot +41 [+7, +78] from the training area. Seed 2's final snapshot is at 0%.
- Best snapshot on validation: 91 ± 5% / 78 ± 19% / 47 ± 3% (D: 97 / 91 / 70%).
- Drift from 500k: success SD 0.25 ± 0.04 (D 0.34 ± 0.03; test noise 0.06-0.07); median late error per snapshot 9.3 cm on average (D about 10 cm); late-error SD 2.6 ± 0.6 cm (D 11.0 ± 3.2 cm, driven by excursions); snapshots with a median error above 20 cm: 0 of 18 (D 9 of 66).
- Value probe (6 snapshots): the value now peaks at the target: it drops by 0.03-0.05 at 10 cm and 0.07-0.13 at 20 cm (D: about 0.00), and its maximum is 2-3 cm from the target in 3 of 6 snapshots.
- **Reading:** the extra reward is learned (the value now sees the target), and the large excursions of precision disappeared in these 3 seeds, but the typical precision and the swings of success around the 10 cm threshold are unchanged. So the flat value was not the cause of the drift. Not a cure; a pilot that narrows the search.

**09:30: documents finished.** `GUIDE.pdf` complete with every final result (66 pages; Section 5.18 waits for the 2M run), `BATCH2_EXPLAINED.pdf` (a 14-page plain-language version: the experiment names, what each one is for, the results by question, where every file is), `RESULTS_SUMMARY.md`, `SUPERVISOR_UPDATE.md`, `NEXT_STEPS.md`, `HANDOFF.md`, registry statuses. Batch 2 copied to `/project` (scratch purge). Still running: R1 to 2M (7669543, then 7669544).

**12:00: R1 continued to 2M steps, final (seeds 0-2; 7669542-7669544 all exit 0; backed up to /project, 901 files, identical).** Paired, same seeds at 1M -> 2M, success / crashes:
- planning: training area 66/0 -> 72/3%, held-out 65/2 -> 75/7%, outside 33/22 -> 24/58%; typical final error per seed 12.3, 8.8, 7.7 -> 7.2, 10.3, 3.1 cm;
- 64x2 planner: 51/0 -> 70/0%, 33/0 -> 70/0%, 39/6 -> 57/22%;
- policy network only: 36/0 -> 29/0%, 53/0 -> 30/0%, 20/3 -> 18/34%.
- **Reading:** the second million adds a few points and precision inside the area, much less than the first million, and makes the agents crash far more from outside starts. Hypothesis: the replay buffer holds 1M transitions, so from 1M on it discards the early, wide-ranging flights; the agent then trains only on competent flights inside the area and specialises. Both the planner and the policy network crash more outside, which points at the data. To check: distance distributions in the 1M and 2M buffers. At 2M the published planner is level with the small model at 1M inside the area and far less safe outside, after about 14 h of training against 4 h.
- 300 Slurm tasks completed for Batch 2 in total, none failed. Guide Section 5.18, the summaries and both PDFs updated.

## 2026-11-18 (Wednesday): Batch 3, wave 1

Context: STATUS_2026-11-09.md (small model carried forward; Prof. Bellinger asked for a reward-per-step plot, a penalty on command changes, and domain randomisation with small ranges plus a command lag). Work moved to a new laptop; Batch 2 results pulled from Narval (`pull_results.sh`, all seeds present). Branch `research/batch3-small-dr`.

**Code.** `hover_task.py`: one functional (vmapped) hover task for training and tests, options for centred mass/motor ranges, wind, per-flight command lag, stacked observation memory and a smoothness penalty; `HoverVectorEnv` simulates num_envs drones per GPU call (selected in `train.py` by an `env.task` block). `task_eval.py`: final tests, disturbances (Batch 2 set + mass 0.95, motor 1.05, wind 0.5, two combined conditions) and every snapshot with the reward per step, in one process. `analyze_batch3.py` compares everything with D.

**Validation (`check_hover_task.py`, CPU).** With default options the new task reproduces the Batch 2 environment: rewards and ends bit for bit, observations to 6e-11 (float rounding). Lag L = commands shifted by L (exact). Memory stacks the right frames. Mass, motor and wind act in the right direction. Penalty = w|Δa|² exactly. Sampled physics centred (mean mass 1.0002, motor 1.0000). Vector env: valid distinct starts, next-step autoreset, episode stats, truncation at 500, reproducible per seed.

**Finding (lab environment).** The observation's previous-command slot after command a_t holds a_(t-1): the lab builds the observation before recording the new command. Known to `deploy_controller.py` (it reproduces the timing); the Batch 3 task keeps the timing and uses the command *sent* (what a real controller knows).

**Bug found and fixed (vendored TD-MPC2 replay buffer).** `SequentialReplayBuffer.insert` with several environments and a partial mask (some drones just reset) indexed all write positions against only the unmasked envs and crashed. Fixed to write each env at its own position; identical when all envs are inserted, so every single-drone run (Batch 1, 2, 3) is unaffected. Found by the 8-drone smoke run before any cluster time was spent; the two parallel experiments were cancelled before starting and are resubmitted with the fix.

**Smoothness weights from data.** D's planner (final tests, after 2 s) changes its command by |Δa|² = 2.49 per step ([-1, 1] units) while earning 0.010 reward per step; 15% of commands saturated. w = 0.001 costs D-like flying 25% of its reward, w = 0.003 74%: a moderate and a strong push.

**Launched 21:35 (Narval, a100_2g.10gb, 3 seeds each, 1M steps, two 500k pieces + tests):** H3a `batch3/dr_lag` (9794653-5), H3b `batch3/dr_lag_memory` (9794656-8), S `smooth_w0.001` (9794659-62), `smooth_w0.003` (9794664-6), W `width_64` (9794671-3), `width_256` (9794674, 9794685-6), D on the Batch 3 tests, 11 seeds (9794687). Registry: B3-* entries.

**21:45-22:15: validation finished.** `check_hover_task.py`: all 21 checks pass (+ the replay-buffer test). 8-drone smoke run (2,400 steps, CPU): pre-training, partial-mask inserts (24 episodes ended at different times), checkpoints, snapshots and learning curves all correct. Resume of a memory run from its checkpoint works (piece 2 of every run). `check_task_eval.py` on D seed 0 at 1M, 6 starts, same seed: policy network alone identical to the Batch 2 tester (positions within 1e-6 m); planner: same ends, late errors within 0.6 cm, commands equal to 3e-5 for the first 72-216 steps, then the choice of elite plans flips and paths differ by millimetres. **Finding:** the planner amplifies a float-rounding difference (6e-11 in the observation) into a different flight after 1.5-4 s, while the policy network does not. Part of what looks like checkpoint-to-checkpoint precision drift can therefore be the planner's own sensitivity; testing every agent with several test seeds would size it (open question 2 of NEXT_STEPS.md).
**Parallel runs resubmitted 21:43 with the buffer fix:** `batch3/parallel8` (9795482-3), `batch3/parallel8_utd05` (9795484-5). At 22:00 the first pieces of H3a, H3b, S and W were running at 90-97 env steps/s (width 256: 76; width 64: 154), no errors in any log.

## 2026-11-19 (Thursday): wave 1 results, two code reviews, TD-MPC2 fixes, wave 2

**Wave 1 finished overnight** (77 job pieces completed, none failed; not monitored overnight: the session had no scheduled checks and the Narval login expired at ~5:00). Pulled with `pull_b3.sh`.

**Final-snapshot results misled.** Graded at the final snapshot (success train/held-out/outside): D 76/82/62, H3a 57/33/33, H3b 67/69/43, S0.001 73/68/47, S0.003 43/53/33, W64 4/6/0, W256 97/86/84, P8 25/13/14, P8-half 75/96/44. At the snapshot chosen on the 40 validation starts: D 97/89/62, H3a 89/66/54, **H3b 98/100/68**, **S0.001 100/100/73**, S0.003 97/100/74, W64 24/13/1, **W256 100/93/81**, P8 92/69/46, P8-half 99/93/48. Every run peaks (mostly 300-700k) and then drifts; the final snapshot penalises the runs that drift most. Learning curves: H3a 58% at 400-600k vs 46% at 1M; W256 is the only run still improving at 1M (88%). **Reading:** the late-training drift, not domain randomisation, is the main problem; width 256 drifts least.
**Width 256 vs D (final snapshot, seed means, 95% bootstrap over seeds):** outside +29 [+6, +51], wind 1 m/s +41 [+19, +63], combined shift +40 [+18, +62], delay 1 step +20 [+1, +42]; 3 seeds (D 11): needs replication.
**Failure mode:** no crashes in any nominal or in-range test; failures are precision (late error just above 10 cm). DR runs (final snapshot) hover 2-4 cm high (1.024/1.038 m vs 1.008 for D) and drift more in 1 m/s wind (11-16 cm vs 9 cm).
**CPU latency (this laptop, i5-10310U):** planner 128x3: width 64 7.6 ms, 128 15.1 ms, 192 21.0 ms, 256 28.8 ms; planner 64x2: 3.3 / 5.7 / 9.0 / 12.8 ms. W256 with 64x2 scores 97/87/87% (final snapshot).
**Training-path physics check** (`check_training_dynamics.py`): in HoverVectorEnv each drone holds its own wind/lag, drifts along its own wind (cos > 0.98) and climbs/sinks in order of its motor/mass ratio. (First version counted a drone that crashed and restarted; fixed.)

**Independent review of the Batch 3 code (subagent):** no implementation bugs; physics reach the vmapped training path per drone; lag, history, penalty, autoreset, buffer fix, resume all correct. **Design flaw found:** with the lab's timing the observation never contains the command the agent sent last (a_(t-1)): with lag 1 that is the command about to act, and the smoothness penalty is measured against it. Wave 1's lag and smoothness experiments were run with this handicap. Fix: `obs_command: latest`. Also: check_hover_task's reset check was vacuous (fixed).
**Audit of the vendored TD-MPC2 against the official code (subagent, verified in the code):** core losses, targets, masking and MPPI match. Bugs/differences: value dropout always on (also for TD targets and planning; official turns it off); the policy entropy term ~4x weaker than official; policy Adam eps 1e-8 (official 1e-5); a finished flight's plan warm-starts the next flight; crashes not modelled (`predict_continues: False` although crashes end flights). Upstream (ShaneFlandermeyer/tdmpc2-jax) has no later fix except dropout-off in evaluation planning (develop f6a57ed).
**Fixes implemented behind settings (default = old behaviour):** `tdmpc2.q_dropout_off`, `tdmpc2.official_entropy`, `world_model.policy_adam_eps`, `fresh_plan_after_reset`, plus `predict_continues`. Found while testing: Ensemble's nn.vmap drops keyword arguments, so a train=False flag never reached the dropout layer; implemented as a dropout-free forward pass on the same parameters. `check_tdmpc2_fixes.py`: with every fix off, 27 quantities after 3 updates and 2 decisions are bit-identical to the previous commit; each fix verified numerically. DMC wrapper fixed for gymnasium >= 1.0 (metadata None crashed SyncVectorEnv; EGL unavailable: MUJOCO_GL=off).

**Wave 2 launched 10:00-10:03** (3 seeds, 1M steps, all fixes + obs_command latest): `w2_d_fixed` (D + fixes: do the fixes stop the drift?), `w2_dr_mem_fixed` (DR + lag + memory), `w2_dr_mem_fixed_w256` (same at width 256), `w2_d_fixed_p8` / `_p8h` (8 drones, utd 1 / 0.5), `w2_d_fixed_p32` / `_p32q` (32 drones, utd 1 / 0.25): parallelisation measured on the same task and algorithm. **DMC benchmark** (published size, 1 env, 500k steps, 2 seeds): walker-walk and cheetah-run, unfixed and fixed, to compare the vendored TD-MPC2 with the published TD-MPC2 curves. **Best-snapshot tests** of all 35 wave-1 runs (`b3_best_job.sh`, 9847101): disturbances at the validation-chosen snapshot. Job ids in `$SCRATCH/tdmpc2/batch3/job_ids.txt`.

**Wave 2 results (pulled 15:10; 3-5 seeds, best = snapshot chosen on the 40 validation starts, success train/held-out/outside).** D + fixes (`w2_d_fixed`, seeds 0-4) vs D seeds 0-4: best 99/98/65 vs 92/81/65 (+8 [-8, +27] on the mean of the three sets), final 56/56/44 vs 85/86/60 (-25 [-60, +12]). DR+lag+memory + fixes vs without: best unchanged (+0 [-6, +7]), final -25 [-72, +34]. Width 256 + DR+mem + fixes (1 drone): best 99/100/79, final 66/66/58, below width 256 alone (best 100/100/94, final 96/81/88, steady 1 m/s wind 100%). At 8 drones with all updates the fixes raised the final snapshot (no fixes 22/17/17 -> 58/61/33). **Reading:** the fixes keep or improve the best snapshot but did not stop the late drift at one drone; width 256 alone was the strongest single-drone model.

**Best-snapshot selection checked (72 runs).** The validation-chosen snapshot scores 69.6% on the three test sets, the best snapshot in hindsight 71.8%, the final snapshot 39.5%; mean rank 1.6 of 10; validation 83.5% vs train-area test 83.1% (no visible selection optimism); tie-breaking on late error changes nothing (69.7%). **Limitation:** validation flights use nominal physics (no wind, mass 1, no lag), so selection does not favour robustness. Not standard in RL benchmarks (official TD-MPC2 reports the current model); reported alongside the final snapshot.

**Parallel sweep complete (15 settings, 5 seeds; D's task and model + fixes; `analyze_parallel.py`, figures `outputs/batch3/analysis/parallel_*.png`).** Hours per 1M env steps: N=1 3.51, N=2 2.15, N=4 1.64, N=8 1.29, N=16 1.00 (3.5x), N=32 0.93, N=64 0.90, N=128 0.92 (utd 1); utd 0.25: 0.93 (N=4) down to 0.35 (N=64-128). Best-snapshot outside vs N=1 (65%): N=16 utd 1 61% (-4 [-32, +25]), N=8 utd 0.25 63%, N=64 utd 1 27% (-38 [-67, -7]), N=16-128 utd 0.25 18-41%. Final snapshot (N=1 56/56/44, N=16 40/33/31) is too unstable to separate settings. **Reading:** wall-clock saturates at 16-32 drones (updates dominate); quality holds to ~16-32 drones at utd 1 and drops beyond; cutting updates costs quality beyond 8 drones.

**DMC benchmark (published size: latent 512, batch 256, planner 512x6; 500k steps, 2 seeds; training-episode return over the last 25k steps vs the official eval CSV, both with action repeat 2).** walker-walk: official 979, unfixed 985/981, fixed 984/984. cheetah-run: official 758, unfixed 876/873, fixed 905/916. **The vendored TD-MPC2 reproduces (or exceeds) the published results; the fixes do not hurt.** The drone's problems come from the drone configuration, not a broken implementation.

**Official repository read (nicklashansen/tdmpc2).** Confirms each Batch 3 fix (pre-tanh entropy x action_dim, policy Adam eps 1e-5, no dropout in targets/planning, planner reset at t0, `episodic=true` for tasks with termination; the official trainer refuses termination without it). Remaining differences: our hidden width is tied to latent_dim (width 128 = 0.39M parameters, width 256 = 1.37M; official presets 1M / 5M default, hidden 384 / 512); batch 64 vs 256; planner 128x3 vs 512x6, temperature 1 vs 0.5 (latency); planning/policy Q = mean of 5 heads vs mean of 2 random; 100 vs seed_steps pre-training updates. No vectorised environments, no LR schedule and no checkpoint selection upstream.

**Wave 3 (launched 15:59, finished overnight, 5 seeds, width 256, 16 drones, utd 1, 1M steps; Narval login lost 17:15-13:00 the next day, so not monitored).** Changed from a single "final recipe" to a 2x2 (DR x fixes) + LR-decay arm because of the wave-2 results above.

## 2026-11-20 (Friday): wave 3 results

All 25 trainings and 25 test jobs completed, none failed. Best (validation-chosen) / final snapshot, success train/held-out/outside; mean over the three sets with the 64x2 planner (laptop-fast, 12.8 ms on the i5 CPU):

| setting | hours | best | final | final 64x2 |
|---|---:|---|---|---:|
| w256 | 1.01 | 72/53/44 | 27/26/23 | 22% |
| w256 + fixes | 1.13 | 100/94/79 | 62/66/45 | 53% |
| w256 + DR+lag+mem | 1.05 | 100/95/90 | 66/44/74 | 71% |
| w256 + DR + fixes | 1.20 | 90/95/72 | 71/61/58 | 76% |
| **w256 + DR + fixes + LR decay** | 1.11 | **100/100/89** | **93/100/79** | **96%** |
| ref: w256, 1 drone, 3 seeds | 3.39 | 100/100/94 | 96/81/88 | 92% |

Final-snapshot disturbances, decay arm: wind 0.5/1 m/s 92/92%, gust 2/4 m/s 94/80% (1-drone w256: 86/2%), mass 1.1/1.15 95/96%, motor 0.9 95%, delay 1/2 94/98%, combined 1 94%; wind 2 m/s 5%, combined 2 3% (outside the trained wind range).
Effects (difference of seed means, 95% bootstrap): **LR decay** (vs DR + fixes): final mean +27 [+3, +57], best +11 [+2, +23], wind 1 m/s +34 [+7, +65], combined 1 +41 [+18, +69]. **Fixes without DR:** best +35 [+9, +65]. **DR without fixes:** best +39 [+14, +68], final outside +51 [+26, +73]. With both, adding either is mixed (fixes with DR: best -9 [-22, +0]).
**Readings.** (1) Decaying the learning rate over the second half largely removes the late-training drift: the final snapshot (91% mean) is close to the best (96%), so deployment no longer depends on snapshot selection. (2) At 16 drones, width 256 without the fixes collapses (final 25%) although the same model is excellent at one drone; the fixes are needed for parallel collection (same pattern at 8 drones in wave 1). Hypothesis, untested: the stale plan carried across resets, which happen almost every step with 16 drones. (3) Recipe for the firmware-command work: width 256, DR+lag+memory, fixes, LR decay, 16 drones utd 1 (~1.1 h per 1M steps). Open: wind >= 2 m/s (outside the trained range), which fix matters for parallel collection, batch 256.

## 2026-11-22 (Sunday): wave 4 (rate commands) and the fix ablation launched

**Not launched on Nov 20.** The wave-4 code (rate commands through a simulated firmware rate controller, cascaded PID baseline) was written on Nov 20 but never committed or submitted; found on Nov 22 (no w4 jobs, no folders). Committed as f6d5f1f.
**Validation (laptop CPU).** `check_rate_control.py`: all checks pass (PWM/force round trip, cflib signs and thrust %, firmware frame decode, gyro = free-joint body rate, level hover 5 s, step responses roll/pitch 90 % rise 40 ms overshoot 8 %, yaw 400 ms, physics directions, PWM limits, lag equivalence, 16-drone vector env with DR, config round trip, PID 100 % on train_area). Narval smoke (`batch3/smoke_w4`, 30k steps, 16 drones, idr config): runs, checkpoints, test flights; ~1-2x the torque mode's time per step.
**Command smoothness of the wave-3 recipe** (torque, final snapshot, hovering after 2 s): |Δa|² = 2.63 per step on the three moment commands and 22 % of them saturated: close to bang-bang. A concern for real motors; the smoothness arm below tests w = 0.001 in rate mode.

**Fix ablation launched 00:54 (`launch_b3_fixabl.sh`, 12 arms x 5 seeds, 9.6 k GPU-min).** Wave 3: at 16 drones width 256 collapses without the fixes (final 25 %) and works with them (57 %); 1 drone is fine without any. Each fix alone (`fa_only_X`, vs w3_w256) and every fix but one (`fa_no_X`, vs w3_w256_fix): obs (observation shows the command sent), drop (no dropout in targets/planning), ent (official entropy), eps (policy Adam eps), cont (model predicts crashes), fresh (fresh plan after reset). Hypothesis: `fresh` matters most (resets happen almost every step at 16 drones). Analysis: `analyze_fixabl.py`.

**Wave 4 launched 01:10 (`launch_b3w4.sh`, 13 arms, 90 trainings in 500k pieces, tests chained).** Core, seeds 0-9: `w4_rate` (rate, motor lag 20 ms), `w4_rate_idr` (+ motor lag 10-50 ms, loop strength x0.7-1.4), `w4_rate_idr_wind2` (+ wind 0-2 m/s), `w4_rate_idr_b256` (+ batch 256), `w4_torque` (wave-3 torque recipe on the same code and seeds). Side questions, seeds 0-4, one change from `w4_rate_idr`: no LR decay, no fixes, smoothness 0.001, rates ±1 and ±4 rad/s (default ±2), width 128, 2M steps (decay over 2M); plus `w4_torque_wind2`. Classical reference: cascaded PID (`pid_baseline.py`, i_zone version) re-run on the laptop into `outputs/batch3/pid_rate`. Analysis: `analyze_wave4.py` (now all arms, same-seed comparisons for 5-seed arms, command smoothness and saturation).
**Cascaded PID, final version (i_limit 1.0, i_zone 0.3; laptop, 02:00).** 100 % on every test set; disturbances 100 % except wind 4 m/s 82 % and combined 2 0 % (no crashes). The earlier cap (i_limit 0.3) failed mass x1.15 and wind 4 m/s. Note: the PID's gains were set by hand with knowledge of the tests (two documented changes after seeing results), so it is a strong, partly tuned-to-test reference; TD-MPC2 is never tuned on the tests.
**Torque mode unchanged by the rate-mode code (02:15).** `check_hover_task.py` on commit 01ff01a: all 24 checks pass, including bit-for-bit equality with the Batch 2 environment, so the fix ablation and the torque reference arms (`w4_torque`, `w4_torque_wind2`) are comparable with waves 1-3.
**Wave 5 launched 01:50 (`launch_b3w5.sh`, 10 arms x 5 seeds, one change each from `w4_rate_idr`):** width 384, width 512, utd 2, 32 drones, planner 256x4, temperature 0.5, horizon 5, wind 0-3 m/s, wider DR (mass 0.85-1.15, motor 0.9-1.1, lag 0-2; `config_b3_rate_idr_drwide.yaml`), smoothness 0.0003. Winners are combined in wave 6.
**02:17: two launch bugs caught by the watcher, fixed (bbf5a2a).** (1) `task_eval.py` crashed for torque-command runs at the disturbance step (`CONDITIONS + ()`: list + tuple; rate runs were fine). The final tests of the first torque runs were written, but disturbances and snapshots were not. Fixed to `+ []`; the failed tests (fa_only_obs 0,3,4; fa_no_obs 3) were resubmitted. Any other test that started before the fix will be re-run by a sweep before analysis. (2) The smoothness arms failed at start: `smooth_weight` is not in the rate config, so Hydra needs `+env.task.smooth_weight`. `w4_rate_idr_smooth` was resubmitted; `w5_smooth3e4` was cancelled before it ran and resubmitted. No other arm uses a new key.

**05:20: waves 4 and 5 complete** (140 trainings, all tested; analysis `analyze_wave4.py`, output saved in the session). 46 fix-ablation trainings were cancelled by the system (uid 0) 2 min after starting at 01:03-01:10, with no logs; resubmitted at 05:25 with the missing seeds only.
**Wave 4 headline: rate commands >> torque commands** (same recipe, code and seeds 0-9): final 100/100/99 vs 90/91/90; wind 2 m/s 100 vs 3 % (+97 [+93, +100]); gust 6 m/s 100 vs 15 %; combined 2 77 vs 8 %; median late error 1.6 vs 4.1 cm. Wind does act in rate mode: late error 1.4 / 1.5 / 2.0 / 3.2 / 6.6 cm at 0 / 1 / 2 / 3 / 4 m/s. Explanation: the simulated firmware rate loop corrects at 500 Hz.
Side arms (vs w4_rate_idr, same seeds): no LR decay final -17 [-0, +36] (1 of 5 seeds collapses); rates ±4 rad/s final -21 [-60, +0] (1 of 5 collapses, late error 11.7 cm); smoothness 0.001 command change 2.66 -> 0.55, but motor lag 100 ms -23 [-28, -18] and delay 2 63 %; no fixes = no loss in rate mode (combined 2 96 %); width 128, batch 256, 2M steps, wind 0-2, inner-loop DR: no measurable change on the standard tests.
**Wave 5** (one change each, 5 seeds): nothing changes the standard-test success measurably (all 98-100 % final except horizon 5: -5 [-17, +1] and planner 256x4: -3 [-9, +1]). **Ceiling effect**: the standard tests no longer separate rate-mode arms.
**Precision gap found.** The cascaded PID hovers at 0.28 cm median late error; TD-MPC2 rate arms at 1.2-3.5 cm, with 26-31 % of commands saturated. Cause (hypothesis): the lab reward 0.001 + 0.01 (1 - tanh d) separates 1.4 cm from 0.3 cm by only 1e-4 per step. Added `precision_weight` / `precision_scale` (reward + w exp(-d/scale); off by default; checked in check_hover_task 5b; defaults still bit-identical to Batch 2).
**Stress tests added** (`stress_eval.py`, written before any stress result was seen): wind 4/5/6 and diagonal 4 m/s, gusts 8/10/12, mass x1.2/1.3, motors x0.85/0.8, delay 3/4, combined 2/3, and for rate runs motor lag 150/200 ms, loop strength x0.3/3, combined_rate 3; planner and 64x2. PID (laptop): passes delay 3-4, motor lag 150 ms, loop x0.3/x3 and gust 8; fails mass 1.2 (18 %), motors 0.85 (46 %), wind 5 m/s, combined 2/3. Launched on every wave 3-5 run (24 arrays, 06:10).
**Wave 6a launched 06:10** (`launch_b3w6.sh`, 5 seeds, one change from w4_rate_idr): precision bonus w 0.01 / 3 cm, w 0.03 / 3 cm, w 0.01 / 1 cm.
**06:45: stress results (145 runs + PID; `analyze_stress.py`).** Stress score (mean success over stress conditions) vs w4_rate_idr seeds 0-4 (51 %): width 512 +10 [+6, +13], 32 drones +9 [+4, +13], wind 0-3 +9 [+5, +14], no fixes +8 [+5, +12], wider DR +8 [+2, +14], rates ±1 +7 [+1, +13], utd 2 +6 [+1, +12], temperature 0.5 +6 [+2, +9], batch 256 +5 [+2, +8], wind 0-2 +5 [+2, +9]; no LR decay -14 [-29, -1]. PID 47 %, torque recipe 25 % (shared conditions). TD-MPC2 beats PID at mass x1.2 (99-100 vs 18 %) and motors x0.8 (85-90 vs 0 %); PID beats TD-MPC2 at delay 3-4 and motor lag 150 ms. Rates ±1: motor lag 150 ms 96 % (vs 18 %) but wind 4 m/s 39 % (vs 72 %). Nothing passes combined 3, combined_rate 3 or motor lag 200 ms. 20 comparisons at 5 seeds: one or two intervals above zero may be chance, hence the 10-seed replication in wave 6b.
**Wave 6b launched 06:55 (seeds 0-9):** `w6_combo` = rate + inner-loop DR + wider DR + wind 0-3 + width 512 + 32 drones + temperature 0.5 + fixes + LR decay; `w6_combo_nofix` = the same without fixes. Tests and stress tests chained.
**07:20: fix ablation complete (60 trainings; `analyze_fixabl.py`).** Final mean (three sets): no fix 25 %, all 57 %. Alone vs none: crash prediction +27 [-2, +54] (learning curve 51 vs 25 %), entropy +8, obs +2, eps -1, fresh +0, drop -7. All vs all-but: eps +33 [-4, +65] (all-but-eps = 24 %, the no-fix level), obs +14, cont +6, ent +5, fresh +2, drop +1. **Reading:** crash prediction is the main sufficient fix; the policy Adam eps is necessary but not sufficient; the fresh-plan hypothesis is not supported. All intervals cross zero (5 seeds, seed-to-seed range 4-80 %): suggestive only. In rate mode the fixes are not needed (wave 4).
**09:21: wave 6 complete** (35 trainings, tests and stress tests; `analyze_wave4.py`, `analyze_stress.py`, 09:40).
**Precision bonus (6a, vs w4_rate_idr seeds 0-4):** all three settings 100 % on the standard tests. Late error 1.6 cm -> 0.82 (0.01 / 3 cm), 0.77 (0.03 / 3 cm), 0.65 (0.01 / 1 cm). Stress score +12 [+6, +18], +6 [-2, +13], +10 [+5, +15]. 0.01 / 3 cm: delay 3 +56 [+33, +80], gust 12 +44 [+3, +84], saturation 26 -> 14 %. The bonus improves precision AND robustness; still 3x the PID's 0.28 cm.
**Combined recipe (6b, 10 seeds):** with fixes stress score 66 % (+14 [+11, +17] vs w4_rate_idr), without fixes 72 % (+20 [+17, +24]); PID 47 %, wave-3 torque 27 % (shared conditions; the no-fix combo scores 80 % on those). Standard tests 100/100/98 and 100/100/100; late error 3.0 and 0.9 cm. **No fixes vs fixes, same seeds:** stress +6 [+3, +10]; delay 3 +31 [+22, +42], delay 4 +55 [+45, +64], motor lag 150 ms -15 [-28, -1]. Per seed: no-fix 66-78 %, fix 60-73 %. Same direction in wave 4 (idr no-fix vs fix delay 3 +55 [+32, +79]). **Reading:** the fixes that rescue torque models at 16 drones hurt rate models under command delay. No-fix combo vs PID: wind 5/6 m/s 100/77 vs 0 %, mass x1.2/x1.3 100/56 vs 18/0 %, motors x0.8 97 vs 0 %, combined 2 99 vs 0 %, delay 3 99 vs 100 %; PID still wins delay 4 (100 vs 58 %) and motor lag 150 ms (100 vs 33 %). Nobody passes combined 3, combined_rate 3, motor lag 200 ms.
**Wave 7 launched 10:48 (`launch_b3w7.sh`, 1606f63; 50 trainings + tests + stress), all from the no-fix combined recipe + precision 0.01 / 3 cm:** `w7_best` (seeds 0-9, candidate final recipe); `w7_best_plus_{obs,drop,ent,eps,cont,fresh}` (one fix added back, seeds 0-4; prediction written before results: `obs` costs the delay tolerance, since it changes what the model sees about lagged commands); `w7_best_lag3` (training lag 0-3, `config_b3_rate_idr_drwide_lag3.yaml`); `w7_best_mlag` (motor time constant 10-100 ms, `config_b3_rate_idr_drwide_mlag.yaml`). Both configs checked with a Hydra compose.
**Report:** Claude Docs "CrazyFly TD-MPC2 — Research Report, Nov 19–23, 2026" (summary, methods, every wave, limitations, data availability, next steps). Backup: /project/def-cbelling-ab/mounirz/tdmpc2_batch3_2026-11-22/batch3/ (68 GB, without replay buffers).
**Nov 22, evening: wave 7 complete** (50 trainings, tests and stress tests, no failures; analysed 23:30, `analyze_wave4.py`, `analyze_stress.py --ref "w7: BEST (combo, no fixes, precision)"`). Stress score (all conditions): w7_best 65 % vs w6_combo_nofix 72 % (-7 [-10, -3]); late error unchanged (0.91 vs 0.92 cm). **The precision bonus did not carry over into the combined recipe** (it helped alone in wave 6a). Add one fix back (vs w7_best, seeds 0-4): obs +11 [+6, +16] (76 %, late error 0.55 cm, 1 % saturated, motor lag 150 ms 82 %), ent +4 [-1, +9], cont +3, drop +2, fresh +0, eps -1. **Prediction (obs costs delay tolerance) was wrong**; no single fix reproduces the wave-6 bundle loss (interaction or chance). Lag 0-3: delay 4 99 % (+38 [+30, +48] vs w6 nofix) but gust 10 42 % (-58 [-98, -18]); overall +4 [-2, +10] vs w7_best. Motor tau 10-100 ms: motor lag 150 ms 100 % (+70 [+57, +83] vs w6 nofix), overall +9 [+3, +15] vs w7_best, +0 [-4, +6] vs w6 nofix. **No arm beats w6_combo_nofix overall with an interval above zero; it stays the 10-seed best.** w7_best_plus_obs is the best all-rounder on 5 seeds. Suggested (not launched): w6 recipe + obs + motor tau 10-100 ms, no precision bonus, 10 seeds; optional second arm with lag 0-3.

## 2026-11-23 (Monday): wave 8, the final recipe

**Wave 8 launched 00:05 (`launch_b3w8.sh`, ae5ab0a; 20 trainings + tests + stress tests, seeds 0-9, the same seeds as w6_combo_nofix):** `w8_final` = w6 no-fix combined recipe + observation fix + motor tau 10-100 ms (`config_b3_rate_idr_drwide_mlag.yaml`), no precision bonus; `w8_final_lag3` = the same + training lag 0-3 (`config_b3_rate_idr_drwide_mlag_lag3.yaml`). Question: do the two wave-7 gains (obs, slower motors) add up, and is the delay gain worth the gust loss at 10 seeds?
**04:23: wave 8 complete** (80 jobs, no failures; `analyze_wave4.py`, `analyze_stress.py --ref "w6: COMBINED, no fixes"`). Stress score (all / shared), vs w6_combo_nofix 72 / 80 %: `w8_final` 71 / 72 %, -1 [-4, +2]; `w8_final_lag3` **76 / 79 %, +4 [+1, +8]** (8 of 10 paired seeds better), the best stress score confirmed on 10 seeds. Standard tests final 100/100/97 and 99/99/99 (w6: 100/100/100). Late error 1.70 and 1.99 cm (w6: 0.92); saturated 18 and 17 % (w6: 12 %).
Per condition (w6 / final / final+lag3 / PID): delay 3 99/88/99/100; delay 4 58/27/92/100; motor lag 150 ms 33/100/100/100; motor lag 200 ms 0/37/46/0; wind 5 100/92/95/0; wind 6 77/47/36/0; gust 12 29/14/31/0; mass x1.3 56/51/51/0; combined 2 99/100/93/0.
**Reading:** the two wave-7 gains do not add up: slower-motor training buys the slow-motor tests but costs delay 4, strong wind and precision. Adding delay training wins back delay 4 (92 %) and gives the best overall stress score, at the cost of precision (2.0 vs 0.9 cm) and wind 6 m/s (36 vs 77 %). **Two finalists, no single winner:** w6_combo_nofix (precision, strong wind) and w8_final_lag3 (delays, slow motors). The real drone's command delay and motor time constant should decide. Backup: /project/.../tdmpc2_batch3_2026-11-22/batch3/ now includes w8.

## 2026-12-08 (Tuesday): delay-trained models on the real drone, paths and following

(Dec 7 first flights: `FLIGHT_DAY_2026-12-07.md`. Waves 9-10: `wave9/WAVE9_REPORT.pdf`.) Full lab record: `FLIGHT_DAY_2026-12-08.md`.
**Real flights, same settings (small planner, hover 69 %, 1.3 m):** delay4 (w9_lag4 seed 3) hover **1.3 cm** median (p90 2.3 cm, thrust at a limit 2 %) vs the Dec 7 medium model 8.8 cm (p90 24 cm, thrust 0 <-> max 81 %); simulation at the real delay had predicted 1.2-2.0 cm. Without the planner delay4 is as stable but 3.8 cm too high (4.8 cm). delay8 without planner 11.9 cm.
**New modes in `fly_tdmpc2.py`:** waypoints (glide, or **jump**: the target jumps and the model picks its speed). Real 0.5 m jump: 1.0 s, 0.8 m/s, overshoot < 3 cm, held 0.7-0.9 cm (sim 1.06 s, 0.87 m/s). Sim at real delay: 1 m jumps ~1.8 m/s, 2 m 2.6 m/s, all held ~1.8 cm.
**Following object 90 (follow4):** 14 cm median at a 0.8 m/s target limit, ~4 cm when slow. Sim: delay4 follows targets <= 0.5 m/s as well as or better than follow4. An uncapped target (no smoothing) made following worse and was reverted.
**Failures were set-up, not models:** Motive streaming on loopback; drone flown out of camera coverage (y ~ -2.1 to -2.6, three losses); Motive re-matched markers wrongly (false 140° tilt; markers made asymmetric); worn/empty battery (sags to 2.9 V); the 0.8 m-from-target stop cut the motors while the drone was recovering (now off; fence around the take-off spot instead).
