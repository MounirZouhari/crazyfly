% Batch 3 in plain words
% Everything done from Nov 18 to Nov 23, 2026: every wave, every run, every word explained
% Mounir Zouhari, honours research, supervisor Prof. Colin Bellinger
% November 23, 2026 (all runs finished; nothing still running)

[[TOC]]

# 1. The story in one page

**The goal.** A tiny drone (a Crazyflie) must fly to a point 1 m above the ground and **hover there**, staying within 10 cm, for 10 seconds. It all happens in a **simulator** (a video game with real physics), not on a real drone. The drone is flown by a computer "brain" that **learns by practice**, using a method called **TD-MPC2**.

**Where we were on Thursday (Nov 19).** The best brain at that time (built in wave 3, launched Thursday) passed most normal tests (93/100/79% on the three test groups). But it was fragile:

- a steady wind of 2 m/s knocked it out almost every time (it passed only **5%** of those flights);
- on the very hard "stress tests" (strong wind, heavy drone, weak motors, delays) it passed only **27%**;
- it hovered on average **3.1 cm** from the target.

**What we did.** Between Nov 18 and Nov 23 we trained about **460 brains** on Narval (the university supercomputer), in **eight waves**. In each wave we changed one or a few things, trained several copies of each version (called **seeds**) so luck can't fool us, and flew every brain through the **same tests**.

**The biggest discovery (wave 4).** We changed *how the brain talks to the drone*. Before, it shouted orders straight at the motors ("push harder on the left!"). Now it says "tilt this way, this fast", and a small fast helper that is already built into the real drone's software does the motor work. The 2 m/s wind went from **3% to 100%** with this one change.

**Where we are now.** Two "champion" brains, each confirmed on 10 seeds:

- **The precise one (wave 6):** passes 100% of normal tests, **80%** of the stress tests, hovers **0.9 cm** from the target.
- **The tough one (wave 8):** passes 99% of normal tests, the **most stress tests overall (76% of all of them)**, and copes best with late commands and slow motors. But it hovers 2.0 cm from the target.

Both beat the **hand-tuned classical controller (PID)** on the stress tests (PID: 43-47%). The PID is still more precise (0.28 cm) and still better when commands arrive very late.

![The whole story: Thursday to now. Left: share of the hard stress tests passed (only the tests every controller can take, so Thursday's model can be included). Right: average distance from the target over the last 2 s of the normal test flights.](code/src/tdmpc2_training/reports/figures/b3x_story.png)

**What is NOT done yet.** Nothing has flown on a real drone. Which champion to use depends on how slow the real drone's motors are and how late its commands arrive, which we have not measured. Any work on the real drone needs Prof. Bellinger's approval first.

# 2. The words you need (explained simply)

Read this chapter once. Every later chapter uses these words.

## 2.1 The drone and the task

- **Crazyflie.** A very small drone (about 27 grams, fits in your hand) used a lot in university research.
- **Simulator (MuJoCo).** A program that computes how the drone would move in the real world: gravity, motors, wind. Think of it as a very accurate video game. All our flying happens here. We use the fast GPU version, **MJX**, which can fly many drones at the same time.
- **Hover task.** The drone starts somewhere in a 1.5 m by 1.5 m area and must fly to a target point 1 m high and stay there.
- **Step.** One decision. 50 times per second, the brain looks at the drone (where it is, how fast it moves, how it is tilted) and decides what to do. So one step = 0.02 s, and a 10-second flight = 500 steps.
- **Flight / episode.** One try from start to end (10 s, or shorter if it crashes).
- **Crash.** The drone hits the ground or flies far away.

## 2.2 How the brain learns

- **Reinforcement learning (RL).** Learning by trial and error, like training a dog with treats. The brain tries things, gets points (the **reward**) when it is close to the target, and slowly learns to get more points.
- **Reward.** The points given at every step. Ours: a few points for being near the target, more the closer you are.
- **Training steps (1M steps).** How much practice the brain gets. **1M = 1 million decisions**, roughly 5.5 hours of simulated flying, split into thousands of practice flights. One 1M-step training took about 1 to 1.4 hours on one Narval GPU.
- **TD-MPC2.** The learning method we use. It has two parts:
  - a **world model**: the brain learns to *imagine* what will happen if it does something ("if I tilt left, I will move left");
  - a **planner (MPPI)**: before every decision, it imagines many possible futures with its world model and picks the best one. Like a chess player thinking a few moves ahead.
- **Policy network.** A faster shortcut inside TD-MPC2 that answers directly without imagining. The planner uses it as a starting guess.
- **Width (64, 128, 256, 384, 512).** How big the brain is (how many "neurons" per layer). Bigger = can learn more, but slower.
- **Learning rate (LR) and LR decay.** How big each learning step is. **LR decay** means making the learning steps smaller and smaller near the end of training, like a kid calming down at the end of recess so they don't forget what they learned.
- **Snapshot / checkpoint.** A saved copy of the brain during training (we save one every 100,000 steps). **Final snapshot** = the brain at the end of training. **Best snapshot** = the one that did best on a separate set of practice-test flights (the "validation" flights).
- **Drift / forgetting.** In early waves, brains got *worse* near the end of training: they were great at 500k steps and worse at 1M. LR decay fixed this.

## 2.3 Running many experiments fairly

- **Seed.** One independent copy of a training run. The same recipe trained with a different seed starts from different random numbers, so it ends up slightly different. We train 3, 5 or 10 seeds of each recipe and **average** them, so one lucky (or unlucky) run can't fool us.
- **Arm / setting.** One recipe being tested (for example "width 512"). Each arm has several seeds.
- **Wave.** A group of arms launched together to answer a set of questions.
- **Paired comparison ("same seeds").** When we compare two arms, we compare seed 0 with seed 0, seed 1 with seed 1, and so on. That makes the comparison fairer.
- **95% range (confidence interval).** Written like **+4 [+1, +8]**. It means: "our best guess of the difference is +4 points, and we are 95% sure the real difference is between +1 and +8". **If the whole range is above zero, the change surely helps. If the range crosses zero (like [-2, +6]), we can't tell.** We compute it with the **bootstrap**: we re-shuffle the seeds thousands of times and see how much the answer moves.
- **Ablation.** Removing (or adding) one piece at a time to see which piece matters. Like taking ingredients out of a cake one by one to see which one makes it taste good.
- **Narval.** The Digital Research Alliance of Canada supercomputer we train on. **GPU** = the special chip that does the training fast. **Slurm** = the queue system: we submit a job, it waits its turn, then runs. Our jobs use a slice of an A100 GPU ("a100_2g.10gb") and are cut into pieces of at most 3 hours (shorter jobs start sooner).

## 2.4 Making the brain tough

- **Domain randomisation (DR).** During practice, we change the physics a little in every flight: the drone is sometimes a bit heavier or lighter, the motors a bit stronger or weaker, there is some wind, and commands sometimes arrive late. A brain that practised on many slightly different drones copes better with the real one, which is never exactly like the simulator.
  - **Our basic DR:** weight ±5%, motor strength ±5%, wind up to 1 m/s, command delay 0-1 steps.
  - **Wider DR (wave 5):** weight ±15%, motors ±10%, delay 0-2 steps.
- **Lag / delay.** The command arrives late. A delay of 1 step = 20 ms late, 3 steps = 60 ms, 4 steps = 80 ms. On a real drone, commands sent by radio always arrive a bit late.
- **Memory (history).** The brain sees the last 5 moments instead of only the current one. This helps it notice delays.
- **Motor lag (motor time constant).** Real motors can't change speed instantly. A motor lag of 20 ms means a motor needs about 20 ms to reach a new speed. Bigger = slower motors.
- **Smoothness penalty.** A small point penalty when the command jumps a lot from one step to the next, to make the brain fly smoothly (jerky commands are bad for real motors).
- **Saturation.** The brain asks for the maximum (or minimum) possible command, like flooring the gas pedal. A lot of saturation = jerky, bang-bang flying.

## 2.5 Torque mode vs rate mode (the big change)

- **Torque mode (the old way).** At every step the brain chooses the total thrust (up force) plus three **turning forces (torques)**: roll, pitch and yaw. This is like a driver controlling each wheel's motor directly.
- **Rate mode (the new way, wave 4 onwards).** The brain chooses the total thrust plus three **turning speeds (body rates)**: "roll at 1 rad/s, pitch at 0". A small **inner loop** (a fast PID controller that is already inside the real Crazyflie's firmware) turns these into motor commands **500 times per second**. This is how the real Crazyflie is normally flown, so it is also closer to reality.
- **Why rate mode is so much better:** the inner loop fixes small problems (like a gust tilting the drone) 10 times faster than the brain can think (500 vs 50 times per second). The brain only has to do the "big picture" part.
- **Inner-loop DR.** Randomising the inner loop too: motor lag 10-50 ms and loop strength ×0.7 to ×1.4, because the real drone's inner loop won't exactly match our simulated one.
- **Rate limit (±2 rad/s).** The biggest turning speed the brain may ask for. We tested ±1 and ±4 too.

## 2.6 The classical controller we compare with

- **PID controller.** The classic, non-learning way to fly a drone. It looks at the error (how far from the target) and pushes back: **P** = proportional (push harder the further away), **I** = integral (push harder if you have been off for a long time), **D** = derivative (slow down if you are approaching fast). No learning, just hand-chosen numbers.
- **Cascaded PID.** Several PIDs stacked: one for position, one for tilt, one for turning speed. Ours uses the same inner rate loop as the rate-mode brain, so the comparison is fair on that part.
- **Caveat.** I tuned the PID by hand, partly *after* seeing test results. So it is a strong, slightly "cheating" reference. The learned brains are never tuned on the tests.

## 2.7 The tests

- **Success.** A flight counts as a success if the drone does not crash **and** stays on average within **10 cm** of the target over the **last 2 seconds** of the 10-second flight.
- **Late error.** The average distance from the target over the last 2 seconds (in cm). Lower = more precise.
- **The three normal test groups** (always the same flights, never used for learning):
  - **train area:** 50 starts inside the practice area;
  - **held-out:** 30 starts in a block of the area the brain never practised from;
  - **outside:** 30 starts 0.25-0.75 m outside the practice area.
  Results are written like **100/100/99** = train area / held-out / outside.
- **Disturbance tests.** The 50 train-area flights again, but with wind (0.5-2 m/s), gusts, a heavier drone, weaker motors, delays, or several at once.
- **Stress tests (added Nov 22).** Much harder disturbances, beyond anything the brains practised on, written down *before* we saw any result:
  - steady wind 4, 5, 6 m/s and a diagonal wind of 4 m/s;
  - gusts (sudden short blasts) of 8, 10, 12 m/s;
  - drone 20% and 30% heavier (mass ×1.2, ×1.3);
  - motors 15% and 20% weaker (×0.85, ×0.8);
  - command delay 3 and 4 steps (60 and 80 ms);
  - **combined 2:** wind 2 m/s + 10% heavier + 10% weaker motors + delay 2, all at once; **combined 3:** even harder;
  - for rate mode only: motor lag 150 and 200 ms, inner loop ×0.3 and ×3 strength, and a combined rate test.
- **Stress score.** The share of all stress flights passed. Two versions:
  - **"all":** every stress test (only for rate-mode brains and the PID, since some tests only exist in rate mode);
  - **"shared":** only the tests every controller can take, so we can compare with Thursday's torque brain too.
- **Ceiling effect.** When almost every brain gets 100% on a test, that test can no longer tell brains apart. That happened to the normal tests after wave 4, which is why we added the stress tests.
- **64×2 planner.** A smaller, faster planner (64 imagined futures, 2 rounds) that could run on a laptop CPU in about 13 ms. We test every brain with it too.

# 3. Timeline at a glance

| when (2026) | what | runs | main outcome |
|---|---|---:|---|
| Nov 18, evening | Wave 1: DR, lag, memory, smoothness, width, 8 drones | 35 | brains forget late in training ("drift") |
| Nov 19, morning | Two code reviews; 6 fixes to TD-MPC2 | – | no bugs in the task; 6 small differences from the official code fixed |
| Nov 19, 10:00 | Wave 2: the fixes, parallel sweep (1-128 drones) | 90 | 16 drones = 3.5× faster |
| Nov 19-20 | Benchmark of our TD-MPC2 copy on standard tasks | 8 | matches the published results |
| Nov 19, 16:00 → Nov 20 | Wave 3: DR × fixes at 16 drones + LR decay | 25 | LR decay stops the forgetting |
| Nov 20 | Rate-mode code and PID baseline written | – | not launched that day |
| Nov 22, 00:54 | Fix ablation (which fix matters?) | 60 | crash prediction helps most (suggestive) |
| Nov 22, 01:10 | Wave 4: rate commands, 13 arms | 90 | rate mode far better than torque |
| Nov 22, 01:50 | Wave 5: ten one-change arms | 50 | everything ~100% on normal tests (ceiling) |
| Nov 22, 06:10 | Stress tests of all wave 3-5 brains + PID | 145 | tests separate the arms again |
| Nov 22, 06:10-06:55 | Wave 6: precision bonus; combined recipe | 35 | combined, no fixes = best (72% stress) |
| Nov 22, 10:48 | Wave 7: refinements of the wave-6 recipe | 50 | observation fix and slow-motor practice help |
| Nov 23, 00:05-04:23 | Wave 8: final recipe ± delay practice | 20 | delay-trained = best stress score (76%) |

Every run is listed in the appendix. All results are saved (Chapter 17).

# 4. Before Batch 3: what we started from

**Batch 1 (October).** Every practice flight started from the same spot. The brains memorised one route and crashed when started elsewhere.

**Batch 2 (early November).** Practice flights started from random spots, 1M steps, 11 seeds. The **small** TD-MPC2 (width 128) learned best. Its best version is called **"D"** in the logs. D passed 97/89/62% at its best snapshot, but only 76/82/62% at the end of training: it was already forgetting.

**What Prof. Bellinger asked for (Nov 9).** A reward-per-step plot, a penalty on jumpy commands, and domain randomisation with small ranges plus a command lag. Batch 3 started from there.

# 5. Wave 1 (Nov 18): what makes the brain robust?

**Question.** Does practising with random physics (DR), delays and memory make the brain tougher? Does a smoothness penalty help? Does brain size matter? Can 8 drones practise at once to go faster?

**What ran** (3 seeds each, 1M steps, plus D re-tested on 11 seeds):

- **dr_lag (H3a):** basic DR + command delay 0-1.
- **dr_lag_memory (H3b):** the same + memory of the last 5 moments.
- **smooth 0.001 / 0.003 (S):** a small / strong smoothness penalty.
- **width 64 / width 256 (W):** a smaller / bigger brain than D's 128.
- **parallel8 / parallel8 half (P8):** 8 drones practising at once; "half" = half as much learning per step.

**Results** (train/held-out/outside, % success):

| arm | best snapshot | final snapshot |
|---|---|---|
| D (old best, small) | 97/89/62 | 76/82/62 |
| dr_lag | 89/66/54 | 57/33/33 |
| dr_lag_memory | 98/100/68 | 67/69/43 |
| smooth 0.001 | 100/100/73 | 73/68/47 |
| smooth 0.003 | 97/100/74 | 43/53/33 |
| width 64 | 24/13/1 | 4/6/0 |
| **width 256** | **100/93/81** | **97/86/84** |
| parallel8 | 92/69/46 | 25/13/14 |
| parallel8 half | 99/93/48 | 75/96/44 |

**What it means, simply:**

- Almost every brain was great somewhere in the middle of training and **got worse by the end** (drift). This was the main problem, more than robustness.
- The **bigger brain (width 256)** forgot the least and was the best. Width 64 was too small to learn.
- Failures were not crashes: the drones just ended a bit more than 10 cm away.
- We also measured speed on a laptop CPU: the planner of a width-256 brain takes 29 ms per decision, too slow for 50 per second. The small 64×2 planner takes 13 ms and still scored 97/87/87.

# 6. Nov 19: code reviews and the six fixes

**Why.** Before spending more computer time, we checked that nothing was broken.

**Review 1: the drone task code.** No bugs. One design problem: the brain could not see the last command it had sent (because of how the lab's simulator records commands). With a delay, that is exactly the command about to act. Fix: show the command that was sent (**obs fix**).

**Review 2: our TD-MPC2 copy vs the official one.** The main parts were correct, but five things differed from the official code. Together with the obs fix, that gave **six fixes**, each one switchable on or off:

| short name | what it changes, simply |
|---|---|
| **obs** | the brain sees the last command it actually sent |
| **drop** | turn off "dropout" (random switching-off of neurons) when the brain predicts and plans; keep it only for learning, like the official code |
| **ent** | use the official strength of the "keep exploring" bonus (ours was 4 times weaker) |
| **eps** | use the official setting of a tiny number inside the optimiser (Adam eps 1e-5 instead of 1e-8) |
| **cont** | the world model also learns to predict crashes (ours assumed flights never end early) |
| **fresh** | start planning fresh after a crash/reset, instead of reusing the plan from the previous flight |

We checked with tests that, with every fix off, the code gives **exactly** the same numbers as before, and that each fix does what it should.

# 7. Wave 2 (Nov 19): do the fixes help? How many drones at once?

**What ran:**

- **Fixes:** D + all fixes (5 seeds); DR + lag + memory with and without fixes; the same at width 256.
- **Parallel sweep:** 1, 2, 4, 8, 16, 32, 64, 128 drones practising at once, with normal or reduced learning (utd 1 or 0.25), 5 seeds each (15 settings).
- **Benchmark (8 runs):** our TD-MPC2 copy on two standard robot tasks from the research world (walker-walk and cheetah-run), with and without fixes, to check it is as good as the published version.

**Key words.** **utd (update-to-data ratio)** = how many learning updates per new step of experience. utd 1 = one update per step; utd 0.25 = one update every 4 steps (faster but learns less).

**Results, simply:**

- **Fixes:** they kept or improved the best snapshot (D + fixes best 99/98/65 vs 92/81/65) but did **not** stop the forgetting at the end with one drone.
- **Parallel:** more drones = faster training, up to about 16-32 drones (1 h per 1M steps instead of 3.5 h). Quality held up to about 16-32 drones with utd 1, and dropped beyond. Cutting learning (utd 0.25) cost quality.
- **Benchmark:** our copy scores as well as or better than the published TD-MPC2 (walker 984 vs 979; cheetah 873-916 vs 758). So **TD-MPC2 itself is not broken**; any problem comes from how we set it up for the drone.
- **Best-snapshot check:** choosing the snapshot with the validation flights works well (69.6% vs 71.8% for the best possible choice, vs 39.5% for the final snapshot).

![Training time per 1 million steps vs number of drones practising at once (width 128, utd 1).](code/src/tdmpc2_training/reports/figures/b3x_parallel.png)

# 8. Wave 3 (Nov 19-20): the recipe at 16 drones, and LR decay

**Question.** With 16 drones at once (3.5× faster), width 256: do DR and the fixes help, and does LR decay stop the forgetting?

**What ran** (5 seeds each, 25 runs): width 256 alone; + fixes; + DR (with lag and memory); + DR + fixes; + DR + fixes + **LR decay**.

![Wave 3: success on the normal tests (mean of the three groups) at the best moment and at the end of training.](code/src/tdmpc2_training/reports/figures/b3x_wave3.png)

**Results, simply:**

- **LR decay works.** With it, the end-of-training brain (93/100/79) is almost as good as the best moment (100/100/89). Forgetting is mostly gone: +27 points at the end vs the same recipe without decay (95% range [+3, +57]).
- **At 16 drones, the brain without fixes collapses** (25% at the end) even though it is excellent with one drone. So, in torque mode, the fixes are needed when many drones practise together.
- **Remaining weakness:** wind 2 m/s only 5%; combined disturbances 3%.
- The LR-decay brain is **"Thursday's model"** in this report (torque mode). On the stress tests added later it passes 27% of the shared tests and hovers 3.1 cm from the target.

# 9. Nov 22: the fix ablation (which fix matters?)

**Question.** Wave 3 showed the fixes rescue torque brains at 16 drones. Which of the six fixes does the rescuing? (My guess beforehand: "fresh", because with 16 drones a reset happens almost every step.)

**What ran** (12 arms × 5 seeds = 60 runs, torque mode, width 256, 16 drones):

- **"only X":** start with no fixes, add **one** fix (6 arms);
- **"all but X":** start with all fixes, remove **one** fix (6 arms).

![Fix ablation: change in normal-test success (end of training) when one fix is added alone, or removed from the full set.](code/src/tdmpc2_training/reports/figures/b3x_fixabl.png)

**Results, simply:**

- **Crash prediction (cont)** is the fix that helps most on its own (+27 points).
- **The optimiser setting (eps)** is the one you cannot remove: without it, the brain falls back to the no-fix level (-33 points).
- **My guess (fresh) was wrong:** it changed almost nothing.
- **Honest caveat:** all these 95% ranges cross zero (5 seeds, and seeds vary a lot, 4-80%). So this is suggestive, not proven.
- 46 of these runs were cancelled by the system at the start (not our fault) and were re-run.

# 10. Wave 4 (Nov 22): rate commands, the biggest win

**Question.** If the brain sends turning *speeds* to the drone's built-in fast inner loop (rate mode) instead of turning *forces* (torque mode), does it fly better?

**Checks first.** Before launching, we checked the rate-mode code with a list of tests (all passed): signs and units match the real Crazyflie software, the drone hovers level, steps respond in 40 ms, and torque mode still gives exactly the same results as before.

**What ran** (13 arms, 90 runs, width 256, 16 drones, LR decay, fixes on unless said):

- **10 seeds each:** rate; rate + inner-loop DR; rate + inner-loop DR + wind 0-2 m/s; rate + inner-loop DR + batch 256; torque (the wave-3 recipe, same code and seeds, for a fair comparison).
- **5 seeds each, one change from "rate + inner-loop DR":** no LR decay; no fixes; smoothness 0.001; rate limit ±1 rad/s; rate limit ±4 rad/s; width 128; 2M steps; and torque + wind 0-2 m/s.
- **Batch 256** = learn from 256 remembered moments at a time instead of 64.

![Wave 4: torque vs rate commands, same recipe, same seeds.](code/src/tdmpc2_training/reports/figures/b3x_wave4.png)

**Results, simply:**

- **Rate mode is far better.** End of training 100/100/99 vs 90/91/90. Wind 2 m/s: **100% vs 3%** (+97, range [+93, +100]). Gust 6 m/s: 100% vs 15%. Hover error 1.4 cm vs 4.1 cm.
- **Without LR decay**, 1 of 5 brains collapsed again: LR decay is still needed.
- **Rate limit ±4** is too wild (1 of 5 collapsed, 11.7 cm error).
- **Smoothness 0.001** made commands 5× smoother but hurt with slow motors and delays.
- **No fixes** did not hurt in rate mode (a hint of what we found in wave 6).
- Almost every rate arm got 98-100% on the normal tests: **ceiling effect**. We needed harder tests.

**The PID.** I also built the classical cascaded PID with the same inner loop. It passes 100% of the normal tests and hovers at **0.28 cm**: far more precise than any brain at that time (1.2-3.5 cm).

# 11. Wave 5 and the stress tests (Nov 22)

**Wave 5 question.** Starting from "rate + inner-loop DR", which single change helps?

**What ran** (10 arms × 5 seeds = 50 runs): width 384; width 512; utd 2 (twice as much learning per step); 32 drones; planner 256×4 (twice as many imagined futures, 4 rounds); temperature 0.5 (the planner trusts its best ideas more); horizon 5 (imagine 5 steps ahead instead of 3); wind 0-3 m/s; wider DR; smoothness 0.0003.

**Normal tests:** all 98-100%. Ceiling: they can't tell the arms apart. So we wrote the **stress tests** (Section 2.7) and flew **every** wave 3-5 brain through them (145 brains + the PID).

![Waves 4-5: change in stress score from one change, compared with "rate + inner-loop DR" (51% of all stress tests). Same seeds.](code/src/tdmpc2_training/reports/figures/b3x_wave5.png)

**Results, simply:**

- Helped: bigger brain (width 512) +10, 32 drones +9, practise in wind 0-3 m/s +9, **no fixes +8**, wider DR +8, gentler rate limit +7, more learning +6, temperature 0.5 +6, batch 256 +5, wind 0-2 +5.
- Hurt: no LR decay -14.
- **TD-MPC2 vs the PID:** brains beat the PID when the drone is heavier (99-100% vs 18% at +20% mass) or the motors weaker (85-90% vs 0% at 80% strength). The PID beat the brains with long delays and slow motors.
- Caveat: with 20 comparisons at 5 seeds, one or two "wins" could be luck. That is why the winners were combined and re-tested on 10 seeds in wave 6.

# 12. Wave 6 (Nov 22): precision bonus and the combined recipe

## 12.1 Wave 6a: the precision bonus

**Problem.** Brains hovered 1.2-3.5 cm from the target; the PID 0.28 cm. Why? Our reward barely changes between 1.4 cm and 0.3 cm away, so the brain gets almost no extra points for being very precise.

**Fix tried.** A **precision bonus**: extra points that grow fast when very close to the target (reward + w × exp(-distance/scale)). Three settings, 5 seeds each (15 runs): w 0.01 / 3 cm, w 0.03 / 3 cm, w 0.01 / 1 cm.

**Result:** all three improved precision (1.6 cm → 0.65-0.82 cm). The 0.01 / 3 cm one also raised the stress score (+12, range [+6, +18]).

## 12.2 Wave 6b: the combined recipe

**What ran** (2 arms × 10 seeds = 20 runs). All the wave-5 winners together: rate + inner-loop DR + wider DR + wind 0-3 m/s + width 512 + 32 drones + temperature 0.5 + LR decay. Once **with** the six fixes, once **without**.

**Results, simply:**

- **Without fixes: stress score 72%** (+20 vs the wave-4 brain, range [+17, +24]). Normal tests 100/100/100. Hover 0.92 cm. On the tests every controller can take: **80%** (Thursday's torque brain: 27%; PID: 43%).
- **With fixes: 66%**, and hover 3.0 cm. **The fixes that rescue torque brains hurt rate brains**, mainly when commands are late (delay 4: 58% without fixes vs 3% with).
- **vs the PID:** the brain wins in strong wind (5 m/s: 100% vs 0%), heavy drone, weak motors, combined 2 (99% vs 0%). The PID still wins at delay 4 (100% vs 58%) and motor lag 150 ms (100% vs 33%).
- This brain, **"combined, no fixes"**, is the **precise champion** in this report.

# 13. Wave 7 (Nov 22): refining the recipe

**Questions.** (1) Does the precision bonus help inside the combined recipe? (2) Which of the six fixes causes the harm, if we add them back one at a time? (My guess beforehand: "obs".) (3) Can practising with longer delays or slower motors close the PID's last two leads?

**What ran** (50 runs), all starting from "combined, no fixes" **+ precision bonus 0.01 / 3 cm** (called "w7 best"):

- **w7 best:** 10 seeds;
- **w7 best + one fix** (obs, drop, ent, eps, cont, fresh): 5 seeds each;
- **w7 best + delays 0-3 in practice:** 5 seeds;
- **w7 best + slower motors in practice (motor lag 10-100 ms):** 5 seeds.

![Wave 7: change in stress score compared with "w7 best". Green = surely helps, grey = can't tell.](code/src/tdmpc2_training/reports/figures/b3x_wave7.png)

**Results, simply:**

- **The precision bonus did NOT help inside the combined recipe:** stress 65% vs 72% without it (-7, range [-10, -3]), with the same precision. It helped alone in wave 6, but not together with everything else.
- **Adding back obs helped** (+11): 76% stress, 0.55 cm (the most precise brain so far), smoothest commands. **My guess was wrong:** obs is not the fix that hurts.
- **No single fix explains** why the six together hurt. It may be an interaction between fixes, or luck.
- **Practising with delays 0-3:** delay 4 goes to 99% (the PID's level), but gusts of 10 m/s drop to 42%.
- **Practising with slow motors:** motor lag 150 ms goes to 100% (the PID's level), and the stress score rises +9.
- But compared with the wave-6 champion on the same seeds, none of these was clearly better overall. So we planned one last test: combine the good parts.

# 14. Wave 8 (Nov 23, overnight): the final recipe

**What ran** (2 arms × 10 seeds = 20 runs, seeds 0-9 like the wave-6 champion):

- **w8 final:** wave-6 recipe + obs fix + slow-motor practice (no precision bonus).
- **w8 final + delay 0-3:** the same + practising with delays of 0-3 steps.

| brain | stress, all | stress, shared | vs wave-6 champion | normal tests | hover error | saturated |
|---|---:|---:|---|---|---:|---:|
| wave-6 champion | 72% | 80% | – | 100/100/100 | 0.92 cm | 12% |
| w8 final | 71% | 72% | -1 [-4, +2] | 100/100/97 | 1.70 cm | 18% |
| **w8 final + delay 0-3** | **76%** | 79% | **+4 [+1, +8]** | 99/99/99 | 1.99 cm | 17% |
| hand-tuned PID | 47% | 43% | – | 100/100/100 | 0.28 cm | – |

![Where the two champions and the PID differ (stress tests, % of flights passed).](code/src/tdmpc2_training/reports/figures/b3x_final.png)

**What it means, simply:**

- **The two good ideas did not add up.** Practising with slow motors fixed the slow-motor tests (33% → 100%) but made late commands and strong wind worse. Overall: no change.
- **Adding delay practice gave the best stress score so far (76%)**, better on 8 of the 10 seeds. It almost matches the PID with late commands (92% vs 100%) and beats it with very slow motors (46% vs 0%).
- **The price:** it hovers 2.0 cm from the target instead of 0.9 cm, and in 6 m/s wind it passes 36% instead of 77%.
- **So we have two champions:** the **precise** one (wave 6) and the **tough** one (wave 8 + delay). Neither is best at everything.

# 15. The final picture

**What improved, and what caused it:**

| what changed | effect | where we learned it |
|---|---|---|
| LR decay (calm learning at the end) | stops the forgetting; +27 points at the end of training | wave 3 |
| rate commands through the inner loop | wind 2 m/s 3% → 100%; hover 4.1 → 1.4 cm | wave 4 |
| bigger brain, 32 drones, wind practice, wider DR, temperature 0.5 | each +6 to +10 stress points | wave 5 |
| leaving out the six fixes (in rate mode) | +6 stress points; delay 4 3% → 58% | waves 4, 6 |
| all of the above combined | stress 51% → 72%; hover 0.92 cm | wave 6 |
| delay + slow-motor practice + obs fix | stress 72% → 76%, but hover 0.9 → 2.0 cm | waves 7, 8 |

**What did NOT help (also important):** the precision bonus inside the combined recipe; 2M steps instead of 1M; a bigger planner; planning further ahead; a smoothness penalty; a rate limit of ±4; the "fresh plan" fix.

**Thursday vs now:**

| | Thursday (wave 3, torque) | precise champion (wave 6) | tough champion (wave 8) | PID |
|---|---|---|---|---|
| normal tests | 93/100/79 | 100/100/100 | 99/99/99 | 100/100/100 |
| wind 2 m/s | 5% | 100% | 100% | 100% |
| stress tests (shared) | 27% | 80% | 79% | 43% |
| stress tests (all) | – | 72% | 76% | 47% |
| hover error | 3.1 cm | 0.92 cm | 1.99 cm | 0.28 cm |

**Limits (be honest about these):**

- **Simulation only.** No real drone flight yet.
- **The PID is hand-tuned with knowledge of the tests**, so it is a strong but not perfectly fair reference.
- **5-seed results are less sure** than 10-seed ones; the important claims (waves 4, 6, 8) are on 10 seeds.
- **Nothing passes** combined 3 (everything at once, harder) or the hardest rate test.
- **The real drone's numbers are unknown:** its command delay, motor time constant and exact thrust curve. These decide which champion is right.

**Next steps (suggested):**

- **Measure the real drone on the bench** (no flying): command delay, motor time constant, thrust curve. Only with Prof. Bellinger's approval.
- **Pick the champion** that matches those numbers.
- Try to get **both** precision and toughness in one brain.
- Tune the PID automatically on practice conditions only, for a fairer comparison.

# 16. How to explain this to Prof. Bellinger

## 16.1 A two-minute version

"Since Thursday I ran eight waves of experiments, about 460 trainings, every recipe on 5 or 10 seeds, with 95% bootstrap intervals over seeds.

Three things made the difference. First, decaying the learning rate in the second half of training stopped the late-training drift. Second, and by far the biggest, I switched the agent from torque commands to body-rate commands that go through a simulated copy of the Crazyflie firmware's rate controller. With the same recipe and seeds, wind at 2 m/s went from 3% to 100%. Third, I combined the best single changes: width 512, 32 parallel drones, wider randomisation, wind practice and planner temperature 0.5. Surprisingly, the six TD-MPC2 fixes from Thursday hurt in rate mode, especially under command delay.

Because the normal tests hit a ceiling, I added stress tests beyond the training ranges, written before seeing any results. The best model passes 72-76% of them; the hand-tuned cascaded PID passes 47%. The PID is still more precise (0.3 cm vs 0.9 cm) and better at very long delays.

The final runs gave two candidates: a precise one and one that is tougher with delays and slow motors. Which one is right depends on the real drone's delay and motor time constant, which I'd like to measure on the bench, with your approval."

## 16.2 Questions he might ask, and answers

- **"How do you know it's not luck?"** Every recipe ran on 5 or 10 seeds, comparisons use the same seeds, and every effect has a 95% bootstrap range over seeds. The main claims have ranges fully above zero, on 10 seeds.
- **"Are the tests fair? Did you tune on them?"** The brains are never tuned on the tests; test flights are never used for learning. The stress tests were written down before any stress result was seen. The PID is the one that was partly tuned with test knowledge, which favours the PID.
- **"Is your TD-MPC2 implementation correct?"** Two independent code reviews, and a benchmark on standard tasks (walker-walk, cheetah-run) matching or beating the published scores.
- **"Why did the fixes hurt?"** We don't fully know. Adding each fix back alone (wave 7) did not reproduce the harm, so it is likely an interaction between fixes, or partly chance. It's an open question.
- **"Does rate mode match the real drone?"** It uses the same command interface as the real Crazyflie (the cflib "send_setpoint" with rates), and a simulated copy of its firmware rate PID. The inner loop is randomised (motor lag 10-50 ms, strength ×0.7-1.4) because it won't match exactly.
- **"Why not just use the PID?"** Under stress (heavier drone, weaker motors, strong wind) the learned brains are far better: e.g. motors at 80% strength: 85-97% vs 0%.
- **"What would you do next?"** Bench measurements of the real drone (delay, motor time constant, thrust curve), then pick the matching champion; no hardware work without approval.

# 17. Where everything is (data and code)

**Code.** Repository `~/leetcode/crazyfly`, branch `research/batch3-small-dr` (also on Narval in `~/multi-agentCrazyflieLift`). Main files in `code/src/tdmpc2_training/`:

- `hover_task.py`: the drone task with DR, wind, lag, memory, smoothness, precision bonus;
- `rate_control.py`: the simulated firmware rate controller (rate mode);
- `pid_baseline.py`: the cascaded PID;
- `task_eval.py`, `stress_eval.py`: the normal/disturbance tests and the stress tests;
- `analyze_wave3.py`, `analyze_wave4.py`, `analyze_stress.py`, `analyze_fixabl.py`, `analyze_parallel.py`: the analyses (they print every table in this report);
- `cluster/launch_b3*.sh`: the exact launch scripts of each wave;
- `reports/RESEARCH_LOG.md`: the day-by-day lab notebook; `reports/experiment_registry.json`: every experiment with its question, jobs and result.

**Results.**

- **Laptop:** `~/leetcode/crazyfly/outputs/batch3/` (4.4 GB): every test result, learning curve and setting, for all 87 arms (no trained model files).
- **Narval, long-term backup:** `/project/def-cbelling-ab/mounirz/tdmpc2_batch3_2026-11-22/batch3/` (121 GB): everything including the trained model files.
- One folder per arm, one sub-folder per seed (`seed_00`, ...), each with `evaluation/` (normal tests), `disturbances/`, `stress/`, `learning_curve.csv`, `snapshots/` and the exact settings in `.hydra/`.
- The two champions: `w6_combo_nofix/` (precise) and `w8_final_lag3/` (tough).

**To redo the analysis** (from the repository root): `.venv/bin/python code/src/tdmpc2_training/analyze_wave4.py` and `.venv/bin/python code/src/tdmpc2_training/analyze_stress.py`.

# Appendix A. Every arm on the normal tests (waves 3-8)

Mean over seeds, final snapshot unless said. "hours" = GPU hours per training. Hover = average distance in the last 2 s. Sat. = share of commands at the maximum.

| arm | seeds | hours | best snapshot | final snapshot | hover (cm) | sat. |
|---|---:|---:|---|---|---:|---:|
| torque, wave 3 (Thursday) | 5 | 1.11 | 100/100/89 | 93/100/79 | 3.12 | 22% |
| torque (wave 4) | 10 | 1.15 | 100/99/95 | 90/91/90 | 4.13 | 21% |
| torque + wind 0-2 | 5 | 1.12 | 100/100/97 | 100/100/95 | 2.71 | 22% |
| rate | 10 | 1.15 | 100/100/99 | 100/100/99 | 1.40 | 29% |
| rate + inner-loop DR | 10 | 1.24 | 100/100/99 | 100/100/99 | 1.60 | 26% |
| rate + idr + wind 0-2 | 10 | 1.05 | 100/100/98 | 100/100/98 | 2.09 | 29% |
| rate + idr + batch 256 | 10 | 1.38 | 100/100/99 | 100/100/99 | 1.36 | 27% |
| idr, no LR decay | 5 | 1.12 | 100/99/100 | 83/83/81 | 5.90 | 31% |
| idr, no fixes | 5 | 1.04 | 100/100/98 | 100/100/98 | 1.15 | 16% |
| idr, smoothness 0.001 | 5 | 1.18 | 100/100/99 | 100/100/100 | 2.75 | 31% |
| idr, rates ±1 rad/s | 5 | 1.23 | 100/100/100 | 100/100/100 | 1.18 | 31% |
| idr, rates ±4 rad/s | 5 | 1.13 | 100/100/97 | 80/80/77 | 11.71 | 28% |
| idr, width 128 | 5 | 1.03 | 100/100/100 | 100/100/100 | 1.76 | 28% |
| idr, 2M steps | 5 | 2.17 | 100/99/96 | 100/100/97 | 1.79 | 30% |
| w5: width 384 | 5 | 1.23 | 100/100/96 | 99/100/95 | 1.55 | 29% |
| w5: width 512 | 5 | 1.38 | 100/100/97 | 100/100/96 | 1.76 | 29% |
| w5: utd 2 | 5 | 1.92 | 100/100/99 | 100/100/99 | 1.58 | 29% |
| w5: 32 drones | 5 | 1.01 | 100/100/100 | 100/100/100 | 2.08 | 27% |
| w5: planner 256x4 | 5 | 1.30 | 100/100/100 | 98/96/97 | 2.46 | 23% |
| w5: temperature 0.5 | 5 | 1.11 | 100/100/98 | 100/100/98 | 2.11 | 27% |
| w5: horizon 5 | 5 | 1.20 | 100/100/100 | 93/93/97 | 3.07 | 25% |
| w5: wind 0-3 | 5 | 1.12 | 100/100/97 | 100/100/97 | 2.29 | 29% |
| w5: wider DR | 5 | 1.07 | 100/100/97 | 100/100/96 | 2.65 | 30% |
| w5: smoothness 0.0003 | 5 | 1.08 | 100/100/99 | 100/100/98 | 3.48 | 26% |
| w6: precision 0.01/3cm | 5 | 1.13 | 100/100/100 | 100/100/100 | 0.82 | 14% |
| w6: precision 0.03/3cm | 5 | 1.12 | 100/100/100 | 100/100/100 | 0.77 | 27% |
| w6: precision 0.01/1cm | 5 | 1.05 | 100/100/100 | 100/100/99 | 0.65 | 18% |
| w6: combined, with fixes | 10 | 1.32 | 100/100/96 | 100/100/98 | 3.04 | 29% |
| **w6: combined, no fixes** | 10 | 1.20 | 100/100/100 | 100/100/100 | 0.92 | 12% |
| w7: best (+ precision) | 10 | 1.19 | 100/100/99 | 100/100/99 | 0.91 | 7% |
| w7: best + obs | 5 | 1.20 | 100/99/100 | 100/100/99 | 0.55 | 1% |
| w7: best + drop | 5 | 1.16 | 100/100/97 | 100/100/97 | 1.14 | 5% |
| w7: best + ent | 5 | 1.18 | 100/100/99 | 100/100/100 | 0.78 | 12% |
| w7: best + eps | 5 | 1.20 | 100/100/100 | 100/100/99 | 1.05 | 2% |
| w7: best + cont | 5 | 1.28 | 100/100/100 | 100/100/100 | 0.94 | 8% |
| w7: best + fresh | 5 | 1.21 | 100/100/100 | 100/100/100 | 1.41 | 3% |
| w7: best, delays 0-3 | 5 | 1.15 | 100/100/99 | 100/100/99 | 1.07 | 11% |
| w7: best, slow motors | 5 | 1.25 | 100/100/100 | 100/100/100 | 1.31 | 6% |
| w8: final | 10 | 1.18 | 100/100/98 | 100/100/97 | 1.70 | 18% |
| **w8: final + delays 0-3** | 10 | 1.23 | 100/100/99 | 99/99/99 | 1.99 | 17% |
| cascaded PID | – | – | 100/100/100 | 100/100/100 | 0.28 | – |

# Appendix B. Every arm on the stress tests

Stress score = share of stress flights passed (final snapshot). "all" only exists for rate-mode brains and the PID. "vs ref" = difference from "rate + inner-loop DR" on the same seeds, with the 95% range.

| arm | seeds | all | shared | vs ref (all) |
|---|---:|---:|---:|---|
| w8: final + delays 0-3 | 10 | 76 | 79 | +25 [+21, +28] |
| w7: best + obs | 5 | 76 | 82 | +26 [+22, +29] |
| w7: best, slow motors | 5 | 74 | 77 | +24 [+19, +28] |
| w6: combined, no fixes | 10 | 72 | 80 | +20 [+17, +24] |
| w8: final | 10 | 71 | 72 | +20 [+16, +23] |
| w7: best + ent | 5 | 69 | 78 | +19 [+15, +22] |
| w7: best, delays 0-3 | 5 | 68 | 76 | +19 [+14, +23] |
| w7: best + cont | 5 | 67 | 77 | +18 [+12, +23] |
| w7: best + drop | 5 | 67 | 75 | +17 [+10, +24] |
| w6: combined, with fixes | 10 | 66 | 72 | +14 [+11, +17] |
| w7: best (+ precision) | 10 | 65 | 73 | +14 [+10, +18] |
| w7: best + fresh | 5 | 65 | 73 | +15 [+9, +21] |
| w7: best + eps | 5 | 64 | 70 | +14 [+7, +21] |
| w6: precision 0.01/3cm | 5 | 62 | 68 | +12 [+6, +18] |
| w6: precision 0.01/1cm | 5 | 60 | 65 | +10 [+5, +15] |
| w5: width 512 | 5 | 60 | 63 | +10 [+6, +13] |
| w5: 32 drones | 5 | 59 | 63 | +9 [+4, +13] |
| w5: wind 0-3 | 5 | 59 | 65 | +9 [+5, +14] |
| idr, no fixes | 5 | 58 | 63 | +8 [+5, +12] |
| w5: wider DR | 5 | 58 | 62 | +8 [+2, +14] |
| idr, rates ±1 rad/s | 5 | 57 | 55 | +7 [+1, +13] |
| rate + idr + batch 256 | 10 | 57 | 60 | +5 [+2, +8] |
| rate + idr + wind 0-2 | 10 | 57 | 60 | +5 [+2, +9] |
| idr, width 128 | 5 | 56 | 61 | +6 [+0, +12] |
| w5: utd 2 | 5 | 56 | 60 | +6 [+1, +12] |
| w6: precision 0.03/3cm | 5 | 55 | 60 | +6 [-2, +13] |
| w5: temperature 0.5 | 5 | 55 | 59 | +6 [+2, +9] |
| rate | 10 | 54 | 59 | +3 [+0, +6] |
| w5: planner 256x4 | 5 | 54 | 57 | +4 [-3, +11] |
| w5: horizon 5 | 5 | 52 | 56 | +2 [-8, +10] |
| w5: width 384 | 5 | 52 | 55 | +2 [-2, +6] |
| rate + inner-loop DR (ref) | 10 | 51 | 54 | – |
| w5: smoothness 0.0003 | 5 | 50 | 54 | -0 [-6, +5] |
| idr, 2M steps | 5 | 50 | 51 | -0 [-4, +4] |
| idr, smoothness 0.001 | 5 | 48 | 51 | -2 [-7, +2] |
| idr, rates ±4 rad/s | 5 | 41 | 46 | -9 [-30, +5] |
| idr, no LR decay | 5 | 36 | 39 | -14 [-29, -1] |
| cascaded PID | – | 47 | 43 | – |
| torque + wind 0-2 | 5 | – | 27 | – |
| torque, wave 3 (Thursday) | 5 | – | 27 | – |
| torque (wave 4) | 10 | – | 25 | – |

Note: for 5-seed arms the "vs ref" difference uses only seeds 0-4 of the reference, so it can differ slightly from subtracting the two columns.
