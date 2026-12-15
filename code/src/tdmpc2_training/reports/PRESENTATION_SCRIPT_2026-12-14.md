# CSI4900 final presentation: script (version 2, Dec 14)

22 slides, about 12 minutes 15 seconds (limit 13). The time in brackets is a guide. Practise it out loud a few
times, then say it in your own words while pointing at the graph. Videos play while you talk: they
add no time.

**Changes from the current deck** (marked NEW or FIX below):
- NEW slide 3: the semester in four steps (the story in order).
- NEW slide 8: Batch 1 to Batch 2, "practising one start = memorising".
- NEW slide 11: TD-MPC2 vs PPO scorecard (samples, clock time, parallel drones, precision, real drone).
- Slide 10 now lists the three bottlenecks you fixed (training time, a multi-drone bug, laptop decision time).
- Slide 17 now tells the full lab story: first flips, the fixes, the bounce, the logs, the 80 ms delay,
  and the bounce reproduced in the simulator before retraining.
- FIX slide 16 and 22: the 72% vs PID is the best *simulation* model (width 512). The laptop-sized
  family you flew scores about 60%. Say it, before someone asks.
- FIX slide 14: hover error 4.1 -> 1.6 cm (the research log's headline), not 1.4.
- FIX slide 18: say "before the next lab session", not "overnight" (the laptop slept that night and
  wave 9 was launched on Dec 8).
- Removed the "points in a test flight" slide; its one key fact (0.011 per step is the maximum) moved to
  the reward slide.
- Videos: simulation on slide 2, real hover on slide 18, real following on slide 20.

---

## 1. Cover (15 s)

Hi, I'm Mounir. My honours project, with Professor Colin Bellinger, is about teaching a tiny drone,
the Crazyflie, to fly with a reinforcement learning method called TD-MPC2. First in simulation, then
on the real drone.

## 2. The problem and the three questions (30 s) [VIDEO: simulation]

This is the task in the simulator. The drone weighs 27 grams. It has to fly to a point one metre up
and stay within 10 centimetres.

My approved plan was: plug TD-MPC2 into the lab's simulator, compare it with PPO, the method the lab
used before, and find how it scales with parallel simulations and where the bottlenecks are.
Professor Bellinger then pushed me further, to the real drone. So: speed, robustness, and the real
drone.

## 3. NEW: My semester in four steps (30 s)

Here's the semester in order.
October, Batch 1: every practice flight started from the same spot.
Early November, Batch 2: random starts.
Late November, Batch 3: about 460 training runs to make it faster and tougher.
December: two days in the lab with the real drone.
Each step fixed a problem the previous one found. I'll follow that order.

## 4. TD-MPC2 learns how the drone moves, then plans with it (30 s)

TD-MPC2 is like learning to ride a bike: after a while you know "if I lean left, I go left", and you
imagine what happens before you move.
Every 20 milliseconds it looks at the drone, imagines plans inside its own learned model, and does the
first move of the best one.
PPO skips the model. It's cheap per step but needs millions of tries. TD-MPC2 needs far fewer tries,
but each step costs more computing.

## 5. Before every move, it imagines 128 futures (35 s)

This picture is an illustration, not data.
Before each move it imagines 128 short futures, three moves ahead. Crashing in its head is free.
Each plan gets a score: the points for those three moves, plus a guess of all the points after, from a
second network called Q. That's why a short plan can still aim at a far target.
It keeps the best 16, tries again around them, three rounds, and does only the first move.
And it learns by comparing what it imagined with what really happened.

## 6. The reward (30 s)

It learns by chasing points. I used the lab's reward unchanged.
Every 20 milliseconds: a tiny bonus for being in the air, up to 0.01 for being close, a bonus for
getting closer, and minus one for a crash. A perfect 10-second flight is worth about 6 points.
Notice the curve is almost flat at the target: one centimetre off pays almost the same as perfect. A
trained model sits at 0.011 per step, the maximum. That flat top comes back later.

## 7. Every model faces the same exam (30 s)

A flight passes if it doesn't crash and stays within 10 centimetres over the last two seconds.
Every model flies the same 110 test flights, including from a corner it never practised from and from
outside the practice area. Then hard stress tests, written down before I saw any results.
And every setting is trained 5 to 11 times with different random seeds, so one lucky run can't fool
me.

## 8. NEW: Practising one start means memorising (35 s)

Batch 1 taught me the first lesson. When every practice flight starts from the same spot, both
methods memorise the route.
The large TD-MPC2 got within 6 centimetres from its own start, but crashed 36 out of 36 flights from
sideways starts. PPO did the same.
So in Batch 2 every practice flight starts somewhere new. Random starts beat the single start by 20 to
34 points, and the small model reached 78, 83 and 59 percent on the three test groups, with almost no
crashes.

## 9. TD-MPC2 needs about 100 times less practice than PPO (35 s)

First question, speed. Practice steps on the bottom, log scale. Up the side, the share of flights
within 10 centimetres.
TD-MPC2 first succeeds after 100 to 175 thousand steps. PPO needs 8 to 20 million. About 100 times
less practice.
But on the clock it's the opposite: 47 minutes against two and a half, because PPO runs 2,048 drones at
once.

## 10. Where the time goes, and the bottlenecks I fixed (45 s)

So where does the time go? One training step: simulate 7 milliseconds, plan 10, learn 3. Planning is
the biggest piece, and the GPU is only about a quarter busy.
First fix: many drones practising at once. One drone takes 3.5 hours per million steps; 16 drones take
one hour, 3.5 times faster. After 32 it's flat, because every new experience still needs one learning
update, and those run one after another. Fewer updates would be even faster, but quality dropped beyond
8 drones.
Second: running many drones exposed a bug in the TD-MPC2 code's memory buffer. I found and fixed it.
Third, the laptop: it has 20 milliseconds per decision, which comes back on the real drone.

## 11. NEW: TD-MPC2 vs PPO, side by side (35 s)

Putting the PPO comparison together.
Practice needed: TD-MPC2 wins, by about 100 times.
Clock time and parallel drones: PPO wins. It scales to thousands of drones; TD-MPC2 stops at 16 to 32.
Precision from its own start in Batch 1: PPO was actually a bit better, 2.8 centimetres against 5.7.
Both crashed from new starts.
On the real drone, the lab's PPO code I audited only really controlled thrust, so there's no matching
number next to mine.
Caveat: the lab's PPO had two bugs and I didn't re-run it, so it's a baseline, not a tuned rival.

## 12. FIX: What I changed, from the Batch 2 model to the one I flew (35 s)

Slide content, as a before / after table:

| Setting | Batch 2 model (D) | Model I flew (delay4) |
|---|---|---|
| Commands | thrust + twisting forces | thrust + turn speeds (max 2 rad/s), through the drone's own controller |
| What it sees | the current moment (31 numbers) | the last 5 moments (155 numbers) |
| Network width | 128 | 256 |
| Drones practising at once | 1 | 16 |
| Learning-rate decay | off | on, down to 10% over the second half |
| Random physics | none | weight and motors ±5%, wind up to 1 m/s, motor speed 10-100 ms, controller strength ×0.7-1.4 |
| Command delay in practice | none | 0-4 steps (0-80 ms) |
| Planner | 128 plans × 3 rounds, horizon 3 | same |
| Reward | the lab's | the lab's, unchanged |

Second question: what makes it robust. Here's everything I changed between the Batch 2 model and the
one I flew. New commands, a short memory of the last five moments, a bigger network, 16 drones, decay,
random physics and delay. The planner and the reward stayed the same.
I tested each change, mostly one at a time: about 460 training runs. Next, the ones that mattered.

## 13. Slowing the learning near the end stops forgetting (30 s)

First problem: models got worse near the end of training.
Orange is normal training: it climbs, then wanders. Teal is the same, but over the second half the
learning steps shrink to 10 percent. That's learning-rate decay, my addition. It keeps improving.
At the end of training: 63 percent without it, 91 with it.

## 14. From forces to turn speeds: let the drone's own controller handle the motors (40 s)

This was the biggest win. Before, the agent sent thrust plus three twisting forces, 50 times a second,
with nothing correcting in between. And the real Crazyflie doesn't even accept twisting forces over the
radio.
So I switched to rate commands: thrust plus how fast to turn around each axis, up to 2 radians per
second. Not an angle, a turning speed. I copied the drone's built-in rate controller into the
simulator. It reads the gyro 500 times a second and adjusts the four motors to hit that speed, like a
thermostat.
Same recipe, same ten seeds: in 2 metre-per-second wind, 3 percent to 100. Gusts: 15 to 100. Hover
error: 4.1 to 1.6 centimetres.
I also tried a limit of 1 and 4 radians per second: 4 made one run in five collapse, and 1 was weaker
in strong wind, so I kept 2.

## 15. One knob at a time: what helped on hard tests (35 s)

Then one knob at a time, five seeds each, on the hard tests. The dot is the average change, the line
is the 95 percent range. Teal surely helps, grey can't tell, orange surely hurts.
A bigger network, more drones, practising in wind, more random physics: all clearly help.
A bigger planner and planning further ahead didn't clearly help. Turning decay off clearly hurts.
The catch: width 512 is the best in simulation, but too slow for my laptop.

## 16. FIX: The best simulation model beats a hand-tuned PID (35 s)

All the winners together, ten seeds: hard tests went from 51 to 72 percent, and 76 with delay
practice. A hand-tuned PID, the classic controller, gets 47. It runs out of correction when the drone
is heavier or the motors weaker.
To be clear, that's the width-512 simulation model. The smaller one my laptop can run scores about 60.
And the PID is more precise: 0.28 centimetres against 0.92. That's the flat reward: the last
centimetre is worth almost nothing.

## 17. First flights: it flew, but it bounced (50 s)

Third question, the real drone. Cameras track it, my laptop runs the width-256 model with a small
planner in 13 milliseconds, and sends thrust and turn rates over the radio.
The first day was mostly debugging. The drone flipped twice: once because the camera system had its
front and back swapped, once because the model's commands built up in the drone's controller while it
sat on the table. So I added a level scripted take-off.
Then it flew, but it bounced 10 to 15 centimetres. I lined up the commands with the gyro in the logs:
in the simulator the drone reacts after 20 milliseconds, the real one after about 80, four steps late.
My model had practised with at most one step of delay. I added that delay to the simulator, and the
same bouncing appeared there.

## 18. FIX: Retrain with the real delay, fly again (40 s) [VIDEO: real hover]

So before the next session I retrained with a random delay of zero to four steps and slower motors,
eleven seeds, and picked one using simulation tests only.
On the chart, the old model swung up to 30 centimetres, thrust slamming between zero and max 81
percent of the time. The new one stays within about a centimetre, at a limit 2 percent of the time.
And on the right, the new model on the real drone, holding still at three different points.
8.8 centimetres down to 1.3. The simulator, with the real delay, had predicted 1.2 to 2.

## 19. Without the planner it flies, but sits too high (25 s)

Does the planner matter on the real drone? Without it, the drone is just as steady, but sits almost 4
centimetres too high: 4.8 instead of 1.3. The planner removes that offset.
One flight each, so these are first results, not statistics.

## 20. Jumping to a new point, with no retraining (20 s)

Then a new job, with no retraining. The target jumps half a metre and the model picks its own speed: it
arrives in about a second at 0.8 metres per second, barely overshoots, and holds within a centimetre.
The simulator had said 1.06 seconds and 0.87.

## 20b. Following a moving object (20 s) [VIDEO: real following, 20 s]

And here it follows a moving object I carry around. The target point sits half a metre above the
object. When the object moves slowly it stays within about 4 centimetres; at 0.8 metres per second
it's about 14. This model practised with moving targets and the real delay. Fast targets are still
hard: that's on my next-steps list.

## 21. Limitations and next steps (30 s)

Limitations: one real flight per condition, so no error bars yet. The PPO had bugs and I tuned the PID
after seeing the tests. The one-knob tests used five seeds, because of compute. And the reward doesn't
pay for the last centimetre.
Next: many more real flights, a reward that pays for precision, a way to use many drones without one
update per step, and faster following.

## 22. FIX: Conclusion (30 s)

To wrap up. TD-MPC2 needs about 100 times less practice than PPO, and 16 to 32 parallel drones make it
3.5 times faster; beyond that, learning updates are the bottleneck.
Rate commands, learning-rate decay and random physics made it tougher than a PID in simulation.
And once the simulator had the real delay, it predicted the real drone: 1.3 centimetres.
Thank you. I'm happy to take questions.

---

## Likely questions, with short answers

1. **Is the model that beat the PID the one you flew?** No. The 72% model is width 512 and takes 31-70 ms
   per decision on my laptop, over the 20 ms limit. I flew the width-256 family (about 60% on the hard
   tests, 13 ms with the small planner), retrained with the real delay.
2. **Why not re-run PPO fairly?** The project's focus was TD-MPC2. I documented PPO's two bugs (the
   learning rate never decayed; the reset leaked the previous action) and kept it as a historical
   baseline. A fair re-run is future work.
3. **Why does PPO train faster on the clock if TD-MPC2 needs fewer steps?** PPO runs 2,048 drones and
   shares each update over a big batch. TD-MPC2 plans for every drone and does one learning update per
   new experience, one after another, so it saturates at 16-32 drones.
4. **Why does the planner fix the height offset?** The policy network alone has a biased thrust. The
   planner checks its moves against the model's predicted rewards over three steps, which corrects the
   bias. Hovering needs about 76% of max thrust in simulation, so small biases matter.
5. **How did you measure the delay?** Cross-correlation between the commanded turn rate and the gyro in
   the flight logs: the response peaks 4 steps (80 ms) later on the real drone, 1 step in the
   simulator. Adding 3 steps of delay in the simulator reproduced the bouncing.
6. **How do you know your TD-MPC2 code is correct?** I ran it on two standard benchmarks from the paper.
   Walker-walk scored 981-985 against the published 979, and cheetah-run 873-876 against 758.
7. **Why rate commands?** The drone's own controller corrects 500 times a second between my 50 decisions,
   and it's the command the real Crazyflie accepts over the radio.
8. **Why only 5 seeds for the one-knob tests?** Compute. The final comparisons use 10-11 seeds, and each
   result is given with a 95% range.
9. **Why not a precision reward?** I tried a bonus near the target. Alone it helped (1.6 to 0.8 cm), but
   inside the full recipe it lowered the hard-test score, so it's off. Next step.
10. **Why horizon 3?** It's the paper's default. Horizon 5 and a bigger planner did not clearly help, and
    longer horizons cost time per decision.
