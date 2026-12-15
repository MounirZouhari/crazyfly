# Talk script: Teaching a tiny drone to hover (CSI4900 final talk)

Deck: https://claude.ai/artifact/2yDNjv82puNHXS96YLspXu (27 slides).
About 1,600 spoken words: 12 to 13 minutes at a calm pace, with a little room for pauses and the videos. Times in brackets are targets.
Words in [square brackets] are stage directions, not to be read.

---

## 1. Cover (15 s)

Hi everyone, I'm Mounir. For my honours project, with Professor Colin Bellinger, I taught a tiny drone, the Crazyflie, to hover on its own.
It learned by trial and error in a simulator, with a method called TD-MPC2, and then I flew it on the real drone in the lab.

## 2. Goal (25 s)

My goal had three parts.
First, the task: the drone starts somewhere random and has to fly to a point one metre up, and stay within 10 centimetres of it. It weighs 27 grams, so even a small push moves it.
Second, the lab had already trained this task with another method, PPO, so I compare against it.
And third, the hardest part: make it work on the real drone.

## 3. Method (25 s)

The semester went in four steps.
I connected TD-MPC2 to the lab's drone simulator and wrote the tests. I trained models, with up to 32 simulated drones at once on a GPU. Every model flew the same 110 test flights, and I kept a change only if it helped. That loop ran about 500 times.
Then I flew the best model on the real drone, and what the real flights taught me went back into the simulator.

## 4. Reinforcement learning (20 s)

A quick reminder of reinforcement learning. An agent, our controller, acts on an environment, the drone. Fifty times a second it picks an action, and gets back where the drone is now and a reward.
Over many tries, it learns the behaviour that collects the most reward. Gamma just makes later reward count a little less.

## 5. The task in RL terms (30 s)

For our drone: the state is what it senses: position, velocity, spin, tilt, where the target is, and its last command, over the last five steps.
The action is four numbers: a thrust and three turn speeds.
And the reward is the lab's, unchanged: a tiny bonus for staying in the air, points for being close to the target, plus the metres it got closer, and minus one for a crash. A perfect ten-second flight scores about six.

## 6. How it acts (40 s)

So how does TD-MPC2 choose a command?
It has learned its own small model of the drone. Before every command, it imagines a few possible futures. For three tiny steps, six hundredths of a second, its model "d" predicts where the drone goes, and "R" guesses the reward.
After that, a value network, "Q", gives one number for everything that comes later. Like chess: you look a few moves ahead, then you judge the position.
It picks the best future, sends only its first command, and 0.02 seconds later it does it all again.
[point at the formula] The formula says exactly that: imagined rewards, plus Q.

## 7. How it learns (30 s)

How does it learn those networks? During training, every step goes into a memory: where it was, what it did, the reward, where it ended up. It keeps studying random pieces of that memory.
Each network makes a guess, and the guess is checked against what really happened. [point at the picture] It guessed the drone would be here; it was actually there. That gap is the error, and training shrinks it.
On the real drone, nothing is learned anymore: the model is frozen.

## 8. How I decided (20 s)

One important thing: training has a lot of luck in it. Same recipe, different random seed, different result.
So for every idea, I trained five to ten runs, flew them all on the same tests, and kept a change only when its 95 percent range was clearly above zero.

## 9. Random starts (20 s)

First problem: every practice flight started at the same spot. The drone learned that one route by heart and crashed from anywhere else, 82 percent of the time from a corner it hadn't practised.
Random starting spots fixed it: crashes dropped to almost zero.

## 10. Learning-rate decay (25 s)

Second problem: models were great mid-training and worse at the end. They kept changing their minds.
The fix is learning-rate decay: big learning steps first, then smaller ones, like slowing down when you park.
Five runs each: without decay it ends at 60 percent, with decay at 91.

## 11. Turn speeds, not twisting forces (35 s)

The third change was the biggest win.
In the lab's setup, also used by PPO, the brain pushed and twisted the drone directly, with nothing in between. And the real Crazyflie doesn't accept that.
So I switched to what the real drone does: the brain says "turn this fast, with this much thrust", and the drone's own controller, copied from its firmware, checks the gyroscope 500 times a second and adjusts the motors. Like a thermostat.
Same training: in two metres per second of wind, from 3 percent of flights passed to 100.

## 12. Robustness (25 s)

The real drone is never exactly the simulator. So in every practice flight I change the physics a little: weight, motor strength, motor reaction time, a command delay, and wind.
It practises in thousands of slightly different worlds, so the real one is just one more. And with its five-step memory, it can feel how today's drone behaves.

## 13. Every other setting (25 s)

Everything else I tested the same way, one change at a time.
In blue, what clearly helped: a bigger network, more drones at once, practising in wind, wider physics.
In grey, I can't tell: planning five steps ahead instead of three, or training twice as long.
In orange: removing learning-rate decay clearly hurt.

## 14. Faster training (20 s)

To afford 500 trainings, I stacked many drones on the GPU: from three and a half hours per million steps with one drone, to under an hour with 16 to 32. After that it stops improving, because learning steps still run one after another.

## 15. The final simulation model (20 s)

All together, this is the final recipe. In simulation it passes every normal test, hovers within 0.9 centimetres, and passes 72 percent of my hard stress tests, up from 51.

## 16. How it learned (20 s)

On the left, the classic learning curve: from a crash, minus one, to almost perfect, around six, in the first hundred thousand steps. Then it polishes.
On the right, one flight: a burst of points while it flies to the target, then it holds at the maximum.

## 17. Big, small or no planner (25 s)

But there's a catch. On the real drone, the model runs on my laptop, and the drone needs a command every 20 milliseconds. The best simulation model takes 70.
So I timed every combination. The best that fits is the medium network with a small planner: 13 milliseconds. That's the one I flew.

## 18. Compared with the lab's PPO (30 s)

Compared with the lab's PPO on the same task: TD-MPC2 needed about a hundred times fewer practice steps to first hover within 10 centimetres.
But PPO was faster on the clock, because it trains 2,048 drones at once.
The lab's own PPO model hovers within 6 to 10 centimetres; our final model, 0.9. And TD-MPC2 sends commands the real drone accepts.
To be fair, the lab's PPO had two bugs and I didn't retune it.

## 19. Bridge (10 s)

So far, everything was simulation. Now: does it work on the real drone?

## 20. The lab setup (20 s)

OptiTrack cameras see markers on the drone and send its position to my laptop. The laptop plans each command in about 12 milliseconds and sends it by radio, fifty times a second.
And safety stops cut the motors if it tilts too much or tracking is lost.

## 21. First flights (35 s)

First day: it flew, but it bounced up and down by 10 to 15 centimetres.
So I went through the logs and compared every turn command with the moment the gyroscope saw the drone turn. In the simulator: 20 milliseconds. On the real drone: 80.
So by the time the drone reacts, the brain has already sent three more commands. It over-corrects, and bounces.
When I added that delay to the simulator, the same bouncing appeared.

## 22. Retrained (30 s)

So I retrained the same recipe with random delays up to 80 milliseconds, picked a model using simulation tests only, and flew it with the same settings.
Grey, the old model: swinging up to 30 centimetres, thrust slamming on and off. Orange, the new one: within a centimetre, smooth thrust. 8.8 centimetres, down to 1.3.
[video] Here it is, holding still at three different points.

## 23. Bigger moves (25 s)

Left, the target point jumps half a metre. The model was never trained to move, but it only sees the target relative to itself, so it just flies there: one second, then it holds within a centimetre.
Right, following an object, with a version trained on moving targets: 4 centimetres when slow, 14 at almost a metre per second.

## 24. Which version flew best (20 s)

Which version flew best? The retrained model with the small planner: 1.3 centimetres. Without the planner it's just as steady but sits 4 centimetres too high. The bigger planners were too slow for the laptop.

## 25. Flown model vs best simulation model (15 s)

So the model I flew is half the size of the best simulation model, with a smaller planner, but it practised the real delay. Slightly less precise in simulation, but it's the one that can actually fly.

## 26. The sim-to-real gap (30 s)

And this is the main result: the sim-to-real gap.
The first model: 1.1 centimetres in simulation, 8.8 on the real drone. Eight times worse.
With the lab's delay put into the simulator, the simulation got just as bad. So the delay was the gap.
After retraining with it: 1.2 in simulation, 1.3 on the real drone. The gap is closed.

## 27. Limitations and next steps (40 s)

Some limitations: each real result is one flight; my laptop limits which model can fly; fast targets are still hard; and most early stops came from the setup, not the model.
Next: repeat the flights, try bigger jumps, and give the model the target's future path to follow faster.

To sum up: TD-MPC2 learned to hover from far fewer tries than PPO. Turn-speed commands and practice in many different worlds made it robust. And once the simulator had the real delay, what worked in simulation worked on the real drone.
Thank you. I'm happy to take questions.

---

## If they ask

- **Why only 3 steps ahead?** Q covers everything after. Planning 5 steps gave no clear gain (+2, range −8 to +10).
- **Why not fly the best simulation model?** 70 ms per command on the laptop; the drone needs one every 20 ms. A GPU or an onboard computer would fix that.
- **Is the PPO comparison fair?** Same task and reward, but the lab's PPO had two bugs (constant learning rate, leaky reset) and was not retuned, so it is a baseline. PPO wins on clock time thanks to 2,048 parallel drones.
- **How did you measure the delay?** In the flight logs I compared each turn command with the gyroscope's measured turn, step by step. The best match was 4 steps (80 ms) on the real drone and 1 step (20 ms) in the simulator.
- **How did you pick the flown model?** With simulation tests only (the real delay and stress tests), before flying.
- **What is the 95% range?** If the experiment were repeated many times, the true average change would fall in that range 95% of the time. Above zero means the change really helps.
