"""Build WAVE9_REPORT.pdf: what changed after the Dec 7 flights, why, and what the retraining found.
python build_report.py   (needs fig/ from make_figs.py; results/ from analyse_b9.py if available)"""
import html
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" / "b9_report.md"
LAB = HERE / "results" / "lab_section.html"
WAVE10 = HERE / "results" / "wave10.html"


def md_tables_to_html(md):
    """The analysis report is markdown with pipe tables, headings and bullets: enough for this."""
    out, rows = [], []

    def flush():
        if rows:
            head, body = rows[0], [r for r in rows[2:]]
            out.append("<table class='res'><tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in head) + "</tr>"
                       + "".join("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>" for r in body)
                       + "</table>")
            rows.clear()
    for line in md.splitlines():
        if line.startswith("|"):
            rows.append([c.strip() for c in line.strip("|").split("|")])
            continue
        flush()
        if line.startswith("### "):
            out.append(f"<h4>{html.escape(line[4:])}</h4>")
        elif line.startswith("## "):
            out.append(f"<h3>{html.escape(line[3:])}</h3>")
        elif line.startswith("# "):
            continue
        elif line.startswith("- "):
            out.append(f"<p class='li'>• {html.escape(line[2:])}</p>")
        elif line.strip():
            text = html.escape(line).replace("\\*", "*")
            out.append(f"<p>{text}</p>")
    flush()
    return "\n".join(out)


CSS = """
@page { size: A4; margin: 16mm 15mm 16mm 15mm; }
body { font-family: 'DejaVu Sans', Arial, sans-serif; color: #191919; font-size: 10pt; line-height: 1.45; }
h1 { font-size: 20pt; margin: 0 0 4px; }
h2 { font-size: 13.5pt; margin: 22px 0 6px; padding-bottom: 3px; border-bottom: 2px solid #257de0; break-after: avoid; }
h3 { font-size: 11pt; margin: 14px 0 4px; break-after: avoid; }
h4 { font-size: 10pt; margin: 10px 0 3px; color: #444; break-after: avoid; }
p { margin: 4px 0 7px; }
p.li { margin: 2px 0 2px 10px; }
.sub { color: #666; margin-bottom: 14px; }
.box { background: #f3f7fd; border-left: 4px solid #257de0; padding: 8px 12px; margin: 10px 0; break-inside: avoid; }
.warn { background: #fff5ec; border-left-color: #f47230; }
.good { background: #eefaf5; border-left-color: #00b894; }
img { width: 100%; margin: 6px 0 2px; break-inside: avoid; }
.cap { font-size: 8.5pt; color: #555; margin: 0 0 12px; }
table { border-collapse: collapse; width: 100%; margin: 6px 0 12px; font-size: 8.8pt; break-inside: avoid; }
th, td { border-bottom: 1px solid #e3e3e3; padding: 3px 5px; text-align: left; vertical-align: top; }
th { background: #f5f5f5; font-weight: bold; }
table.res { font-size: 7.6pt; }
code { font-family: 'DejaVu Sans Mono', monospace; font-size: 8.6pt; background: #f4f4f4; padding: 0 3px; }
ul { margin: 4px 0 8px 18px; padding: 0; } li { margin: 2px 0; }
.pb { break-before: page; }
"""

BODY = """
<h1>Wave 9: teaching the medium model the real drone's delay</h1>
<div class="sub">What changed after the 7 December 2026 flights, why, and what the retraining found · 8 December 2026 · section 8: wave 10, trying to fix fast targets</div>

<div class="box">
<b>In one paragraph.</b> On 7 December the medium model hovered, but 11–15 cm off the target and bobbing up and down.
The flight logs show why: the real drone reacts to a command about 3 control steps (≈ 60 ms) later than the
simulator the model was trained in, and the model had only ever practised with 0–1 steps of delay. Put that same
delay into the simulator and the same model shows the same error (11.8 cm). So I retrained exactly the same model
recipe, changing only the practice conditions: random delays of 0–4 steps (one version) or 0–8 steps (another),
and slower motors (10–100 ms instead of 10–50 ms). A second pair of models also practises following a target that
moves (still, slow or fast, up to 1 m/s). Each version was trained 11 times (11 "seeds") on Narval, tested in
the same fixed conditions, and compared with statistics. The flight script and the flight page can now follow
OptiTrack object 90.
</div>
<div class="box good">
<b>Result.</b> At the real drone's delay the retrained models hover 1.2–2.0 cm from the target instead of 6.4–12.7 cm, and
follow a target moving at 0.5 m/s within 3–5 cm, with no loss in plain hovering. Delay 0–4 and 0–8 are <i>not</i> the same:
0–8 survives much longer delays but is slower with fast targets and weaker in strong wind. <b>For the lab: hover with
"Delay 4" (backup "Delay 8"), follow object 90 with "Follow" at up to 0.5 m/s.</b> All three are in the flight page.
</div>

<h2>1. Why the drone wobbled</h2>
<p><b>What "delay" means here.</b> Every 20 ms (one <i>step</i>) the laptop reads the drone's position from OptiTrack,
the model decides a command (thrust and turning speeds) and the radio sends it. On the real drone each part takes
time: OptiTrack processing and Wi-Fi, the model's thinking (13 ms), the radio, the drone's firmware, and the motors
spinning up. The model only sees the result of a command some time later. If it was never trained with that
waiting time, it keeps pushing because it does not see an effect yet, overshoots, corrects too late, and the drone
bobs up and down.</p>

<p><b>How I measured it.</b> For every 20 ms step of yesterday's flights I compared the command sent with what the drone
did afterwards: its gyro (turning) and its up/down acceleration. The time shift where the two match best
(the peak of the <i>cross-correlation</i>) is the response time. I measured the same way on simulated flights with the
same model, for every combination of delay (0, 2, 3, 4, 5 steps) and motor lag (20, 50, 100 ms), and looked
for the simulated drone whose response matches the real one.</p>

<img src="fig/f1_delay_xcorr.png">
<div class="cap">Figure 1. The dot marks each curve's peak: how long after a command the drone responds most. The real drone
(orange) peaks at 80 ms for turning and 120 ms for thrust; the simulator as trained (gray) peaks at 20 ms and 60 ms.
With 3 steps of delay and 50 ms motor lag (blue), the simulator's peaks move to where the real ones are (within one step).</div>

<table>
<tr><th>Simulator setting</th><th>Turn peak (steps)</th><th>Thrust peak (steps)</th><th>Hover error</th></tr>
<tr><td>no delay, motor 20 ms (what the model trained on)</td><td>1</td><td>3</td><td>1.6 cm</td></tr>
<tr><td>2 steps, motor 50 ms</td><td>4</td><td>5–6</td><td>6.8 cm</td></tr>
<tr><td>3 steps, motor 20 ms</td><td>4</td><td>6</td><td>10.4 cm</td></tr>
<tr><td>3 steps, motor 50 ms</td><td>5</td><td>6–7</td><td>12.2 cm</td></tr>
<tr><td>4 steps, motor 50 ms</td><td>6</td><td>7–8</td><td>14.2 cm</td></tr>
<tr><td>5 steps, motor 100 ms</td><td>7</td><td>9–11</td><td>fell after 2.5 s</td></tr>
<tr><td><b>real drone, 7 Dec (good flights)</b></td><td><b>4</b></td><td><b>6–7</b></td><td><b>11–15 cm</b></td></tr>
</table>
<p>The real drone sits between "2 steps + slow motors" and "3 steps"; I call <b>3 steps + 50 ms motors</b> the
best estimate (<code>real_est</code> in the tests) and <b>4 steps + 50 ms</b> the slightly harsher "real" test
condition. Both measurements were made the same way (in closed loop, with the model flying), so they compare fairly.</p>

<img src="fig/f2_height_wobble.png">
<div class="cap">Figure 2. Height error during hover. Without delay the simulated drone barely moves (gray). With a 3-step
delay it bobs by 10–30 cm about once a second (blue), like the real drone (orange). The real drone also sits lower on
average: that part comes from thrust calibration and battery sag, which the delay does not explain.</div>

<div class="box warn"><b>What this rules out.</b> The laptop's thinking time is part of the delay (13 ms of ≈ 60 ms) but
the model is never late: 95 % of decisions took under 16.5 ms of the 20 ms. In Narval's tests the full planner (which
would need a GPU) is no better than the laptop's small planner (100 % vs 99.5 % success, 1.1 vs 1.2 cm). A faster
computer would shave less than one step; the fix is to train with the delay.</div>

<h2>2. What I changed in training, and what I kept</h2>
<p><b>Kept exactly</b> (the recipe of the model that flew, <code>w4_rate_idr_nofix</code>): network width 256,
16 simulated drones in parallel, 1 million training steps in two halves, learning-rate decay, thrust + turning-speed
commands up to 2 rad/s, inner-loop strength 0.7–1.4×, 5-step memory, no extra TD-MPC2 fixes, the same reward,
the same starting positions. The configuration check confirms that <i>nothing</i> outside the practice conditions differs.</p>
<p><b>Changed</b> (domain randomisation: each simulated flight draws a new value at random, so the model learns to cope
with the whole range instead of one exact drone):</p>
<img src="fig/f3_ranges.png">
<div class="cap">Figure 3. Practice ranges before and after. The orange band is what the real drone measured.</div>
<ul>
<li><b>Command delay 0–4 steps</b> (0–80 ms): covers the real ≈ 3 with one step of margin. Smaller ranges keep the model
precise when the delay is short.</li>
<li><b>Command delay 0–8 steps</b> (0–160 ms): your "try also with 8". Much more margin (e.g. a slower radio day,
Wi-Fi hiccups), but a model that must also handle 160 ms may become more cautious and less precise at 60 ms. Only
the tests can say which matters more, so both were trained on the same 11 seeds.</li>
<li><b>Motor lag 10–100 ms</b> (was 10–50): the logs fit 20–100 ms. A Nov 23 test (wave 8) had already found
that 10–100 ms helps.</li>
</ul>
<p>To make room for 8 steps the simulator's command queue grew from 4 to 8 entries. A check confirms that with the old
settings the new simulator gives <i>bit-identical</i> flights to the old one, so nothing else moved.</p>

<h2>3. The follow models (moving target)</h2>
<p>The two follow models (delay 0–4 and 0–8) also practise with a moving target. In each practice flight the target
either stays still (30 % of flights, so hovering stays a core skill) or moves along a smooth random path made of two slow
waves per direction, like an object carried by hand: top speed 0.1–1.0 m/s, up to ±1.2 m sideways and ±0.4 m up/down.</p>
<img src="fig/f4_targets.png">
<div class="cap">Figure 4. What the follow models practise on: smooth wandering targets (left), and the spread of top speeds (right).</div>
<p><b>What the model sees.</b> The model is told its position and speed <i>relative to the target</i>: "you are 20 cm
behind it and it is pulling away at 0.4 m/s". For a still target that is exactly what the hover model always saw, so
a follow model is also a hover model, and on the real drone the same position shift works. The flight script sends the
target's velocity too (estimated from OptiTrack). A check confirms that a still target gives exactly the hover observation
and reward.</p>

<h2>4. How it was checked</h2>
<h3>Before training (laptop and Narval GPU, all passed)</h3>
<table>
<tr><th>Check</th><th>What it proves</th></tr>
<tr><td>1. Bit-identical to the old simulator</td><td>with the old settings (delay 0–1 and 0–4) every position is the same as before the change</td></tr>
<tr><td>2. Delay draws</td><td>each flight's delay covers exactly 0–4 or 0–8</td></tr>
<tr><td>3. Delay meaning</td><td>a delay of L = 1, 4, 6, 8 steps is exactly "the same commands, sent L steps later"</td></tr>
<tr><td>4. Target paths</td><td>30 % still, top speed ≤ 1 m/s, never beyond ±1.2 m / ±0.4 m, never below 0.5 m height</td></tr>
<tr><td>5. Relative observation</td><td>at every step the numbers the model sees match position/velocity minus the target's</td></tr>
<tr><td>6. Still target = hover</td><td>the follow option with a still target changes nothing</td></tr>
<tr><td>7. Parallel drones</td><td>16 drones with moving targets end and restart correctly</td></tr>
<tr><td>8. Configs</td><td>the four new configs differ from the flown recipe only in the intended settings</td></tr>
<tr><td>GPU smoke test</td><td>a short follow + delay-8 training on Narval, then every test script on it</td></tr>
</table>
<h3>After training (every seed, the laptop's 64×2 planner)</h3>
<ul>
<li><b>Follow test</b>: 50 fixed starts × target motions (still; back-and-forth at 0.25 / 0.5 / 1.0 m/s; circles at
0.5 / 1.0 m/s; up-down; random hand-like paths) × conditions (no delay; real_est 3 steps; real 4 steps; real + 2 m/s
wind; 6 steps; 8 steps). Score: median distance to the target over the last 7 s of each 10 s flight.</li>
<li><b>Real-delay stress test</b>: hover at delays 3–8 with wind 2–4 m/s, an 8 m/s gust, 20 % extra mass, weak motors,
and everything at once.</li>
<li><b>Regression tests</b>: the usual hover test and the 22 Nov stress test, to make sure nothing got worse without delay.</li>
<li><b>References</b>: the same follow and real-delay tests on the model that flew (5 seeds of its recipe, incl. the flown seed 4)
and on the small model's recipe.</li>
</ul>
<p><b>Statistics.</b> Training is random: the same recipe gives a better or worse model depending on the seed. So each recipe
is trained 11 times and judged by its <i>average</i> over seeds, with a 95 % interval from resampling the seeds (bootstrap, 10 000 times).
Two recipes differ only when the interval of their difference excludes zero. The seed for the lab is the best of 11 on the
real-delay tests; picking the best of 11 flatters it a little, so each recipe's median seed is reported too.</p>

<h2>5. Following object 90 in the lab</h2>
<p>The flight script (<code>--follow-rb-id 90</code>) and the flight page ("Follow an object") now: take off and hover as
before; after the climb and 2 s of hover, fly to a point above object 90 (default 0.5 m) and chase it. Safety:</p>
<ul>
<li>the target point never moves faster than the speed cap (default 0.8 m/s; the models trained up to 1.0);</li>
<li>it stays within a circle around the take-off spot (default 1 m) and between 0.6 m and 1.5 m height;</li>
<li>if object 90 is lost, the drone holds the last point; the motors stop if the drone drifts more than 0.8 m from the point;</li>
<li>when time is up it flies back over the take-off spot, then lands as before;</li>
<li>it warns if the chosen model was never trained on moving targets.</li>
</ul>
<img src="fig/f5_follow_sim.png">
<div class="cap">Figure 5. Simulated flight of the full flight script (yesterday's medium model, no delay): the object circles
at 0.5 m/s; after catching up (2 s) the drone stays 2.2 cm from the target (median).</div>
"""

TAIL = """
<h2 class="pb">9. Honest limits</h2>
<ul>
<li>The simulator is still a simulator: the delay explains the up-down wobble, not the few-cm low height (thrust
calibration, battery sag). Raising "Hover thrust" by 2–4 % in the flight page is still the fix for that part.</li>
<li>The best estimate of the delay comes from flights where the model itself was flying; the measurement and the simulator
were treated the same way, but different noise on the real drone can shift a peak by one step.</li>
<li>The follow models practised with a perfectly known target velocity; on the real drone it is estimated from
OptiTrack, smoothed, and capped. Start slow (0.3 m/s cap) and raise it.</li>
<li>The laptop went to sleep at 1:20 AM, which cut the Narval connection; training started at 11:48 instead of overnight.
The laptop is now kept awake while jobs run (do not close the lid).</li>
</ul>
<h2>10. Where everything is</h2>
<table>
<tr><th>File</th><th>What</th></tr>
<tr><td><code>hover_task.py</code></td><td>simulator: 8-step command queue, minimum delay, moving targets, relative observation</td></tr>
<tr><td><code>tdmpc2_jax/config_b9_*.yaml</code></td><td>the four recipes (lag4, lag8, follow_lag4, follow_lag8)</td></tr>
<tr><td><code>check_wave9.py</code></td><td>the eight checks</td></tr>
<tr><td><code>follow_eval.py</code>, <code>stress_eval.py --set real</code></td><td>the tests</td></tr>
<tr><td><code>analyse_b9.py</code></td><td>averages, intervals, comparisons, seed pick</td></tr>
<tr><td><code>cluster/launch_b9.sh</code></td><td>the Narval jobs (4 recipes × 11 seeds + references)</td></tr>
<tr><td><code>hardware/fly_tdmpc2.py</code>, <code>hardware/flight_ui*</code></td><td>follow mode, flight page controls</td></tr>
<tr><td><code>tdmpc2_jax/config_b10_*.yaml</code>, <code>check_wave10.py</code>, <code>diag_follow.py</code>,
<code>cluster/launch_b10.sh</code></td><td>wave 10: the two fast-target recipes, their checks, the diagnosis, the jobs</td></tr>
<tr><td><code>reports/wave9/</code></td><td>this report, its figures, the delay measurement (<code>xcorr.py</code>, <code>runs.txt</code>)</td></tr>
</table>
"""


def main():
    narrative = HERE / "results" / "narrative.html"
    results = "<h2 class='pb'>6. Results</h2>" + (narrative.read_text() if narrative.exists() else "")
    appendix = ("<h2 class='pb'>Appendix: every number</h2><p>Output of <code>analyse_b9.py</code>, all seeds. "
                "Brackets: 95 % bootstrap interval over seeds.</p>" + md_tables_to_html(RESULTS.read_text())) \
        if RESULTS.exists() else ""
    lab = LAB.read_text() if LAB.exists() else "<h2>7. What to fly in the lab</h2><p>After the results.</p>"
    wave10 = WAVE10.read_text() if WAVE10.exists() else ""
    doc = f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Wave 9 report</title><style>{CSS}</style></head><body>{BODY}{results}{lab}{wave10}{TAIL}{appendix}</body></html>"
    (HERE / "WAVE9_REPORT.html").write_text(doc)
    pdf = HERE / "WAVE9_REPORT.pdf"
    subprocess.run(["/snap/bin/brave", "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", (HERE / "WAVE9_REPORT.html").as_uri()],
                   check=True, timeout=120, capture_output=True)
    print(pdf, pdf.stat().st_size // 1024, "kB")


if __name__ == "__main__":
    main()
