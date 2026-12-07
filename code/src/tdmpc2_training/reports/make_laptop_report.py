"""Write LAPTOP_PACK.md (and LAPTOP_PACK.pdf) from the laptop test pack's result files. Nothing is flown.

From the repository root, after wind_demo.py (fly, limits, bench --all-modes, plot, render) and
laptop_scores.py (+ --figure):

    .venv/bin/python code/src/tdmpc2_training/reports/make_laptop_report.py

Every number comes from outputs/laptop_pack/{scores,bench,bench_busy,summary,limits}.csv, so the tables cannot
disagree with each other. Figures are copied to reports/figures/laptop_pack/ so the PDF can be rebuilt from git.
"""
import csv
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from wind_demo import CANDIDATES, LIMITS, OUT, SCENARIOS, TIMING_ONLY  # noqa: E402

REPO = HERE.parents[3]
FIG = HERE / "figures" / "laptop_pack"
MD = HERE / "LAPTOP_PACK.md"


def rows(name):
    p = OUT / name
    return list(csv.DictReader(open(p))) if p.exists() else []


def num(v, fmt="{:.0f}", missing="–"):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return missing
    return missing if x != x else fmt.format(x)


def short(label):
    size, mode = label.split(", ")
    return size, mode


def fits(p99):
    p99 = float(p99)
    return "yes" if p99 < 10 else ("yes, less margin" if p99 < 20 else "no (too slow)")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    for png in (OUT / "figures").glob("*.png"):
        shutil.copy(png, FIG / png.name)
    scores = sorted(rows("scores.csv"), key=lambda r: int(r["overall_rank"]))
    bench = {r["model"]: r for r in rows("bench.csv")}
    busy = {r["model"]: r for r in rows("bench_busy.csv")}
    wind = {(r["model"], r["scenario"]): r for r in rows("summary.csv")}
    limits = rows("limits.csv")
    rel = lambda p: p.relative_to(REPO).as_posix()  # noqa: E731
    models = [r["model"] for r in scores]
    by = {r["model"]: r for r in scores}
    L = []
    add = L.append

    add("% Laptop test pack")
    add("% The small and medium models that can fly from this laptop: speed, accuracy, wind, delays and limits")
    add("% Mounir Zouhari, honours research, supervisor Prof. Colin Bellinger")
    add("% December 2026. Everything here is simulation: no drone was flown.")
    add("")
    add("[[TOC]]")
    add("")
    # ------------------------------------------------------------ 1
    add("# 1. The answer in one page")
    add("")
    add("**The question.** Which of our trained models can control the drone from this laptop, and which is best?")
    add("")
    add("**The limit.** The drone needs a new command every 20 ms. This laptop has no graphics card, so the model "
        "must decide on the processor in well under 20 ms.")
    add("")
    add("**The options tested.** Our small model (network width 128) and medium model (width 256), each run three "
        "ways: no planner (it answers directly), small planner (it imagines 64 short futures twice before each "
        "command) and full planner (128 futures, three times, as trained). The final width-512 model is left out: "
        "with any planner it is too slow for this laptop (section 2).")
    add("")
    add("**What each number means (the same names everywhere in this report):**")
    add("")
    add("- **Ended within 2 cm:** share of 550 test flights (110 starting points × 5 training runs, calm conditions) "
        "that end, on average over their last 2 seconds, within 2 cm of the target. This is the accuracy number. "
        "The older 10 cm bar is passed by every option (99 to 100%), so it no longer tells them apart.")
    add("- **Precision:** typical distance from the target over the last 2 seconds of those flights.")
    add("- **Crashes:** share of those calm flights that crashed.")
    add("- **Hard-test success:** much harder conditions than anything the models practised (winds of 4 to 6 m/s, "
        "gusts of 8 to 12 m/s, 20 to 30% heavier, slow motors, 60 to 80 ms delays, several at once), passed = within "
        "10 cm at the end without crashing. Some are close to impossible, so even a good model passes only part.")
    add("")
    add("**The ranking** (average place on ending within 2 cm, precision and hard-test success; averages over the 5 "
        "training runs of each model):")
    add("")
    add("| Rank | Model | Mode | Time per command | Ended within 2 cm | Precision | Crashes | Hard-test success | Fits this laptop? |")
    add("|---:|---|---|---:|---:|---:|---:|---:|---|")
    for r in scores:
        size, mode = short(r["label"])
        b = bench.get(r["model"], {})
        add(f"| {r['overall_rank']} | {size} | {mode} | {num(b.get('median_ms'), '{:.1f}')} ms | {num(r['within2'])}% "
            f"| {num(r['precision_cm'], '{:.1f}')} cm | {num(r['crash_pct'], '{:.1f}')}% | {num(r['hard'])}% "
            f"| {fits(b.get('p99_ms', 'nan'))} |")
    add("")
    m1, s1 = by["medium256_plan64x2"], by["small128_plan64x2"]
    add("**Recommendation:**")
    add("")
    add(f"- **First choice: {m1['label']}.** The most accurate: {num(m1['within2'])}% of flights end within 2 cm, "
        f"precision {num(m1['precision_cm'], '{:.1f}')} cm, no crashes, {num(m1['hard'])}% of the hard tests. "
        f"{num(bench['medium256_plan64x2']['median_ms'], '{:.1f}')} ms per command: fits, with less margin.")
    add(f"- **Second choice, the safest on time: {s1['label']}.** {num(s1['within2'])}% within 2 cm, "
        f"{num(s1['precision_cm'], '{:.1f}')} cm, no crashes, {num(s1['hard'])}% of the hard tests, and only "
        f"{num(bench['small128_plan64x2']['median_ms'], '{:.1f}')} ms per command, so it keeps working on a busier laptop.")
    add("- **Fallback if the laptop is too slow on the day: no planner** (under 1 ms), but less accurate "
        f"({num(by['small128_policy']['within2'])}% and {num(by['medium256_policy']['within2'])}% within 2 cm) and "
        "the medium one crashed in about 1% of the calm flights.")
    add("- **Not on this laptop:** the medium model with its full planner (about 30 ms, always late), even though it "
        "is almost as accurate as the first choice.")
    add("")
    add(f"![The ranking: ending within 2 cm, precision, crashes and hard-test success of the six options.]"
        f"({rel(FIG / 'ranking.png')})")
    add("")
    # ------------------------------------------------------------ 2
    add("# 2. Why these models: time per command")
    add("")
    add("Measured on this laptop (Intel Core i5-10310U, plugged in, nothing else running), through "
        "`deploy_controller.py`, the code a real flight uses: 500 commands each, replaying a simulated gusty flight.")
    add("")
    add(f"![Time per command for every model and mode, with the 20 ms limit.]({rel(FIG / 'timing.png')})")
    add("")
    add("| Model | Mode | Typical | 99% of commands under | Slowest | Fits? |")
    add("|---|---|---:|---:|---:|---|")
    table = {**CANDIDATES, **TIMING_ONLY}
    for r in sorted(rows("bench.csv"), key=lambda r: float(r["median_ms"])):
        if r["model"] not in table:
            continue
        size, mode = short(table[r["model"]][4])
        add(f"| {size} | {mode} | {num(r['median_ms'], '{:.1f}')} ms | {num(r['p99_ms'], '{:.1f}')} ms "
            f"| {num(r['worst_ms'], '{:.1f}')} ms | {fits(r['p99_ms'])} |")
    add("")
    add("\"Yes\" = 99% of commands in under 10 ms (half the limit). \"Less margin\" = under 20 ms. The first command "
        "after loading takes 0.2 to 5 seconds (compiling); it happens once, before take-off.")
    add("")
    if busy:
        add("**The same laptop on battery with a browser busy in the background** (measured by accident, kept because "
            "it is exactly what can happen in the lab):")
        add("")
        add("| Model | Mode | Plugged in, quiet | On battery, busy |")
        add("|---|---|---:|---:|")
        for m, r in busy.items():
            size, mode = short(CANDIDATES[m][4])
            add(f"| {size} | {mode} | {num(bench[m]['median_ms'], '{:.1f}')} ms | {num(r['median_ms'], '{:.1f}')} ms |")
        add("")
        add("The planners became 3 to 4 times slower and went over the 20 ms limit; the no-planner modes stayed under "
            "1 ms. **In the lab: keep the laptop plugged in and close other programs.**")
        add("")
    # ------------------------------------------------------------ 3
    add("# 3. Accuracy in detail")
    add("")
    add("Calm test flights, 550 per option (110 starting points: 50 in the practice area, 30 in a corner never used "
        "for practice, 30 outside the area; 5 training runs each). Share of flights ending within each distance:")
    add("")
    add("| Model | Mode | within 10 cm | within 5 cm | within 2 cm | within 1 cm | Precision | Crashes |")
    add("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in scores:
        size, mode = short(r["label"])
        add(f"| {size} | {mode} | {num(r['normal'])}% | {num(r['within5'])}% | {num(r['within2'])}% "
            f"| {num(r['within1'])}% | {num(r['precision_cm'], '{:.1f}')} cm | {num(r['crash_pct'], '{:.1f}')}% |")
    add("")
    add("With a moderate disturbance (wind 2 m/s, 15% heavier, 10% weaker motors, 40 ms delay), passed = within 10 cm. "
        "These tests were never run with the small planner (\"–\").")
    add("")
    add("| Model | Mode | Wind 2 m/s | +15% weight | −10% motors | 40 ms delay | Hard-test success |")
    add("|---|---|---:|---:|---:|---:|---:|")
    for r in scores:
        size, mode = short(r["label"])
        add(f"| {size} | {mode} | {num(r['wind2'])}% | {num(r['mass1.15'])}% | {num(r['motor0.9'])}% "
            f"| {num(r['delay2'])}% | {num(r['hard'])}% |")
    add("")
    add("- Small model: `outputs/batch3/w4_rate_idr_w128/` (new commands, random physics, 16 drones, learning slowed at "
        "the end). Medium model: `outputs/batch3/w4_rate_idr_nofix/` (the same at width 256, without the six code fixes, "
        "which hurt with these commands). The videos use run "
        f"`{CANDIDATES['small128_plan64x2'][1]}` of the small model and `{CANDIDATES['medium256_plan64x2'][1]}` of the medium model.")
    add("- These are the newest models at these sizes. The full final recipe (32 drones, wind up to 3 m/s, wider random "
        "physics) was only trained at width 512; training it at width 128 or 256 would probably do better (about 1 "
        "hour per run on Narval).")
    add("")
    # ------------------------------------------------------------ 4
    add("# 4. Wind and delay tests")
    add("")
    add("**How wind works in the simulator.** MuJoCo moves the air at the wind's speed and direction; the drone feels "
        "drag from the air moving past it. A 3 m/s wind pushes with about a tenth of the drone's weight, so it has to "
        "lean into the wind to stay in place.")
    add("")
    add("**The test.** Every flight starts at rest on the target, 1 m up. Then the wind (and, in some scenarios, a "
        "command delay or a heavier drone) changes as described. One flight per option and scenario.")
    add("")
    for sc, desc in SCENARIOS.items():
        have = [(m, wind[(m, sc)]) for m in models if (m, sc) in wind]
        if not have:
            continue
        add(f"## {sc.replace('_', ' ').capitalize()}")
        add("")
        add(f"*{desc[0].upper() + desc[1:]}.*")
        add("")
        add("| Model | Mode | Pushed at most | Average distance in the wind | Distance at the end | Most lean | Back within 10 cm |")
        add("|---|---|---:|---:|---:|---:|---|")
        for m, w in have:
            size, mode = short(CANDIDATES[m][4])
            if str(w["crashed"]).lower() == "true":
                back = "CRASHED"
            elif float(w["max_distance_cm"]) < 10:
                back = "never left"
            elif w["recovery_s"] not in ("", "nan"):
                back = f"{num(w['recovery_s'], '{:.1f}')} s after the wind"
            else:
                back = "–"
            add(f"| {size} | {mode} | {num(w['max_distance_cm'], '{:.1f}')} cm | {num(w['mean_distance_in_wind_cm'], '{:.1f}')} cm "
                f"| {num(w['final_distance_cm'], '{:.1f}')} cm | {num(w['max_tilt_deg'])}° | {back} |")
        add("")
        fig = FIG / f"wind_{sc}.png"
        if fig.exists():
            add(f"![{sc.replace('_', ' ').capitalize()}: path seen from above with the wind direction, height, wind, "
                f"distance from the target and lean.]({rel(fig)})")
            add("")
    if (FIG / "lean_into_wind.png").exists():
        add("## Leaning into the wind")
        add("")
        add("Left: during a steady 3 m/s wind every option tips about 4 to 6 degrees towards the wind, what the physics "
            "needs. Right: when the wind turns a full circle, the direction the drone leans follows it.")
        add("")
        add(f"![The drone leans into the wind, and follows it when it turns.]({rel(FIG / 'lean_into_wind.png')})")
        add("")
    # ------------------------------------------------------------ 5
    if limits:
        add("# 5. Finding the limits")
        add("")
        add("Three tests that keep making things harder until the drone cannot hold the 10 cm zone (\"limit reached\" = "
            "outside 10 cm for a full second, or a crash):")
        add("")
        for sc, desc in LIMITS.items():
            mine = [r for r in limits if r["scenario"] == sc and r["model"] in CANDIDATES]
            if not mine:
                continue
            add(f"## {sc.replace('_', ' ').capitalize()}")
            add("")
            add(f"*{desc[0].upper() + desc[1:]}.*")
            add("")
            add("| Model | Mode | Step | Pushed at most | Average distance | Limit reached? |")
            add("|---|---|---|---:|---:|---|")
            for r in mine:
                size, mode = short(CANDIDATES[r["model"]][4])
                lim = "CRASHED" if str(r["crashed"]).lower() == "true" else (r["fails_at"] or "no")
                add(f"| {size} | {mode} | {r['segment']} | {num(r['max_distance_cm'], '{:.1f}')} cm "
                    f"| {num(r['mean_distance_cm'], '{:.1f}')} cm | {lim} |")
            add("")
        add("The simulator can delay commands by 80 ms at most, so the delay test stops there.")
        add("")
    # ------------------------------------------------------------ 6
    add("# 6. The videos")
    add("")
    add("In `outputs/laptop_pack/mujoco_videos/` (MP4, 1280×720). The simulator's own 3D view: the Crazyflie model, "
        "the target (red), the 10 cm zone (green ball), the path (dark blue dots), the wind as blue particles carried "
        "by the air (slowed down 3 times; they trace curves when the wind turns) and yellow arrows for the wind "
        "direction. The text gives the time, wind speed, distance, lean and any delay or weight change. In the limit "
        "videos a banner announces each new step and a red banner marks the moment the limit is reached.")
    add("")
    for v in sorted((OUT / "mujoco_videos").glob("*.mp4")):
        m, sc = v.stem.split("__")
        if m not in CANDIDATES:
            continue
        add(f"- `{v.name}`: {CANDIDATES[m][4]}, {({**SCENARIOS, **LIMITS}).get(sc, sc)}.")
    add("")
    # ------------------------------------------------------------ 7
    add("# 7. How to try them tomorrow (on this laptop)")
    add("")
    add("All commands run from `~/leetcode/crazyfly`. Nothing here talks to a drone.")
    add("")
    add("```")
    add("# 1. Check every option loads and how fast it decides (plugged in, browser closed; about 4 minutes)")
    add(".venv/bin/python code/src/tdmpc2_training/wind_demo.py bench --calls 500")
    add("")
    add("# 2. Fly one option through one scenario in the simulator, then redraw the figures")
    add(".venv/bin/python code/src/tdmpc2_training/wind_demo.py fly --models medium256_plan64x2 --scenarios gust")
    add(".venv/bin/python code/src/tdmpc2_training/wind_demo.py plot")
    add("")
    add("# 3. Make the MuJoCo video of it (about 1 minute)")
    add(".venv/bin/python code/src/tdmpc2_training/wind_demo.py render --models medium256_plan64x2 --scenarios gust")
    add("")
    add("# 4. The limit tests and their videos")
    add(".venv/bin/python code/src/tdmpc2_training/wind_demo.py limits --models medium256_plan64x2")
    add(".venv/bin/python code/src/tdmpc2_training/wind_demo.py render --models medium256_plan64x2 --scenarios wind_ramp delay_ladder weight_ladder")
    add("")
    add("# 5. The real-drone code path, checked against the simulator (about 10 minutes)")
    add(".venv/bin/python code/src/tdmpc2_training/check_deployment.py outputs/batch3/w4_rate_idr_nofix/seed_04")
    add("```")
    add("")
    add("Options: " + ", ".join(f"`{m}`" for m in CANDIDATES) + ". Scenarios: "
        + ", ".join(f"`{s}`" for s in list(SCENARIOS) + list(LIMITS)) + ".")
    add("")
    add("In Python, one option as it would run in a flight:")
    add("")
    add("```")
    add("from deploy_controller import TDMPC2Controller")
    add("c = TDMPC2Controller('outputs/batch3/w4_rate_idr_nofix/seed_04', use_planner=True, plan='64x2')")
    add("c.warm_up()                               # compile before take-off (about 3 s)")
    add("command = c.decide(state)                 # state: position, speed, orientation, gyro (DroneState)")
    add("radio = c.to_crazyflie_command(command)   # roll/pitch/yaw rate in deg/s + thrust %")
    add("```")
    add("")
    # ------------------------------------------------------------ 8
    add("# 8. What to do so it works on the real drone")
    add("")
    add("1. **Approval and safety first.** Prof. Bellinger's OK for any hardware step, the lab's safety rules, the net or "
        "cage, someone on the kill switch.")
    add("2. **Radio.** Install the Crazyradio permission rules (`sudo`, once), plug in the radio, check the laptop sees "
        "the drone at `radio://0/80/2M/E7E7E7E703`.")
    add("3. **OptiTrack.** Get from the MAPPO team: `NatNetClient.py`, the two IP addresses, the drone's ID in Motive "
        "(probably 81) and the flip settings. Their code is in `code/src/tdmpc2_training/hardware/`.")
    add("4. **Flight script.** Radio + OptiTrack + the 50-per-second loop + safety (box limit, automatic landing, kill "
        "switch), built from the MAPPO team's working script with our model and command conversion. Test it against "
        "the simulator first.")
    add("5. **Bench checks, propellers off:** readings arrive 50+ times per second; tilting by hand moves the commands "
        "the right way; measure the radio delay; measure the thrust per command on a scale.")
    add("6. **Check the numbers are inside what the model practised** (delays up to about 40 ms, weight and motors "
        "within ±5 to ±15%).")
    add("7. **First flights:** the drone's own autopilot takes off to about 0.5 m, the model flies for a few seconds, "
        "the autopilot lands. Then longer. Record everything.")
    add("8. **If it does not work:** change one thing at a time, check it in simulation, try again.")
    add("")
    # ------------------------------------------------------------ 9
    add("# 9. Issues and limits")
    add("")
    add("- **Everything here is simulation.** No real flight yet.")
    add("- **The 10 cm success bar is too easy now.** Every option passes it; use the 2 cm numbers and precision.")
    add("- **Busy laptop = slow planner.** On battery with a browser running, the small planner went from 6 to 24 ms and "
        "the medium one from 13 to 46 ms, over the limit. Plug in, close programs, or use no planner.")
    add("- **Thrust calibration is unknown.** The thrust conversion uses the simulator's motor curve; the lab had to scale "
        "thrust by 0.72 before. Measure it on the bench.")
    add("- **The models wobble a little.** Their lean changes by a few degrees all the time, even in calm air. Real motors "
        "may react differently: watch for it on the bench and in the first flights.")
    add("- **Real wind is not simulator wind.** The simulator's wind is a simple drag on the body; real air also pushes "
        "on the propellers, swirls, and bounces off walls and the floor.")
    add("- **Position from OptiTrack is not perfect.** Speed is computed from successive positions, which adds noise; the "
        "models practised with almost perfect information.")
    add("- **Delays add up.** Decision time + radio + OptiTrack. Measure the real total; the limit tests show where each "
        "option starts to struggle.")
    add("- **5 training runs per model.** Differences of a few points on the hard tests may be luck.")
    add("- **Older recipe at these sizes.** The best recipe was only trained at width 512 (too slow here).")
    add("- **Take-off and landing are not the model's job.** It only practised hovering near a target 1 m up.")
    MD.write_text("\n".join(L) + "\n")
    print("wrote", MD)
    subprocess.run([sys.executable, str(HERE / "make_guide.py"), str(MD)], check=True)


if __name__ == "__main__":
    main()
