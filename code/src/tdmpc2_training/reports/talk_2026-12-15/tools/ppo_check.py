import csv, glob, statistics as st
base = r"\\wsl.localhost\Ubuntu\home\mounirzouhari\Projects\multi-agentCrazyflieLift\results\tdmpc2_batch1"
def load(p):
    rows = []
    for f in glob.glob(base + "\\" + p):
        rows += list(csv.DictReader(open(f)))
    return rows
for name, p in [("PPO 11 seeds", r"ppo_fixed_start\seed_*\evaluation\summary.csv"),
                ("TD-MPC2 1M 3 seeds", r"batch1_standard_1M\seed_*\evaluation\summary.csv"),
                ("lab PPO checkpoint", r"ppo_existing_checkpoint\evaluation\summary.csv")]:
    r = load(p)
    if r and "checkpoint_step" in r[0]:
        last = max(int(x["checkpoint_step"]) for x in r)
        r = [x for x in r if int(x["checkpoint_step"]) == last]
    for g in ("home", "other"):
        rr = [x for x in r if (x["start"] == "home") == (g == "home")]
        if not rr:
            continue
        cr = sum(x["crashed"] == "True" for x in rr)
        le = [float(x["late_error_m"]) for x in rr]
        ok = [float(x["late_error_m"]) for x in rr if x["crashed"] == "False"]
        print(f"{name:22s} {g:5s} n={len(rr):3d} crashed={cr:3d} median_all={100*st.median(le):6.1f}cm "
              f"median_ok={100*st.median(ok) if ok else -1:6.1f}cm mean_all={100*st.mean(le):6.1f}cm")
