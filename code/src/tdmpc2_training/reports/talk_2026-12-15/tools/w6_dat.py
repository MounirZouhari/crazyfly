import csv, glob, collections, os, statistics as st
root = r"C:\Users\Mounir\AppData\Local\Temp\claude\0a137e1365aa9152\5e1afedc-b71b-4454-b6f1-3b3996331c3e\scratchpad\data_b3\outputs\batch3\w6_combo_nofix"
out = r"C:\Users\Mounir\AppData\Local\Temp\claude\0a137e1365aa9152\5e1afedc-b71b-4454-b6f1-3b3996331c3e\scratchpad\tex"
B = 25000
seeds = []
for f in sorted(glob.glob(os.path.join(root, "seed_*", "learning_curve.csv"))):
    per = collections.defaultdict(list)
    for r in csv.DictReader(open(f)):
        per[round(int(r["env_steps"]) / B) * B].append(float(r["return"]))
    seeds.append({k: sum(v) / len(v) for k, v in per.items()})
keys = [0] + sorted(set().union(*seeds))
mean, lo, hi = [], [], []
for k in keys:
    vals = [d[k] for d in seeds if k in d] or [-1.0]
    mean.append((k / 1e6, sum(vals) / len(vals))); lo.append((k / 1e6, min(vals))); hi.append((k / 1e6, max(vals)))
mean[0] = (0.0, -1.0); lo[0] = (0.0, -1.0); hi[0] = (0.0, -1.0)
with open(os.path.join(out, "lc_mean.dat"), "w") as f:
    f.writelines(f"{x:.4f} {y:.3f}\n" for x, y in mean)
with open(os.path.join(out, "lc_band.dat"), "w") as f:
    f.writelines(f"{x:.4f} {y:.3f}\n" for x, y in lo + hi[::-1])
rows = collections.defaultdict(list)
for f in glob.glob(os.path.join(root, "seed_*", "snapshot_evaluation", "reward_per_step.csv")):
    for x in csv.DictReader(open(f)):
        if x["test_set"] == "validation":
            rows[(int(x["checkpoint_step"]), int(x["step"]))].append(float(x["reward_mean"]))
for ck in (100000, 300000, 1000000):
    sts = sorted(s for (c, s) in rows if c == ck)
    with open(os.path.join(out, f"ck{ck//1000}k.dat"), "w") as f:
        f.writelines(f"{s*0.02:.3f} {st.mean(rows[(ck, s)]):.5f}\n" for s in sts if s % 2 == 0)
print("ok", len(keys), "points; seeds", len(seeds))
