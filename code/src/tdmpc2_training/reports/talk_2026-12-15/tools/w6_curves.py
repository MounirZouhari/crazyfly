import csv, glob, collections, os, statistics as st
root = r"C:\Users\Mounir\AppData\Local\Temp\claude\0a137e1365aa9152\5e1afedc-b71b-4454-b6f1-3b3996331c3e\scratchpad\data_b3\outputs\batch3\w6_combo_nofix"
# 1. learning curve: mean return per check flight, per checkpoint, mean over seeds (bucket 25k)
B = 25000
seeds = []
for f in sorted(glob.glob(os.path.join(root, "seed_*", "learning_curve.csv"))):
    per = collections.defaultdict(list)
    for r in csv.DictReader(open(f)):
        per[round(int(r["env_steps"]) / B) * B].append(float(r["return"]))
    seeds.append({k: sum(v) / len(v) for k, v in per.items()})
keys = sorted(set().union(*seeds))
print("seeds", len(seeds))
pts, lo, hi = [], [], []
for k in keys:
    vals = [d[k] for d in seeds if k in d]
    m = sum(vals) / len(vals)
    pts.append(f"({k/1e6:.3f},{m:.2f})")
    lo.append(f"({k/1e6:.3f},{min(vals):.2f})"); hi.append(f"({k/1e6:.3f},{max(vals):.2f})")
print("MEAN", " ".join(pts))
print("MIN", " ".join(lo))
print("MAX", " ".join(hi))
# 2. reward per step inside one flight, validation set, by checkpoint
rows = collections.defaultdict(list)
cks = set()
for f in glob.glob(os.path.join(root, "seed_*", "snapshot_evaluation", "reward_per_step.csv")):
    for x in csv.DictReader(open(f)):
        if x["test_set"] == "validation":
            rows[(int(x["checkpoint_step"]), int(x["step"]))].append(float(x["reward_mean"]))
            cks.add(int(x["checkpoint_step"]))
print("checkpoints", sorted(cks))
for ck in (100000, 300000, 1000000):
    sts = sorted(s for (c, s) in rows if c == ck)
    sel = [s for s in sts if s % 5 == 0 or s < 60]
    print(f"CK{ck}", " ".join(f"({s*0.02:.2f},{st.mean(rows[(ck, s)]):.4f})" for s in sel))
