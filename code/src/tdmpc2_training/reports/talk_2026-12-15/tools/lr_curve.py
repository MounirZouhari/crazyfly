import csv, glob, collections, os
root = r"C:\Users\Mounir\AppData\Local\Temp\claude\0a137e1365aa9152\5e1afedc-b71b-4454-b6f1-3b3996331c3e\scratchpad\data_b3\outputs\batch3"
B = 25000
for arm in ("w3_w256_dr_fix", "w3_w256_dr_fix_decay"):
    seeds = []
    for f in sorted(glob.glob(os.path.join(root, arm, "seed_*", "learning_curve.csv"))):
        per = collections.defaultdict(lambda: [0, 0])
        for r in csv.DictReader(open(f)):
            s = round(int(r["env_steps"]) / B) * B
            per[s][0] += (r["crashed"] == "False" and float(r["late_error_m"]) < 0.10)
            per[s][1] += 1
        seeds.append({k: 100 * a / b for k, (a, b) in per.items()})
    keys = sorted(set().union(*seeds))
    mean = [sum(d[k] for d in seeds if k in d) / sum(1 for d in seeds if k in d) for k in keys]
    sm = [(mean[max(i - 1, 0)] + mean[i] + mean[min(i + 1, len(mean) - 1)]) / 3 for i in range(len(mean))]
    print(arm, len(seeds), "seeds")
    print(" ".join(f"({k/1e6:.3f},{v:.1f})" for k, v in zip(keys, sm)))
    print("last 4 raw:", [round(x, 1) for x in mean[-4:]], "at 0.5M:", [round(m, 1) for k, m in zip(keys, mean) if abs(k - 500000) < 1])
