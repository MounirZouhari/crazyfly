import csv, glob, math, os, json
FL = r"\\wsl.localhost\Ubuntu\home\mounirzouhari\Projects\multi-agentCrazyflieLift\outputs\flights"
OUT = r"C:\Users\Mounir\AppData\Local\Temp\claude\0a137e1365aa9152\5e1afedc-b71b-4454-b6f1-3b3996331c3e\scratchpad\tex"
def fl(r, k):
    try: return float(r[k])
    except (KeyError, ValueError): return float("nan")
def corr(a, b):
    n = len(a); ma = sum(a)/n; mb = sum(b)/n
    sa = math.sqrt(sum((x-ma)**2 for x in a)); sb = math.sqrt(sum((y-mb)**2 for y in b))
    return float("nan") if sa < 1e-12 or sb < 1e-12 else sum((x-ma)*(y-mb) for x, y in zip(a, b))/(sa*sb)
def curve(rows):
    h = [r for r in rows if r["phase"] == "hover"]
    if len(h) < 150: return None
    out = []
    for k in range(13):
        vals = []
        for c, g in (("roll_dps", "gx"), ("pitch_dps", "gy")):
            cmd = [fl(r, c) for r in h]; gy = [fl(r, g) for r in h]
            dc = [cmd[i+1]-cmd[i] for i in range(len(cmd)-1)]; dg = [gy[i+1]-gy[i] for i in range(len(gy)-1)]
            v = corr(dc[:len(dc)-k], dg[k:])
            if not math.isnan(v): vals.append(v)
        out.append(sum(vals)/len(vals) if vals else float("nan"))
    return out
groups = {"real": [], "sim": [], "simlag": []}
for f in sorted(glob.glob(os.path.join(FL, "20261207_*_averaged.csv"))):
    base = os.path.basename(f)
    if "_no_planner_" in base or "_full_planner_" in base: continue
    stamp = base[:15]
    s = {}
    for sf in glob.glob(os.path.join(FL, stamp + "_*settings.json")):
        s = json.load(open(sf))
    if "_flight_" in base: g = "real"
    elif "_sim_" in base: g = "simlag" if (s.get("sim_lag") or 0) > 0 else "sim"
    else: continue
    try: c = curve(list(csv.DictReader(open(f))))
    except Exception: c = None
    if c and not any(math.isnan(x) for x in c): groups[g].append(c)
for g, cs in groups.items():
    avg = [sum(c[k] for c in cs)/len(cs) for k in range(13)]
    with open(os.path.join(OUT, f"xc_{g}.dat"), "w") as fo:
        fo.writelines(f"{20*k} {avg[k]:.4f}\n" for k in range(13))
    print(g, len(cs), "logs, peak", 20*max(range(13), key=lambda k: avg[k]), "ms, values", [round(v, 2) for v in avg])
