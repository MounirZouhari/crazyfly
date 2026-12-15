import csv, glob, math, os
FL = r"\\wsl.localhost\Ubuntu\home\mounirzouhari\Projects\multi-agentCrazyflieLift\outputs\flights"
OUT = r"C:\Users\Mounir\AppData\Local\Temp\claude\0a137e1365aa9152\5e1afedc-b71b-4454-b6f1-3b3996331c3e\scratchpad\tex"

def load(pattern):
    f = sorted(glob.glob(os.path.join(FL, pattern)))[0]
    return list(csv.DictReader(open(f))), os.path.basename(f)

def fl(r, k):
    try:
        return float(r[k])
    except (KeyError, ValueError):
        return float("nan")

# 1. old vs delay4 hover, same settings (8 Dec)
for stamp, name in (("20261208_204227", "old"), ("20261208_204507", "d4")):
    rows, fn = load(f"{stamp}_flight_*_averaged.csv")
    h = [r for r in rows if r["phase"] == "hover"]
    zmax = max(fl(r, "target_z") for r in h)
    h = [r for r in h if fl(r, "target_z") >= zmax - 0.001]
    t0 = fl(h[0], "t")
    with open(os.path.join(OUT, f"hv_{name}.dat"), "w") as f:
        f.writelines(f"{fl(r,'t')-t0:.3f} {100*(fl(r,'z')-fl(r,'target_z')):.2f}\n" for r in h)
    with open(os.path.join(OUT, f"pct_{name}.dat"), "w") as f:
        f.writelines(f"{fl(r,'t')-t0:.3f} {fl(r,'pct'):.2f}\n" for r in h)
    errs = sorted(fl(r, "err_m") for r in h)
    pct = [fl(r, "pct") for r in h]
    print(name, fn, "rows", len(h), "dur %.1f s" % (fl(h[-1], "t") - t0), "median err %.1f cm" % (100 * errs[len(errs)//2]),
          "pct min/max %.1f/%.1f" % (min(pct), max(pct)))

# 2. delay: correlation of command changes with gyro changes k steps later
def corr(a, b):
    n = len(a); ma = sum(a)/n; mb = sum(b)/n
    sa = math.sqrt(sum((x-ma)**2 for x in a)); sb = math.sqrt(sum((y-mb)**2 for y in b))
    if sa < 1e-12 or sb < 1e-12: return float("nan")
    return sum((x-ma)*(y-mb) for x, y in zip(a, b)) / (sa*sb)

def curve(rows):
    h = [r for r in rows if r["phase"] == "hover"]
    if len(h) < 150: return None
    out = []
    for k in range(13):
        vals = []
        for c, g in (("roll_dps", "gx"), ("pitch_dps", "gy")):
            cmd = [fl(r, c) for r in h]; gy = [fl(r, g) for r in h]
            dc = [cmd[i+1]-cmd[i] for i in range(len(cmd)-1)]; dg = [gy[i+1]-gy[i] for i in range(len(gy)-1)]
            a, b = dc[:len(dc)-k], dg[k:]
            v = corr(a, b)
            if not math.isnan(v): vals.append(v)
        out.append(sum(vals)/len(vals) if vals else float("nan"))
    return out

for kind in ("flight", "sim"):
    curves = []
    for f in sorted(glob.glob(os.path.join(FL, f"20261207_*_{kind}_*_averaged.csv"))):
        try:
            c = curve(list(csv.DictReader(open(f))))
        except Exception as e:
            c = None
        if c and not any(math.isnan(x) for x in c):
            curves.append(c)
            print(kind, os.path.basename(f)[:40], "peak k =", max(range(13), key=lambda k: c[k]))
    avg = [sum(c[k] for c in curves)/len(curves) for k in range(13)]
    with open(os.path.join(OUT, f"xc_{kind}.dat"), "w") as fo:
        fo.writelines(f"{20*k} {avg[k]:.4f}\n" for k in range(13))
    print(kind, len(curves), "logs; avg peak at", 20*max(range(13), key=lambda k: avg[k]), "ms")

# 3. jump 0.5 m and back (8 Dec 21:35)
rows, fn = load("20261208_213556_flight_*_averaged.csv")
p = [r for r in rows if r["phase"] in ("hover", "path", "return", "land")]
t0 = min(fl(r, "t") for r in rows if r["phase"] == "path")
x0 = fl(p[0], "target_x")
p = [r for r in p if -1.0 <= fl(r, "t") - t0 <= 9.0]
with open(os.path.join(OUT, "jump_tgt.dat"), "w") as f:
    f.writelines(f"{fl(r,'t')-t0:.3f} {fl(r,'target_x')-x0:.4f}\n" for r in p)
with open(os.path.join(OUT, "jump_x.dat"), "w") as f:
    f.writelines(f"{fl(r,'t')-t0:.3f} {fl(r,'x')-x0:.4f}\n" for r in p)
with open(os.path.join(OUT, "jump_v.dat"), "w") as f:
    f.writelines(f"{fl(r,'t')-t0:.3f} {math.hypot(fl(r,'vx'), fl(r,'vy')):.4f}\n" for r in p)
print("jump", fn, "rows", len(p), "max x %.3f" % max(fl(r, 'x') - x0 for r in p), "max v %.2f" % max(math.hypot(fl(r,'vx'), fl(r,'vy')) for r in p))
