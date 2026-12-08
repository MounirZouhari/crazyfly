"""Delay from command to response, by cross-correlation, for real and simulated flight logs.
For each log: hover-phase rows; corr(cmd[t], resp[t+k]) for k = 0..12 on first differences
(removes slow trends). Peak k = delay in 20 ms steps. Rotation: roll_dps->gx, pitch_dps->gy.
Thrust: pct -> vertical acceleration (diff of vz)."""
import sys, glob
import numpy as np, pandas as pd

def peak(cmd, resp, kmax=12):
    c = np.diff(cmd); r = np.diff(resp)
    out = []
    for k in range(kmax + 1):
        a, b = c[:len(c) - k], r[k:]
        if a.std() < 1e-9 or b.std() < 1e-9:
            out.append(np.nan); continue
        out.append(np.corrcoef(a, b)[0, 1])
    out = np.array(out)
    return int(np.nanargmax(out)), out

def analyse(path):
    d = pd.read_csv(path)
    h = d[d.phase == "hover"]
    if len(h) < 150:
        return None
    rx, _ = peak(h.roll_dps.values, h.gx.values)
    ry, _ = peak(h.pitch_dps.values, h.gy.values)
    acc = np.gradient(h.vz.values) / 0.02
    rt, curve = peak(h.pct.values, acc)
    # thrust raw cross-corr without differencing too (acc is already a derivative)
    p = h.pct.values - h.pct.values.mean(); a = acc - acc.mean()
    raw = [np.corrcoef(p[:len(p)-k], a[k:])[0, 1] for k in range(13)]
    return rx, ry, rt, int(np.nanargmax(raw)), len(h)

if __name__ == "__main__":
    rows = []
    for line in sys.argv[1:]:
        for path in sorted(glob.glob(line)):
            r = analyse(path)
            if r:
                rows.append((path.split("/")[-1][:40], *r))
    for r in rows:
        print(f"{r[0]:42s} roll {r[1]:2d}  pitch {r[2]:2d}  thrust(diff) {r[3]:2d}  thrust(raw) {r[4]:2d}  n={r[5]}")
