"""DMC benchmark of the vendored TD-MPC2 vs the published TD-MPC2 results.

From the repository root, after pulling outputs/batch3/dmc_bench (pull_b3.sh) and
downloading the official CSVs into outputs/batch3/dmc_bench/official/ from
https://raw.githubusercontent.com/nicklashansen/tdmpc2/main/results/tdmpc2/<task>.csv:

    .venv/bin/python code/src/tdmpc2_training/analyze_dmc_bench.py

Ours = training-episode return (with exploration noise) over the 25k steps before each
point, per seed; official = evaluation return, mean over seeds. Both use action repeat 2.
Includes a minimal TensorBoard event reader (TFRecord + protobuf wire format), so no
tensorflow/tensorboard install is needed.
"""
import struct, sys, glob, numpy as np

def varint(b, i):
    r = s = 0
    while True:
        c = b[i]; i += 1; r |= (c & 0x7f) << s; s += 7
        if c < 0x80: return r, i

def fields(b):
    i, out = 0, []
    while i < len(b):
        key, i = varint(b, i); f, w = key >> 3, key & 7
        if w == 0: v, i = varint(b, i)
        elif w == 1: v = b[i:i+8]; i += 8
        elif w == 5: v = b[i:i+4]; i += 4
        elif w == 2: n, i = varint(b, i); v = b[i:i+n]; i += n
        else: raise ValueError(w)
        out.append((f, w, v))
    return out

def tensor_value(b):
    dtype, content, fl, db = None, None, [], []
    for f, w, v in fields(b):
        if f == 1: dtype = v
        elif f == 4: content = v
        elif f == 5: fl += list(struct.unpack(f"<{len(v)//4}f", v)) if w == 2 else [struct.unpack("<f", v)[0]]
        elif f == 6: db += list(struct.unpack(f"<{len(v)//8}d", v)) if w == 2 else [struct.unpack("<d", v)[0]]
    if fl: return fl[0]
    if db: return db[0]
    if content is not None:
        if dtype == 1: return np.frombuffer(content, "<f4")[0]
        if dtype == 2: return np.frombuffer(content, "<f8")[0]
    return None

def read(path):
    data = open(path, "rb").read(); i = 0; rows = []
    while i + 12 <= len(data):
        n = struct.unpack("<Q", data[i:i+8])[0]; rec = data[i+12:i+12+n]; i += 12 + n + 4
        step = 0; vals = {}
        for f, w, v in fields(rec):
            if f == 2: step = v
            elif f == 5:
                for f2, w2, v2 in fields(v):
                    if f2 != 1: continue
                    tag, val = None, None
                    for f3, w3, v3 in fields(v2):
                        if f3 == 1: tag = v3.decode()
                        elif f3 == 2: val = struct.unpack("<f", v3)[0]
                        elif f3 == 8: val = tensor_value(v3)
                    if tag is not None and val is not None: vals[tag] = float(val)
        for t, v in vals.items(): rows.append((step, t, v))
    return rows


def main():
    import pandas as pd
    root = "outputs/batch3/dmc_bench"
    steps = [100_000, 200_000, 300_000, 400_000, 500_000]
    for task in ["walker-walk", "cheetah-run"]:
        off = pd.read_csv(f"{root}/official/{task}.csv")
        print(f"\n{task}: step, official (mean of {off.seed.nunique()} seeds), unfixed seeds, fixed seeds")
        ours = {}
        for v in ["unfixed", "fixed"]:
            ours[v] = []
            for run in sorted(glob.glob(f"{root}/{v}/{task}/seed_*")):
                rows = [r for p in glob.glob(f"{run}/tensorboard/*") for r in read(p) if r[1] == "episode/return"]
                ours[v].append(pd.DataFrame(rows, columns=["step", "tag", "ret"]))
        for st in steps:
            cells = [" / ".join(f"{d[(d.step > st - 25_000) & (d.step <= st)].ret.mean():5.0f}" for d in ours[v])
                     for v in ["unfixed", "fixed"]]
            print(f"{st:>7}  {off[off.step == st].reward.mean():6.0f}   {cells[0]:>14}   {cells[1]:>14}")


if __name__ == "__main__":
    main()
