import zipfile, os, sys, io
outer = r"C:\Users\Mounir\Downloads\OneDrive_1_2026-12-14.zip"
dest = r"C:\Users\Mounir\AppData\Local\Temp\claude\0a137e1365aa9152\5e1afedc-b71b-4454-b6f1-3b3996331c3e\scratchpad\data_b3"
os.makedirs(dest, exist_ok=True)
want = ("w3_w256_dr_fix/", "w3_w256_dr_fix_decay/")
with zipfile.ZipFile(outer) as zo:
    info = zo.getinfo("crazyfly_backup_2026-12-14/2_outputs_batch3.zip")
    print("inner compress_type", info.compress_type, "size", info.file_size, flush=True)
    with zo.open(info) as f:
        zi = zipfile.ZipFile(f)
        names = [n for n in zi.namelist() if any(w in n for w in want) and n.endswith("learning_curve.csv")]
        print(len(names), "files", flush=True)
        for n in names:
            out = os.path.join(dest, n.replace("/", os.sep))
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with zi.open(n) as src, open(out, "wb") as dst:
                dst.write(src.read())
            print(n, flush=True)
print("done")
