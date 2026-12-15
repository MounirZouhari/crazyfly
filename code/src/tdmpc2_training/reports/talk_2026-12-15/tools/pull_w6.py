import zipfile, os
outer = r"C:\Users\Mounir\Downloads\OneDrive_1_2026-12-14.zip"
dest = r"C:\Users\Mounir\AppData\Local\Temp\claude\0a137e1365aa9152\5e1afedc-b71b-4454-b6f1-3b3996331c3e\scratchpad\data_b3"
with zipfile.ZipFile(outer) as zo:
    with zo.open("crazyfly_backup_2026-12-14/2_outputs_batch3.zip") as f:
        zi = zipfile.ZipFile(f)
        names = [n for n in zi.namelist() if "/w6_combo_nofix/" in n and
                 (n.endswith("learning_curve.csv") or n.endswith("snapshot_evaluation/reward_per_step.csv")
                  or n.endswith(".hydra/config.yaml") or n.endswith(".hydra/overrides.yaml"))]
        print(len(names), "files", flush=True)
        for n in names:
            out = os.path.join(dest, n.replace("/", os.sep))
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with zi.open(n) as src, open(out, "wb") as dst:
                dst.write(src.read())
print("done")
