
import json, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

BASE = Path(__file__).parent
MODELS = BASE / "models"
PARQUET = BASE / "data" / "cicids2017_v2.parquet"
SRC = BASE / "deploy_src"
OUT = BASE / "deploy"

if OUT.exists():
    shutil.rmtree(OUT)
(OUT / "models").mkdir(parents=True)
(OUT / "data").mkdir(parents=True)

WIN_CAP = 1000
ATK_POOL = 300

feature_cols = pd.read_csv(MODELS / "feature_columns_v2.csv").iloc[:, 0].tolist()
keep = feature_cols + ["Source IP", "Source Port", "Destination IP",
                       "Destination Port", "Label"]

print("loading parquet ...")
te = pd.read_parquet(PARQUET)
te = te[te["split"] == "test"].reset_index(drop=True)

groups = {k: g for k, g in te.groupby(["day_order", "window"])}
cat, seen, win_frames = [], set(), []

def add(key, label):
    if key in seen or key not in groups:
        return
    seen.add(key)
    g = groups[key].head(WIN_CAP).copy()
    wid = len(cat)
    g["wid"] = wid
    win_frames.append(g[keep + ["wid"]])
    cat.append({"id": wid, "label": label,
                "flows": int(len(g)),
                "attacks": int((g["Label"] != "BENIGN").sum())})

for cls in sorted(te["Label"].unique()):
    if cls == "BENIGN":
        continue
    sub = te[te["Label"] == cls]
    if len(sub):
        add(sub.groupby(["day_order", "window"]).size().idxmax(), cls)

benign_share = {k: (g["Label"] == "BENIGN").mean() for k, g in groups.items() if len(g) > 200}
for key in sorted(benign_share, key=benign_share.get, reverse=True)[:2]:
    add(key, "Normal traffic")

pd.concat(win_frames).to_parquet(OUT / "data" / "windows.parquet", index=False)

atk_types = sorted([c for c in te["Label"].unique() if c != "BENIGN"])
atk_frames = []
for cls in atk_types:
    sub = te[te["Label"] == cls]
    s = sub.sample(min(ATK_POOL, len(sub)), random_state=1).copy()
    s["atk"] = cls
    atk_frames.append(s[keep + ["atk"]])
pd.concat(atk_frames).to_parquet(OUT / "data" / "attacks.parquet", index=False)

ben = te[te["Label"] == "BENIGN"]
baseline = {
    "dur": float(ben["Flow Duration"].median()),
    "pps": float(ben["Flow Packets/s"].replace([np.inf, -np.inf], np.nan).dropna().median()),
    "psz": float(ben["Max Packet Length"].median()),
}
json.dump({"catalogue": cat, "attack_types": atk_types, "baseline": baseline},
          open(OUT / "data" / "meta.json", "w"), indent=2)

print("copying compact Random Forest ...")
shutil.copy(MODELS / "rf_multiclass_compact.joblib", OUT / "models" / "rf_multiclass.joblib")
shutil.copy(MODELS / "feature_columns_v2.csv", OUT / "models" / "feature_columns_v2.csv")
shutil.copy(MODELS / "label_mapping.csv", OUT / "models" / "label_mapping.csv")

shutil.copytree(BASE / "templates", OUT / "templates")
shutil.copytree(BASE / "static", OUT / "static")
for f in ["app.py", "predictor.py", "requirements.txt", "README.md"]:
    shutil.copy(SRC / f, OUT / f)

print("\ndone — deploy/ is ready to upload.")
print("model:  ", (OUT/'models'/'rf_multiclass.joblib').stat().st_size//1024, "KB")
print("windows:", (OUT/'data'/'windows.parquet').stat().st_size//1024, "KB")
print("attacks:", (OUT/'data'/'attacks.parquet').stat().st_size//1024, "KB")