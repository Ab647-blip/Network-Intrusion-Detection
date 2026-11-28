
import time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from tqdm.auto import tqdm
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

BASE = Path(__file__).parent
MODELS = BASE / "models"
PARQUET = BASE / "data" / "cicids2017_v2.parquet"
SEED = 42

feature_cols = pd.read_csv(MODELS / "feature_columns_v2.csv").iloc[:, 0].tolist()

print("loading data ...")
df = pd.read_parquet(PARQUET)
tr = df[df["split"] == "train"]
te = df[df["split"] == "test"]

def matrix(d):
    X = d[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return X.values.astype(np.float32)

Xtr, ytr = matrix(tr), tr["label_multi"].values
Xte, yte = matrix(te), te["label_multi"].values
print(f"train {Xtr.shape}  test {Xte.shape}")

# compact: fewer, shallower trees
N_TREES, CHUNK, MAX_DEPTH = 40, 5, 18
rf = RandomForestClassifier(n_estimators=0, warm_start=True, max_depth=MAX_DEPTH,
    class_weight="balanced", n_jobs=-1, random_state=SEED)

t0 = time.time()
for _ in tqdm(range(N_TREES // CHUNK), desc="training compact RF", unit="x5 trees"):
    rf.n_estimators += CHUNK
    rf.fit(Xtr, ytr)
print(f"trained {N_TREES} trees (max_depth {MAX_DEPTH}) in {time.time()-t0:.0f}s")

f1 = f1_score(yte, rf.predict(Xte), average="macro", zero_division=0)
print(f"\ncompact macro F1 : {f1:.4f}")
print(f"full model (ref) : 0.7733")

out = MODELS / "rf_multiclass_compact.joblib"
joblib.dump(rf, out, compress=3)
print(f"\nsaved: {out.name}   size: {out.stat().st_size/1024/1024:.1f} MB")