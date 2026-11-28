from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import torch
from torch_geometric.data import Data

from models_def import EGraphSAGE

MODELS = Path(__file__).parent / "models"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ID_COLS = ["Source IP", "Source Port", "Destination IP",
           "Destination Port", "Protocol", "Timestamp", "Label"]


class Predictor:
    def __init__(self):
        self.feature_cols = (
            pd.read_csv(MODELS / "feature_columns_v2.csv").iloc[:, 0].tolist()
        )
        lm = pd.read_csv(MODELS / "label_mapping.csv")
        name_col, code_col = lm.columns[0], lm.columns[1]
        self.id2name = dict(zip(lm[code_col].astype(int), lm[name_col]))
        self.names = [self.id2name[i] for i in sorted(self.id2name)]

        self.rf_multi = joblib.load(MODELS / "rf_multiclass.joblib")
        self.rf_bin = joblib.load(MODELS / "rf_binary.joblib")
        self.scaler = joblib.load(MODELS / "scaler.joblib")
        self.scaler_cols = list(self.scaler.feature_names_in_)   # the 68 scaled cols

        self.gnn = EGraphSAGE(len(self.feature_cols), len(self.names)).to(DEVICE)
        state = torch.load(MODELS / "egraphsage_multiclass.pt", map_location=DEVICE)
        self.gnn.load_state_dict(state)
        self.gnn.eval()

    def _clean(self, df):
        """70 feature columns in v2 order, numeric, no inf/nan."""
        missing = [c for c in self.feature_cols if c not in df.columns]
        if missing:
            raise ValueError(f"CSV is missing {len(missing)} feature columns, "
                             f"e.g. {missing[:3]}")
        X = df[self.feature_cols].apply(pd.to_numeric, errors="coerce")
        return X.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # ---- Random Forest: raw features ----
    def predict_rf(self, df):
        X = self._clean(df).values.astype(np.float32)
        proba = self.rf_multi.predict_proba(X)
        idx = proba.argmax(1)
        pred_code = self.rf_multi.classes_[idx]
        return ([self.id2name[int(c)] for c in pred_code], proba.max(1))

    # ---- GNN: scale the 68, leave the 2 flags, keep v2 order ----
    def _edge_attr(self, df):
        clean = self._clean(df)                 # DataFrame, 70 cols
        out = clean.copy()
        scaled = self.scaler.transform(clean[self.scaler_cols])  # names -> no warning
        out[self.scaler_cols] = scaled
        return out[self.feature_cols].values.astype(np.float32)

    def _build_graph(self, df):
        for c in ["Source IP", "Source Port", "Destination IP", "Destination Port"]:
            if c not in df.columns:
                raise ValueError("GNN needs Source/Destination IP and Port columns")
        src = df["Source IP"].astype(str) + ":" + df["Source Port"].astype(str)
        dst = df["Destination IP"].astype(str) + ":" + df["Destination Port"].astype(str)
        nodes = pd.Index(pd.concat([src, dst]).unique())
        local = pd.Series(np.arange(len(nodes)), index=nodes)
        edge_index = torch.tensor(
            np.vstack([src.map(local).values, dst.map(local).values]),
            dtype=torch.long)
        edge_attr = torch.tensor(self._edge_attr(df), dtype=torch.float)
        return Data(edge_index=edge_index, edge_attr=edge_attr,
                    num_nodes=len(nodes)).to(DEVICE)

    @torch.no_grad()
    def predict_gnn(self, df):
        g = self._build_graph(df)
        proba = torch.softmax(self.gnn(g), dim=1).cpu().numpy()
        idx = proba.argmax(1)
        return ([self.names[i] for i in idx], proba.max(1))


if __name__ == "__main__":
    PARQUET = Path(__file__).parent / "data" / "cicids2017_v2.parquet"
    p = Predictor()
    te = pd.read_parquet(PARQUET)
    te = te[te["split"] == "test"]

    # pick the real window with the most attack flows
    groups = list(te.groupby(["day_order", "window"]))
    key, win = max(groups, key=lambda kv: (kv[1]["Label"] != "BENIGN").sum())

    true = win["Label"].values
    rf_pred, _ = p.predict_rf(win)
    gnn_pred, _ = p.predict_gnn(win)

    rf_acc = np.mean([a == b for a, b in zip(rf_pred, true)])
    gnn_acc = np.mean([a == b for a, b in zip(gnn_pred, true)])

    print(f"\nwindow {key}: {len(win)} flows, "
          f"{(true != 'BENIGN').sum()} attacks\n")
    print(f"RF  accuracy on this window: {rf_acc:.3f}")
    print(f"GNN accuracy on this window: {gnn_acc:.3f}\n")
    print("GNN predicted class counts:")
    print(pd.Series(gnn_pred).value_counts().to_string())