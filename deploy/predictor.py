"""Slim predictor for deployment: Random Forest only, no torch/GNN."""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

MODELS = Path(__file__).parent / "models"


class Predictor:
    def __init__(self):
        self.feature_cols = pd.read_csv(MODELS / "feature_columns_v2.csv").iloc[:, 0].tolist()
        lm = pd.read_csv(MODELS / "label_mapping.csv")
        self.id2name = dict(zip(lm[lm.columns[1]].astype(int), lm[lm.columns[0]]))
        self.names = [self.id2name[i] for i in sorted(self.id2name)]
        self.rf = joblib.load(MODELS / "rf_multiclass.joblib")

    def _matrix(self, df):
        missing = [c for c in self.feature_cols if c not in df.columns]
        if missing:
            raise ValueError(f"missing {len(missing)} feature columns, e.g. {missing[:3]}")
        X = df[self.feature_cols].apply(pd.to_numeric, errors="coerce")
        return X.replace([np.inf, -np.inf], np.nan).fillna(0.0).values.astype(np.float32)

    def predict_rf(self, df):
        proba = self.rf.predict_proba(self._matrix(df))
        idx = proba.argmax(1)
        code = self.rf.classes_[idx]
        return ([self.id2name[int(c)] for c in code], proba.max(1))
