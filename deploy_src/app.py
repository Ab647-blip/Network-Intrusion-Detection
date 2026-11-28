"""Flask server (deploy build): Random Forest, small demo data, client-side graph."""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify

from predictor import Predictor

BASE = Path(__file__).parent
DATA = BASE / "data"
DISPLAY_CAP = 600
INJECT_SIZE = 40

app = Flask(__name__)
P = Predictor()

META = json.load(open(DATA / "meta.json"))
CATALOGUE = META["catalogue"]
ATTACK_TYPES = META["attack_types"]
BASELINE = META["baseline"]

WIN = pd.read_parquet(DATA / "windows.parquet")
GROUPS = {int(w): g for w, g in WIN.groupby("wid")}
ATK = pd.read_parquet(DATA / "attacks.parquet")
ATK_GROUPS = {a: g for a, g in ATK.groupby("atk")}


def _norm(v, baseline):
    try:
        v = float(v)
        if not math.isfinite(v) or v < 0:
            v = 0.0
    except Exception:
        v = 0.0
    if baseline <= 0:
        baseline = 1.0
    ratio = v / baseline
    bar = max(0.0, min(1.0, 0.5 + 0.18 * math.log10(max(ratio, 1e-6) + 1e-6)))
    return bar, ratio


def _build_flows(df, preds, conf, start_i=1):
    m = min(len(df), DISPLAY_CAP)
    d = df.iloc[:m].reset_index(drop=True)
    has_true = "Label" in d.columns
    flows = []
    for i in range(m):
        dur_v = float(d["Flow Duration"].iloc[i]) if "Flow Duration" in d else 0.0
        pps_v = float(d["Flow Packets/s"].iloc[i]) if "Flow Packets/s" in d else 0.0
        psz_v = float(d["Max Packet Length"].iloc[i]) if "Max Packet Length" in d else 0.0
        db, dr = _norm(dur_v, BASELINE["dur"])
        pb, pr = _norm(pps_v, BASELINE["pps"])
        sb, sr = _norm(psz_v, BASELINE["psz"])
        flows.append({
            "i": start_i + i,
            "src": str(d["Source IP"].iloc[i]) if "Source IP" in d else "-",
            "dst": str(d["Destination IP"].iloc[i]) if "Destination IP" in d else "-",
            "dport": str(d["Destination Port"].iloc[i]) if "Destination Port" in d else "-",
            "sport": str(d["Source Port"].iloc[i]) if "Source Port" in d else "-",
            "true": str(d["Label"].iloc[i]) if has_true else "",
            "pred": preds[i], "conf": round(float(conf[i]), 2),
            "attack": preds[i] != "BENIGN",
            "dur": round(dur_v, 1), "pps": round(pps_v, 1), "psz": round(psz_v, 1),
            "dur_bar": round(db, 3), "pps_bar": round(pb, 3), "psz_bar": round(sb, 3),
            "dur_ratio": round(dr, 2), "pps_ratio": round(pr, 2), "psz_ratio": round(sr, 2),
        })
    return flows


def _result(df, window_name):
    preds, conf = P.predict_rf(df)
    preds = list(preds)
    by_class = pd.Series(preds).value_counts().to_dict()
    summary = {"total": len(df),
               "attacks": int(sum(p != "BENIGN" for p in preds)),
               "by_class": {k: int(v) for k, v in by_class.items()}}
    return {"window_name": window_name, "summary": summary,
            "graph_png": None, "flows": _build_flows(df, preds, conf),
            "baseline": BASELINE}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/windows")
def windows():
    return jsonify(CATALOGUE)


@app.route("/api/attack_types")
def attack_types():
    return jsonify(ATTACK_TYPES)


@app.route("/api/inject", methods=["POST"])
def inject():
    cls = request.form.get("attack_type", "")
    if cls not in ATK_GROUPS:
        return jsonify({"error": "unknown attack type"}), 400
    pool = ATK_GROUPS[cls]
    df = pool.sample(min(INJECT_SIZE, len(pool))).reset_index(drop=True)
    preds, conf = P.predict_rf(df)
    return jsonify({"attack_type": cls, "flows": _build_flows(df, list(preds), conf, 0)})


@app.route("/api/predict", methods=["POST"])
def predict():
    if "file" in request.files and request.files["file"].filename:
        f = request.files["file"]
        try:
            df = pd.read_csv(f)
            return jsonify(_result(df, f"Uploaded: {f.filename}"))
        except Exception as e:
            return jsonify({"error": str(e)}), 400
    wid = request.form.get("window_id", type=int)
    if wid is None or wid not in GROUPS:
        return jsonify({"error": "no window selected"}), 400
    name = next(c["label"] for c in CATALOGUE if c["id"] == wid)
    return jsonify(_result(GROUPS[wid], name))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860)
