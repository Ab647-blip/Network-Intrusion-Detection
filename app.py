"""
Flask server for the live intrusion-detection dashboard (Random Forest).
Loads the predictor once, serves the page, and serves windows + injections.
"""
import io
import base64
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
from flask import Flask, render_template, request, jsonify

from predictor import Predictor

BASE = Path(__file__).parent
PARQUET = BASE / "data" / "cicids2017_v2.parquet"
DISPLAY_CAP = 600
GRAPH_EDGES = 400
INJECT_SIZE = 40

app = Flask(__name__)
print("loading models ...")
P = Predictor()
print("models loaded.")

print("loading demo traffic ...")
TE = pd.read_parquet(PARQUET)
TE = TE[TE["split"] == "test"].reset_index(drop=True)
GROUPS = {k: g for k, g in TE.groupby(["day_order", "window"])}

# benign baseline for the "feature spotlight" panel
BENIGN = TE[TE["Label"] == "BENIGN"]
BASELINE = {
    "dur":  float(BENIGN["Flow Duration"].median()),
    "pps":  float(BENIGN["Flow Packets/s"].replace([np.inf, -np.inf], np.nan).dropna().median()),
    "psz":  float(BENIGN["Max Packet Length"].median()),
}
print(f"benign baseline: {BASELINE}")

KEY_BY_ID = {}

def _catalogue():
    chosen, seen = [], set()
    def add(key, label):
        if key in seen or key not in GROUPS:
            return
        seen.add(key)
        g = GROUPS[key]
        wid = len(chosen)
        KEY_BY_ID[wid] = key
        chosen.append({"id": wid, "label": label,
                       "flows": int(len(g)),
                       "attacks": int((g["Label"] != "BENIGN").sum())})

    for cls in sorted(TE["Label"].unique()):
        if cls == "BENIGN":
            continue
        sub = TE[TE["Label"] == cls]
        if len(sub) == 0:
            continue
        key = sub.groupby(["day_order", "window"]).size().idxmax()
        add(key, f"{cls}")

    benign_share = {k: (g["Label"] == "BENIGN").mean() for k, g in GROUPS.items()
                    if len(g) > 200}
    for key in sorted(benign_share, key=benign_share.get, reverse=True)[:2]:
        add(key, "Normal traffic")
    return chosen

CATALOGUE = _catalogue()
print(f"ready. {len(CATALOGUE)} demo windows.")

ATTACK_TYPES = sorted([c for c in TE["Label"].unique() if c != "BENIGN"])


def _norm(v, baseline):
    """Log-scale a number to 0..1 for a bar, relative to a baseline.
       Returns both the bar length and how many 'x' baseline it is."""
    try:
        v = float(v)
        if not math.isfinite(v) or v < 0: v = 0.0
    except Exception:
        v = 0.0
    if baseline <= 0: baseline = 1.0
    ratio = v / baseline if baseline else 1.0
    # log-scale into a bar between 0 and 1
    bar = max(0.0, min(1.0, 0.5 + 0.18 * math.log10(max(ratio, 1e-6) + 1e-6)))
    return bar, ratio


def _build_flows(df, preds, conf, start_i=1):
    m = min(len(df), DISPLAY_CAP)
    d = df.iloc[:m].reset_index(drop=True)
    has_true = "Label" in d.columns
    flows = []
    dur_col = d["Flow Duration"] if "Flow Duration" in d else None
    pps_col = d["Flow Packets/s"] if "Flow Packets/s" in d else None
    psz_col = d["Max Packet Length"] if "Max Packet Length" in d else None
    for i in range(m):
        dur_v = float(dur_col.iloc[i]) if dur_col is not None else 0.0
        pps_v = float(pps_col.iloc[i]) if pps_col is not None else 0.0
        psz_v = float(psz_col.iloc[i]) if psz_col is not None else 0.0
        dur_bar, dur_ratio = _norm(dur_v, BASELINE["dur"])
        pps_bar, pps_ratio = _norm(pps_v, BASELINE["pps"])
        psz_bar, psz_ratio = _norm(psz_v, BASELINE["psz"])
        flows.append({
            "i": start_i + i,
            "src": str(d["Source IP"].iloc[i]) if "Source IP" in d else "-",
            "dst": str(d["Destination IP"].iloc[i]) if "Destination IP" in d else "-",
            "dport": str(d["Destination Port"].iloc[i]) if "Destination Port" in d else "-",
            "sport": str(d["Source Port"].iloc[i]) if "Source Port" in d else "-",
            "true": str(d["Label"].iloc[i]) if has_true else "",
            "pred": preds[i],
            "conf": round(float(conf[i]), 2),
            "attack": preds[i] != "BENIGN",
            "dur": round(dur_v, 1),
            "pps": round(pps_v, 1),
            "psz": round(psz_v, 1),
            "dur_bar": round(dur_bar, 3),
            "pps_bar": round(pps_bar, 3),
            "psz_bar": round(psz_bar, 3),
            "dur_ratio": round(dur_ratio, 2),
            "pps_ratio": round(pps_ratio, 2),
            "psz_ratio": round(psz_ratio, 2),
        })
    return flows


def _graph_png(df, preds):
    need = ["Source IP", "Source Port", "Destination IP", "Destination Port"]
    if any(c not in df.columns for c in need):
        return None
    n = min(len(df), GRAPH_EDGES)
    d = df.iloc[:n]
    p = preds[:n]
    src = (d["Source IP"].astype(str) + ":" + d["Source Port"].astype(str)).values
    dst = (d["Destination IP"].astype(str) + ":" + d["Destination Port"].astype(str)).values

    G = nx.Graph()
    for a, b in zip(src, dst):
        G.add_edge(a, b)
    pos = nx.spring_layout(G, seed=1, k=0.4)

    ben = [(src[i], dst[i]) for i in range(n) if p[i] == "BENIGN"]
    atk = [(src[i], dst[i]) for i in range(n) if p[i] != "BENIGN"]

    fig, ax = plt.subplots(figsize=(7, 5), facecolor="#10161d")
    ax.set_facecolor("#10161d")
    nx.draw_networkx_edges(G, pos, edgelist=ben, edge_color="#2ad8a0", width=0.6, alpha=0.5, ax=ax)
    nx.draw_networkx_edges(G, pos, edgelist=atk, edge_color="#ff5c6c", width=1.3, ax=ax)
    nx.draw_networkx_nodes(G, pos, node_size=12, node_color="#7d93a4", ax=ax)
    ax.axis("off")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight", facecolor="#10161d")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _result(df, window_name):
    preds, conf = P.predict_rf(df)
    preds = list(preds)
    by_class = pd.Series(preds).value_counts().to_dict()
    summary = {"total": len(df),
               "attacks": int(sum(p != "BENIGN" for p in preds)),
               "by_class": {k: int(v) for k, v in by_class.items()}}
    return {
        "window_name": window_name,
        "summary": summary,
        "graph_png": None,
        "flows": _build_flows(df, preds, conf),
        "baseline": BASELINE,
    }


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
    if cls not in ATTACK_TYPES:
        return jsonify({"error": "unknown attack type"}), 400
    sub = TE[TE["Label"] == cls]
    if len(sub) == 0:
        return jsonify({"error": "no samples of this attack"}), 400
    n = min(INJECT_SIZE, len(sub))
    df = sub.sample(n=n, random_state=None).reset_index(drop=True)
    preds, conf = P.predict_rf(df)
    flows = _build_flows(df, list(preds), conf, start_i=0)
    return jsonify({"attack_type": cls, "flows": flows})


@app.route("/api/predict", methods=["POST"])
def predict():
    if "file" in request.files and request.files["file"].filename:
        f = request.files["file"]
        try:
            df = pd.read_csv(f)
        except Exception as e:
            return jsonify({"error": f"could not read CSV: {e}"}), 400
        try:
            return jsonify(_result(df, f"Uploaded: {f.filename}"))
        except Exception as e:
            return jsonify({"error": str(e)}), 400

    wid = request.form.get("window_id", type=int)
    if wid is None or wid not in KEY_BY_ID:
        return jsonify({"error": "no window selected"}), 400
    df = GROUPS[KEY_BY_ID[wid]]
    name = next(c["label"] for c in CATALOGUE if c["id"] == wid)
    return jsonify(_result(df, name))


if __name__ == "__main__":
    app.run(debug=True, port=5000)