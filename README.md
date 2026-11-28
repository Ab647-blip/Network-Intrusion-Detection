# Network Intrusion Detection: Graph Neural Networks vs Traditional Machine Learning

**Group F26-10** · AI Course Semester Project · Dataset: CICIDS2017

A comparison of a graph neural network (E-GraphSAGE) against a traditional
machine-learning baseline (Random Forest) for classifying network traffic flows
as benign or as one of 14 attack types, together with a live web application that
runs the model and visualises how it detects attacks.

---

## Overview

Network intrusion detection is usually treated as a flow-by-flow classification
problem: each network connection is described by a set of statistics and labelled
as normal or malicious. This project asks whether modelling the **structure** of
the traffic — who connects to whom — helps. We build two models on the CICIDS2017
dataset: a **Random Forest** that sees each flow in isolation, and an
**E-GraphSAGE** graph neural network that sees each flow as an edge in a graph of
connected endpoints. We compare them rigorously (multiple random seeds, per-class
analysis) and ship a live web demo of the working system.

**Main finding:** Random Forest is the stronger and far more reproducible
classifier overall, but graph structure provides a real, measurable gain
(+0.107 macro-F1 over an identical model without it), concentrated on exactly the
attacks defined by a connection pattern — floods and distributed denial-of-service.
We also uncovered a labelling error in CICIDS2017 itself, confirmed against the
dataset authors' own documentation.

---

## Key Results

Macro-F1 on the held-out test set (844,344 flows), averaged over multiple seeds:

| Task | Random Forest | E-GraphSAGE | MLP (no graph) |
|------|:---:|:---:|:---:|
| Binary (attack / not) | **0.9710** | 0.8697 | 0.8289 |
| 15-class (which attack) | **0.7733** | 0.7221 | 0.6148 |

- Graph structure is worth **+0.107** macro-F1 (E-GraphSAGE vs the identical
  no-graph MLP), confirming the core hypothesis.
- Random Forest is dramatically more reproducible (±0.0007 vs ±0.0622 across seeds).
- The graph model wins on low-rate and distributed attacks (DoS slowloris, DDoS)
  and loses on port scans, which have no graph structure to exploit.

---

## Repository Structure

```
.
├── notebooks/
│   ├── 01_cleaning.ipynb            # raw data cleaning
│   ├── 02_preprocessing.ipynb       # features, split, graph construction
│   ├── 03_models.ipynb              # Random Forest baseline
│   └── 04_evaluation_gnn.ipynb      # E-GraphSAGE + full evaluation
│
├── deploy/                          # self-contained live web app (deployable)
│   ├── app.py                       # Flask server
│   ├── predictor.py                 # loads the compact model, predicts
│   ├── models/                      # compact Random Forest (2.4 MB) + metadata
│   ├── data/                        # small demo traffic + attack samples
│   ├── templates/  static/          # dashboard UI
│   └── requirements.txt
│
├── reports/                         # phase reports and final report (PDF)
├── requirements.txt                 # full environment (incl. torch for the GNN)
└── README.md
```

> Note: the exact notebook filenames in the repo may differ — adjust the names
> above to match your committed files.

---

## Dataset

This project uses **CICIDS2017** (Canadian Institute for Cybersecurity), the
*GeneratedLabelledFlows / TrafficLabelling* version — the one that retains source
and destination IP addresses and ports, which are required to build the traffic
graph. It contains about **2.8 million flows** across five days, each described by
**70 numeric features** and labelled as BENIGN or one of 14 attack types
(DDoS, DoS Hulk, PortScan, Bot, Infiltration, Web attacks, and others).

- **Download:** https://www.unb.ca/cic/datasets/ids-2017.html
- The raw dataset and the processed Parquet files are **not included in this
  repository** because of their size (hundreds of MB). Download the dataset from
  the link above and run the cleaning/preprocessing notebooks to regenerate the
  processed files locally.

---

## Setup

Requires **Python 3.11**.

```bash
# clone
git clone https://github.com/Ab647-blip/Network-Intrusion-Detection.git
cd Network-Intrusion-Detection

# create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# install dependencies
pip install -r requirements.txt
```

The graph-neural-network notebooks need **PyTorch** and **PyTorch Geometric**
(install the build matching your machine from https://pytorch.org). The web app
does **not** need them — it runs on Random Forest alone.

---

## Reproduce the Analysis

Download the dataset first (see **Dataset** above) and place it where the
notebooks expect it, then run the notebooks in order:

1. **`01_cleaning.ipynb`** — removes duplicates and invalid values, fixes
   malformed rows, and writes a clean dataset.
2. **`02_preprocessing.ipynb`** — selects the 70 features, applies the per-class
   temporal train/validation/test split, and builds the 5-minute window graphs
   used by the graph model.
3. **`03_models.ipynb`** — trains the Random Forest baseline (binary and 15-class).
4. **`04_evaluation_gnn.ipynb`** — trains E-GraphSAGE, runs the full seeded
   evaluation, the no-graph ablation, the per-class analysis, and the labelling
   investigation.

All random seeds are fixed, so the reported numbers are reproducible.

---

## Run the Web App (Live Demo)

The self-contained app lives in `deploy/` and runs on Random Forest only
(no PyTorch needed):

```bash
cd deploy
pip install -r requirements.txt
python app.py
```

Then open **http://localhost:7860** in a browser.

**How to use it:**
1. Pick a **Traffic source** (start with *Normal traffic*) and click **Start monitoring** — flows stream in and the model classifies each one.
2. Choose an attack from **Inject attack** (e.g. *DoS Hulk*) and click **⚡ Inject**.
3. Watch the banner turn red, the gauges spike, and the **connection graph** form a
   coral "fan-in" star — the structural signature the graph model detects.

Every flow shown and every prediction made is real CICIDS2017 data through the real
model.

---

## Models

| Model | File | Location |
|---|---|---|
| Compact Random Forest (used by the app) | `deploy/models/rf_multiclass.joblib` (2.4 MB) | **In this repo** |
| Full Random Forest (binary + 15-class) | `rf_binary.joblib`, `rf_multiclass.joblib` (~150 MB) | Release / Drive* |
| E-GraphSAGE weights | `egraphsage_multiclass.pt` | Release / Drive* |

\* The full model files exceed GitHub's 100 MB limit, so they are hosted
separately: **[download link — TODO]**. They can also be regenerated by running
the notebooks. The small app model can be rebuilt from the full one with
`train_compact.py`.

---

## Key Findings

- **Graph structure genuinely helps** — adding it to an identical neural network
  improves 15-class macro-F1 by **+0.107**. The benefit is concentrated on
  low-rate and distributed attacks (DoS slowloris, Slowhttptest, DDoS) whose
  signature is a connection pattern, not a single flow.
- **But Random Forest still wins overall** — a tree ensemble is simply stronger on
  these tabular features, and far more reproducible across random seeds.
- **Port scans have no graph structure** to exploit (each probe uses a fresh port),
  so the graph model does worse there while Random Forest excels.
- **Bot detection is the open challenge** — its command-and-control pattern is real
  but too sparse to appear inside a 5-minute window; longer windows are the clear
  next step.
- **A labelling error in CICIDS2017** — an internal port scan during the Thursday
  infiltration session is labelled benign; the graph model detects it and is
  penalised for being right. Confirmed against the dataset authors' documentation.

---

## Limitations

- Results are from a single dataset (CICIDS2017); performance on other networks is
  not guaranteed.
- The 5-minute analysis window is too short for attacks whose structure spans hours
  (e.g. botnets).
- Several attack classes have too few samples (Heartbleed, SQL Injection,
  Infiltration) to evaluate meaningfully.
- Live packet capture from real network traffic was scoped but not shipped — the
  open-source feature-extraction tool does not reproduce the CICIDS2017 feature
  schema reliably. The demo therefore replays the dataset's own real flows through
  the real model.

---

## Reports & Demo

- **Final report:** `reports/F26-10_final.pdf`
- **Phase reports:** `reports/` (Phases 1–5)
- **Video demonstration:** **[link — TODO]**
- **Hosted web app:** **[link — TODO]**

---

## Authors

Group **F26-10**

- Abdul Rehman — 24L-2613
- Waniya Sohail — 24L-2552
- Ghulam Murtaza — 24L-2566
