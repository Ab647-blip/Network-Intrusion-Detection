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
