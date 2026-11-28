# Network Intrusion Detection — Live Demo (F26-10)

A Random Forest trained on CICIDS2017 classifies network flows in real time. A
live connection graph shows the fan-in / fan-out structure that separates
attacks from normal traffic. Pick a traffic source, start monitoring, then
inject an attack to watch the model respond.

Part of a university project comparing Graph Neural Networks with traditional
machine learning for network intrusion detection.

## Run locally
    pip install -r requirements.txt
    python app.py
    # open http://127.0.0.1:7860

## Stack
Flask · scikit-learn · a compact Random Forest (2.4 MB). The graph is drawn
client-side. The full model and the GNN comparison are in the main project repo.