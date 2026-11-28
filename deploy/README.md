---
title: Network Intrusion Detection
emoji: 🛡️
colorFrom: indigo
colorTo: red
sdk: docker
app_port: 7860
pinned: false
---

# Network Intrusion Detection — F26-10

Live flow-classification console. A Random Forest trained on CICIDS2017 classifies
network flows in real time; a live connection graph shows the fan-in / fan-out
structure that distinguishes attacks from normal traffic.

Pick a traffic source and start monitoring, then inject an attack to watch the
model respond. Part of a university project comparing Graph Neural Networks with
traditional ML for intrusion detection.
