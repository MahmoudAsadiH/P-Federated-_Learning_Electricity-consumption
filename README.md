# Federated learning for household electricity net-load forecasting

Research project (Howest, Creative Technologies & AI, 2026-2027).

**Research question:** how can federated learning with local personalisation
support accurate next-day electricity net-load forecasting across households
with different consumption patterns, while keeping raw smart-meter readings on
each client?

Every household is a client that trains on its own quarter-hour meter readings
and only shares model weights. The model predicts the net load of the next day
(96 quarter-hour values) from the previous 7 days and calendar features. The
project compares naive forecasts, a local-only model, a centralised model, a
federated model (FedAvg, gossip learning and hybrid gossip-FedAvg) and a
federated model that is fine-tuned per household.

## Status

Work in progress. Done so far:

- [x] project setup
- [ ] data pipeline
- [ ] evaluation module and reference models
- [ ] federated training (FedAvg, gossip, hybrid)
- [ ] personalisation
- [ ] experiments
- [ ] prototype (server, clients, API, dashboard)

## Setup

Python 3.11 or newer is needed (developed with 3.12).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Data

The project uses the Fluvius open dataset with quarter-hour values of 2,400
anonymised residential digital meters in Flanders for the year 2024. See
[data/README.md](data/README.md) for the source and the licence.

## Tests

```bash
pytest
```
