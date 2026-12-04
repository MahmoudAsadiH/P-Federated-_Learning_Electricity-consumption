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
- [ ] data pipeline (download, ingestion and clock-change handling done; household selection next)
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
anonymised residential digital meters in Flanders for the year 2024 (300 meters
for each of 8 household types: with or without solar panels, heat pump and
electric vehicle). See [data/README.md](data/README.md) for the source and the
licence.

```bash
fedload-data download   # two zip archives of about 200 MB each, checked against a SHA-256
fedload-data ingest     # CSV -> parquet, one file per household type
```

Things to know about the raw files:

- Offtake and injection are given in kWh per quarter-hour. Net load in kW is
  `(offtake - injection) * 4`.
- The timestamps end in `Z` but are local Belgian time, not UTC. On 31 March the
  hour 02:00-03:00 is missing (92 values) and on 27 October it occurs twice
  (100 values). The pipeline brings both days to 96 quarter-hours: the missing
  hour is interpolated and the repeated quarter-hours are averaged, so every
  household has 366 x 96 = 35,136 values.

## Tests

```bash
pytest
```
