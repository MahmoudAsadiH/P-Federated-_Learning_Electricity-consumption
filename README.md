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
- [x] data pipeline
- [ ] evaluation module and reference models (error measures, naive forecasts, network and training loop done)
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

PyTorch is one of the dependencies. On Linux `pip` installs the build with GPU
support by default, which takes several GB. The models of this project are
small and train on a CPU. To get the CPU build, install PyTorch first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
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
fedload-data prepare    # check and choose households, one parquet file per household
```

Run the commands from the root of the repository: the paths in
`configs/data.yaml` are relative to it.

Things to know about the raw files:

- Offtake and injection are given in kWh per quarter-hour. Net load in kW is
  `(offtake - injection) * 4`.
- The timestamps end in `Z` but are local Belgian time, not UTC. On 31 March the
  hour 02:00-03:00 is missing (92 values) and on 27 October it occurs twice
  (100 values). The pipeline brings both days to 96 quarter-hours: the missing
  hour is interpolated and the repeated quarter-hours are averaged, so every
  household has 366 x 96 = 35,136 values.

### Which households are used

`fedload-data prepare` looks at all 2,400 households and leaves out the ones
whose readings do not show one household type for the whole year:

| Rule | Limit | Households |
|---|---|---|
| Home with solar label that has a month without any injection (panels added, removed or out of use during the year, or a very small installation) | fewer than 12 months with injection | 14 |
| Home without solar label that injects | more than 0 kWh | 3 |
| House hardly used | less than 500 kWh offtake in the year | 5 |
| House empty | 14 days in a row below 0.2 kWh | 15 |
| Same value for a week (house empty or meter stuck) | 7 days in a row | 17 |

Some households break two rules; 42 are left out in total. The limits are in
`configs/data.yaml`. An empty house with solar panels cannot be found this way,
because its panels keep injecting.

From the usable households of every type 27 are drawn in a fixed pseudo-random
order: 20 for the federation (160 in total), 5 that are kept apart as new
households (40) and 2 for choosing the forecasting model (16). The result is
written to `data/processed/`:

- `households.csv`: the 216 chosen households with their type and role
- `quality.csv`: all 2,400 households with the outcome of the rules
- `households/household_<id>.parquet`: one year of one household with the
  columns `timestamp`, `offtake_kwh`, `injection_kwh` and `net_load_kw`

### Samples, split and scaling

One sample is one day. The input is the net load of the 7 days before (672
values) together with calendar features of the day itself: weekday, Belgian
public holiday, Flemish school holiday (with the school-free Friday after
Ascension Day) and the time of the year. The target is the net load of that day
(96 values). The period of a sample follows from its day; its history may reach
back into the period before.

| Period | Days that are forecast | Samples per household |
|---|---|---|
| train | 8 January - 30 September 2024 | 267 |
| validation | 1 October - 14 November 2024 | 45 |
| test | 15 November - 31 December 2024 | 47 |

The net load is scaled with the mean and the standard deviation of the
household's own training period. These two numbers are computed on the client
and stay there.

## Evaluation

Every forecast is compared with the observed net load of the same household
and day, in kW. Net load can be zero or negative, so percentage errors such as
MAPE are not used.

| Measure | Meaning |
|---|---|
| MAE | mean absolute error |
| RMSE | root mean squared error |
| MASE | MAE divided by the MAE that "the same quarter-hour one week earlier" had in the training period of the household; below 1 means a lower error than that naive forecast had on the training data |
| R2 | part of the variation in the observed load that the forecast explains |
| peak error | mean absolute error of the highest value of the day |

The measures are computed per household and then summarised over the
households (mean, median, per household type).

### Naive forecasts

```bash
python -m fedload.experiments.naive --role federation --period test
```

Mean over the 160 federation households, test period (15 November - 31 December 2024):

| Forecast | MAE (kW) | RMSE (kW) | MASE | R2 | Peak error (kW) |
|---|---|---|---|---|---|
| yesterday | 0.660 | 1.154 | 1.150 | -0.414 | 1.020 |
| same weekday one week earlier | 0.674 | 1.164 | 1.185 | -0.420 | 1.097 |
| mean of the last 7 days | 0.567 | 0.899 | 0.998 | 0.157 | 1.408 |
| median of the last 7 days | 0.515 | 0.947 | 0.896 | 0.093 | 1.396 |

The median of the last 7 days has the lowest MAE for 148 of the 160 households
and is the naive forecast the learned models have to beat on MAE. It is not the
strongest one on every measure: the mean of the last 7 days has the lowest RMSE
and the highest R2 for 135 households, and "yesterday" and "one week earlier"
have the lowest peak error, because averaging over a week flattens the peaks.
Learned models are therefore compared with all four.

The MASE looks back at the training period (January - September). A value
below 1 in the test period does not by itself mean that a forecast beats "one
week earlier" there: that forecast scores 1.19 itself in the test period, from
0.76 for homes with only solar panels (winter is their easy season) to 1.60 for
homes with a heat pump and an electric vehicle. Forecasts are compared with the
naive forecasts on the same days, not with the value 1.

## Model

`fedload.models.network` holds the networks that are compared. All of them get
683 inputs (the 672 scaled quarter-hour values of the last 7 days and 11
calendar features) and return 96 values, one for every quarter-hour of the next
day.

| Kind | How it reads the 7 days |
|---|---|
| `mlp` | hidden layers that get all inputs at once; without hidden layers it is a linear model |
| `lstm_hours` | an LSTM that reads the week hour by hour (168 steps of 4 values) |
| `lstm_days` | an LSTM that reads the week day by day (7 steps of 96 values) |
| `cnn` | convolutions along the day, with the 7 days as channels |

Every network ends in one output layer that can be trained on its own, which
is used later to fine-tune a shared model for one household. All networks are
small: a dense network with one hidden layer of 128 units has 99,936 weights
(0.4 MB). In federated training these weights are what a client and the server
send to each other.

A network can also start from a naive forecast. With the option `baseline`
it predicts a correction on top of, for example, the median of the last 7 days.
Its output layer then starts at zero, so an untrained network returns exactly
that naive forecast. With the option `drop_features` calendar features can be
left out, to see whether the network needs them.

All variants share one training loop (`fedload.models.training`): the model of
one household, one model for all households together and the local work of a
client in a federated round. It uses Adam on mini-batches and the absolute
error on the scaled values (squared error and Huber loss can be chosen). With
validation samples it stops when the validation loss no longer improves and
keeps the weights of the best epoch, or the weights it started with when no
epoch was better. A network that starts from a naive forecast is therefore
never returned worse on the validation samples than that forecast. An optional
FedProx term keeps the weights of a client near the shared model it received. A seed fixes the starting
weights and the order of the samples: on the same machine and with the same
number of threads a run gives exactly the same weights again.

Which network and which settings are used is decided on the 16 development
households; that is the next step.

## Tests

```bash
pytest
```

The tests in `tests/test_dataset.py` check the prepared dataset itself: the
number of households per type and role, 35,136 values per household, every
value against the reading it was made from, the exclusion rules and the split.
They are skipped as long as `fedload-data prepare` has not run.
