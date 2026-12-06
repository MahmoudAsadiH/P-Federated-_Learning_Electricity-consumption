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
- [ ] evaluation module and reference models (error measures, naive forecasts, network, training loop and choice of the model done; reference results on the 160 households to do)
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
never returned with a higher validation loss than that forecast. This holds
for the loss it is trained with, not for every error measure. An optional
FedProx term keeps the weights of a client near the shared model it received.
A seed fixes the starting weights and the order of the samples: on the same
machine and with the same number of threads a run gives exactly the same
weights again.

`fedload.models.reference` trains the two reference models with this loop: a
model per household on its own samples, and one model on the samples of all
households together. Which network they use and how it is trained is in
`configs/model.yaml`; the next section tells how these settings were chosen.

## Choosing the model

Which network is used and how it is trained was decided on the 16 development
households (2 of every type). They take no part in the federation, so the 160
federation households played no role in this choice.

```bash
python -m fedload.experiments.model_selection --workers 4 --output-dir results/model_selection
```

The run trains 6,375 small models in about 21 minutes on 4 CPU cores and
writes its tables to `results/model_selection/`. The table with every single
training (`runs.csv`, 3 MB) is written there too and is not kept in the
repository. The chosen settings (`chosen.yaml`) were copied by hand to
`configs/model.yaml`, the file the rest of the project reads; a test checks
that the two agree.

### How the choice is made

- A setting (a network and the way it is trained) is trained in two ways: one
  model per household (*local*) and one model on the samples of the 16
  households together (*central*). Both are trained with 3 seeds.
- A setting is judged by the MAE in the validation period (1 October - 14
  November), as the mean over the households. The test period of the
  development households is shown as a check and is not used for a choice.
- One network is chosen for both ways of training, because the experiments
  compare ways of training and not networks. The error of a candidate is the
  mean of local and central training. Only the learning rate is chosen for
  each way separately (0.0001, 0.0003, 0.001, 0.003 or 0.01).
- The search has four steps. Every step keeps one candidate and the next step
  builds on it. In the first step the candidate with the lowest error is
  kept. In the other steps the candidates are listed from simple to complex,
  and the one with the lowest error is kept unless a simpler one is not
  clearly worse. "Clearly" is decided household by household with the
  Wilcoxon signed-rank test over the 16 households, the test that is also
  used in the experiments (two-sided, p < 0.05).
- Two candidates are only there to compare with: they are trained and shown,
  but they cannot be kept. The network without calendar features is left out
  because the project plan names the calendar features as inputs. The linear
  model is left out by a choice of this project, not by the plan: the plan
  names fine-tuning of the output layer alone (as a fallback) and a private
  output layer per household (as an extension), and both need a shared layer
  before the output layer.

### Results

The errors are the MAE in kW in the validation period: the mean over the 16
households and the 3 seeds. *Local* and *Central* are the two ways of
training, with the best learning rate between brackets. *Mean* is the mean of
the two, on which the choice is made. *p* is the one-sided p-value of the test
that the best candidate of the step has a lower error than the candidate of
the row. Below 0.025 that candidate is clearly worse (this is the two-sided
test at 0.05). *Test* is the same mean in the test period and only a check.
The kept candidate is in bold.

For comparison: the best naive forecast, the median of the last 7 days, has a
MAE of 0.428 kW in the validation period and 0.484 kW in the test period on
these households.

**Step 1: what the network predicts and which loss it is trained with** (dense
network with 128 units)

| Candidate | Local | Central | Mean | p | Test |
|---|---|---|---|---|---|
| the day itself, absolute error | 0.4123 (0.003) | 0.4252 (0.0003) | 0.4188 | 0.012 | 0.5244 |
| the day itself, Huber loss | 0.4334 (0.001) | 0.4423 (0.0001) | 0.4378 | 0.001 | 0.5249 |
| the day itself, squared error | 0.4600 (0.001) | 0.4675 (0.0001) | 0.4638 | <0.001 | 0.5476 |
| correction on the 7-day mean, absolute error | 0.4204 (0.001) | 0.4323 (0.0003) | 0.4263 | 0.009 | 0.5066 |
| correction on the 7-day mean, Huber loss | 0.4264 (0.0001) | 0.4426 (0.0001) | 0.4345 | 0.003 | 0.5134 |
| correction on the 7-day mean, squared error | 0.4373 (0.0001) | 0.4581 (0.0001) | 0.4476 | <0.001 | 0.5294 |
| **correction on the 7-day median, absolute error** | 0.4011 (0.003) | 0.4158 (0.0001) | 0.4084 | best | 0.4702 |
| correction on the 7-day median, Huber loss | 0.4168 (0.01) | 0.4312 (0.0001) | 0.4240 | <0.001 | 0.4902 |
| correction on the 7-day median, squared error | 0.4376 (0.01) | 0.4572 (0.0001) | 0.4474 | <0.001 | 0.5200 |

A correction on the median of the last 7 days, trained with the absolute
error, is clearly better than the eight other combinations. It is also the
only one of the nine with a lower mean error than the naive median in the
test period (0.470 against 0.484 kW). That comes from one household, a home
with a heat pump and an electric vehicle: without it the mean is 0.425 kW
against 0.423 kW for the naive median. A network that predicts the day itself
stays above the naive median: 0.52 kW at best.

**Step 2: network**

| Candidate | Weights | Local | Central | Mean | p | Test |
|---|---|---|---|---|---|---|
| linear (reference) | 65,664 | 0.4086 (0.0001) | 0.4202 (0.0001) | 0.4144 | 0.072 | 0.4703 |
| **dense 32** | 25,056 | 0.4009 (0.003) | 0.4163 (0.0003) | 0.4086 | 0.530 | 0.4697 |
| dense 64 | 50,016 | 0.4018 (0.003) | 0.4163 (0.0001) | 0.4091 | 0.410 | 0.4702 |
| dense 128 | 99,936 | 0.4011 (0.003) | 0.4158 (0.0001) | 0.4084 | 0.334 | 0.4702 |
| dense 256 | 199,776 | 0.4017 (0.003) | 0.4159 (0.0003) | 0.4088 | 0.264 | 0.4710 |
| dense 128 + 64 | 102,048 | 0.4007 (0.001) | 0.4123 (0.001) | 0.4065 | best | 0.4631 |
| convolutions 8 | 75,168 | 0.4124 (0.0001) | 0.4205 (0.0001) | 0.4165 | 0.009 | 0.4709 |
| convolutions 16 + 8 | 76,104 | 0.4107 (0.0001) | 0.4162 (0.001) | 0.4135 | 0.217 | 0.4675 |
| LSTM by day 64 | 48,768 | 0.4072 (0.01) | 0.4233 (0.001) | 0.4152 | 0.019 | 0.4743 |
| LSTM by hour 64 | 25,216 | 0.4113 (0.003) | 0.4225 (0.0003) | 0.4169 | 0.033 | 0.4687 |

The dense networks differ by less than 1%. The one with two hidden layers has
the lowest error, but not clearly, so the smallest one stays. The networks
with convolutions or an LSTM have a higher error than every dense network.
The LSTM that reads the week hour by hour also needs 9 to 20 times the
training time of the dense network with 32 units.

The linear model is the simplest candidate, and the best network is not
clearly better than it either (p = 0.072). By the rule alone the linear model
would have been kept; it is not, because this project wants a layer before
the output layer. Compared directly, the kept network has a 1.4% lower error
than the linear model in the validation period, lower for 12 of the 16
households (p = 0.022). The test period does not confirm this: the two means
are 0.1% apart and the linear model has the lower error for 14 of the 16
households (p = 0.005). Only the household named in step 1 keeps the mean of
the kept network below that of the linear model. So these households do not
show that the hidden layer helps.

**Step 3: calendar features** (next to the 7 days of net load)

| Candidate | Local | Central | Mean | p | Test |
|---|---|---|---|---|---|
| none (reference) | 0.4023 (0.003) | 0.4163 (0.0001) | 0.4093 | 0.161 | 0.4699 |
| **weekday, public holiday** | 0.4018 (0.003) | 0.4168 (0.0001) | 0.4093 | 0.188 | 0.4696 |
| weekday, public and school holiday | 0.4016 (0.003) | 0.4167 (0.0001) | 0.4091 | 0.065 | 0.4708 |
| all (with the time of the year) | 0.4009 (0.003) | 0.4163 (0.0003) | 0.4086 | best | 0.4697 |

The calendar features change the error by less than 0.2%. The weekday and the
public holidays stay, as the first candidate that can be kept and is not
clearly worse than the best one; the school holidays and the time of the year
are left out. The network without any calendar feature has the same error and
is not clearly worse either (p = 0.161): by the rule alone it would have been
kept. So the data of these households do not show that the calendar features
help; they stay because the plan names them as inputs.

**Step 4: regularisation**

| Candidate | Local | Central | Mean | p | Test |
|---|---|---|---|---|---|
| none | 0.4018 (0.003) | 0.4168 (0.0001) | 0.4093 | 0.015 | 0.4696 |
| **weight decay 0.0001** | 0.4020 (0.003) | 0.4163 (0.001) | 0.4091 | 0.047 | 0.4677 |
| weight decay 0.001 | 0.4016 (0.003) | 0.4152 (0.001) | 0.4084 | 0.137 | 0.4674 |
| dropout 0.1 | 0.4012 (0.003) | 0.4166 (0.0001) | 0.4089 | 0.174 | 0.4689 |
| dropout 0.3 | 0.4004 (0.001) | 0.4162 (0.0001) | 0.4083 | best | 0.4685 |

Dropout of 0.3 has the lowest error and is clearly better than no
regularisation, but not clearly better than a weight decay of 0.0001. That is
the first candidate in the list that is not clearly worse, so it is kept. The
differences are below 0.3% (0.0010 kW at most) and smaller than the
differences between the seeds: the three seeds of the kept candidate give
0.4081 to 0.4098 kW. With one seed at a time the rule keeps the weight decay
of 0.0001 for one seed and no regularisation for the other two. The weight
decay is what the rule gives; the data do not show that it helps.

### Chosen settings

| Part | Choice |
|---|---|
| Network | dense, one hidden layer of 32 units with ReLU: 24,960 weights (0.1 MB) |
| Output | a correction on the median of the last 7 days |
| Inputs | the 672 scaled quarter-hour values of the last 7 days, the weekday and whether the day is a public holiday |
| Loss | absolute error on the scaled values |
| Training | Adam, batches of 32, weight decay 0.0001, at most 200 epochs, stops when the validation loss has not improved for 10 epochs |
| Learning rate | 0.003 for a model per household, 0.001 for one model for all households |

### Check on the test period

MAE in kW in the test period (15 November - 31 December) with the chosen
settings, mean over the 3 seeds:

| Household type (2 households each) | Naive | Model per household | One model for all |
|---|---|---|---|
| no solar panels, heat pump or electric vehicle | 0.153 | 0.154 | 0.155 |
| solar panels | 0.183 | 0.184 | 0.191 |
| heat pump | 0.310 | 0.315 | 0.311 |
| heat pump and solar panels | 0.586 | 0.597 | 0.614 |
| electric vehicle | 0.280 | 0.278 | 0.280 |
| electric vehicle and solar panels | 0.301 | 0.302 | 0.312 |
| heat pump and electric vehicle | 1.366 | 1.180 | 1.283 |
| heat pump, electric vehicle and solar panels | 0.696 | 0.657 | 0.673 |
| **all 16 households** | **0.484** | **0.458** | **0.477** |

A model per household lowers the mean MAE by 5.4% compared with the naive
median, one model for the 16 households by 1.5%. The gain is not spread over
the households:

- With a model per household 3 of the 16 households have a lower error than
  the naive forecast (2%, 9% and 26% lower). All three have an electric
  vehicle and two of them also a heat pump. For 3 households the model is the
  naive forecast itself, because training found nothing better, and for the
  other 10 the error is 0.1% to 4% higher.
- With one model for the 16 households the error is lower for 4 households
  (for two of them by less than 0.2%) and up to 7% higher for the other 12.

Most of the gain in the mean comes from one household. The home with a heat
pump and an electric vehicle that gains 26% gives 89% of the summed gain of
the model per household. Without it the model per household is 0.8% better
than the naive median (0.420 against 0.423 kW) and the one model for all
households 1.3% worse (0.428 kW). The household in the middle is a little
worse off with a model: the median over the 16 households is 0.375 kW (model
per household) and 0.377 kW (one model for all) against 0.369 kW for the
naive forecast. The Wilcoxon signed-rank test over the households gives no
sign that the models are better than the naive median (one-sided p = 0.79 and
0.95).

The project plan aims at a lower error than the best naive forecast for at
least 60% of the households. That target is for the personalised federated
model, which is not built yet, but these two reference models are far from
it on the development households: 3 of 16 (19%) and 4 of 16 (25%).

### What these numbers say and what not

- The validation period is used three times: to stop the training, to choose
  the learning rate and to compare the candidates. The validation errors are
  therefore too low, more for a model per household (16 models that each stop
  at their own best epoch) than for one model for all households. A model per
  household that starts from the naive forecast and is trained with the
  absolute error can also not be worse than that forecast in the validation
  period, because training keeps the starting weights when it finds nothing
  better. In the validation period the model per household is 6.0% better
  than the naive median; the test period is the fair check.
- Every candidate stops training on the loss it is trained with, also the
  ones with the Huber loss and the squared error, while all candidates are
  compared on the MAE. In step 1 this is a small advantage for the absolute
  error.
- After the first step the kept candidate is never more than about 0.5% worse
  than the best one of its step, and the test period does not put the
  candidates in the same order. The size of the network, the calendar
  features and the regularisation are a choice for the simplest setting, not
  a proven optimum.
- On these households one model for all 16 is not better than a model per
  household (0.416 against 0.402 kW in the validation period, 0.477 against
  0.458 kW in the test period). The 16 households are of 8 different types
  and the federation has ten times as many. Whether a shared model helps
  there, and what fine-tuning adds to it, is what the experiments have to
  show.
- For most households the median of the last 7 days is hard to beat with the
  past net load and the calendar alone. The model per household gains for 3
  of the 8 homes with an electric vehicle, and most of that gain is one home;
  for 4 other homes with an electric vehicle its error is higher and for 1 it
  is the same. Why these three homes gain was not looked into.
- The steps were done one after another. Combinations across the steps, such
  as another loss with another network, were not tried.
- The chosen setting has its best learning rate inside the five values for
  both ways of training. That does not hold for every candidate: for one
  model for all households the lowest rate (0.0001) is the best one for more
  than half of them, and lower rates were not tried. The error is flat
  there: for the chosen setting 0.4165, 0.4166 and 0.4163 kW with 0.0001,
  0.0003 and 0.001. The linear model is the exception: as one model for all
  households its error still falls from 0.4246 to 0.4202 kW between the two
  lowest rates, so it may be too high and the 1.4% for the hidden layer too
  large. For a model per household three candidates have their best rate at
  the upper edge (0.01) and still improve there: the LSTM that reads the week
  day by day (0.4087 kW with 0.003, 0.4072 kW with 0.01) and the corrections
  on the median with the Huber loss and the squared error. Higher rates were
  not tried. The LSTM by day would need another 1.6% on the mean of the two
  ways of training to reach the kept network.
- The search was changed once, after the results of a first version had been
  seen. That version let local and central training each choose their own
  network, compared candidates on the spread of their 3 seeds and tried
  learning rates up to 0.003. Local training ended with one hidden layer of
  32 units, central training with two hidden layers and without calendar
  features, although these networks differ by 1% or less within each way of
  training (step 2). The plan compares ways of training with one network, so
  the search got its present form before the final run. The same change made
  the linear model and the network without calendar features candidates that
  cannot be kept, and added the learning rate 0.01. The 468 trainings that
  both versions share gave exactly the same errors, and so did all 750
  trainings when the final run was repeated.

Every training runs on one thread, so the number of processes does not change
the result. The versions of the libraries are in
`results/model_selection/environment.json`.

## Tests

```bash
pytest
```

The tests in `tests/test_dataset.py` check the prepared dataset itself: the
number of households per type and role, 35,136 values per household, every
value against the reading it was made from, the exclusion rules and the split.
They are skipped as long as `fedload-data prepare` has not run.

`tests/test_settings.py` checks that `configs/model.yaml` holds the settings
that the model search kept: they have to be the ones in
`results/model_selection/`.
