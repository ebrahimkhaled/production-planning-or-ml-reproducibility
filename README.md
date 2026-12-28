# Reproduction materials: Integrated optimization, siloed planning and machine learning in production planning

Code and simulation results for the paper **"Integrated optimization, siloed planning and machine learning in production planning: a factorial simulation study of cost, feasibility and speed"** by
Ebrahim Khaled Ebrahim (ORCID [0009-0006-7839-8778](https://orcid.org/0009-0006-7839-8778)),
Somaia Mohamed Ali ([0009-0002-0940-8451](https://orcid.org/0009-0002-0940-8451)) and
Ahmed El-Kotory ([0009-0000-1485-0768](https://orcid.org/0009-0000-1485-0768)),
Department of Applied Statistics, Faculty of Business, Alexandria University.

The study asks who should make a multi-product, multi-period production plan when demand is random
and the plant has capacity, storage and budget limits:

1. **Integrated planning**: one mixed-integer program (production, inventory, lost sales, capacity,
   storage and budget together), solved by HiGHS to a proven gap of 1% or a 20-second limit.
2. **Siloed planning**: production plans alone against capacity; storage and finance then repair the
   hand-over in turn.
3. **Machine-learning policies**: a random forest and a small neural network trained on past optimal
   plans. Their prediction is used as it is (raw), after the same greedy repair as the siloed
   departments, or in a hybrid where the prediction chooses the setups and a linear program sets the
   quantities.

Plans are compared on cost relative to the integrated plan (on the forecast and on realised demand),
on the share of plans that break a limit, and on computing time. The design is a full factorial of
plant size (4 x 6, 10 x 12, 25 x 24 products by periods), tightness of the limits, demand noise,
training-set size (100, 300, 1,000 past plans) and distribution shift, with three independent
replicates and 100 test plants per cell. A case study uses real weekly demand from the M5 (Walmart)
data on a synthetic plant.

## Contents

| Folder | What it holds |
|---|---|
| `code/` | the data-generating process, the optimisation models, the learners, the simulation driver, the analysis and the case study |
| `results/full/labels/` | past plants with their integrated plans (training data), one file per replicate and cell |
| `results/full/test/` | test plants solved by the integrated model and by the siloed sequence, without and with shift |
| `results/full/ml/` | the learners' plans on the test plants, for every training size and learner |
| `results/full/extra/` | two benchmarks: the integrated model stopped after one second, and the plan made with the realised demand |
| `results/full/ml old rep0/` | replicate 0 of the learners with the simpler lot rule of an earlier code version (quoted once in the paper) |
| `results/m5/` | the case study: training plans, test plans and learner plans for the loose and tight plant |
| `results/pilot/` | the pilot run |
| `results/*_log.txt` | the console logs of the runs |
| `tables/` | the paper's tables (LaTeX), `facts.json` and `m5 facts.json` (every number quoted in the text) and `long results.csv.gz` (one row per plan) |
| `figures/` | the paper's figures (PDF and PNG) |

Every result file is JSON Lines: one line per plant, written as soon as the plant was solved, so a
stopped run resumes where it stopped.

## Software

Python 3.13 with the packages in `requirements.txt` (`pip install -r requirements.txt`). The solver is
HiGHS through `highspy`. The runs used 14 worker processes on a 24-core PC; each worker uses one maths
thread (the scripts set this).

## Run order

Run from the repository root.

```
python code/simulate.py --pilot                 # pilot -> results/pilot/                (~25 min)
python code/simulate.py --reps 0 1 2            # full study -> results/full/             (~10 h)
python code/m5_case.py                          # case study -> results/m5/               (~1.2 h)
python code/analysis.py                         # tables/ and figures/ from the results
python code/text_numbers.py                     # numbers quoted only in the text -> tables/text numbers.txt
```

`simulate.py` runs four stages in order (`labels`, `test`, `ml`, `extra`); one stage can be run alone
with `--stage`. Finished work is skipped, so any command can be stopped and run again. `analysis.py`
reads only `results/`, so the tables and figures can be rebuilt from this deposit without rerunning
the simulation.

**Seeds.** Every plant is drawn from its own seed, a hash of its replicate, cell and index
(`seed_for` in `code/dgp.py`). A test plant with and without shift is the same plant, drawn from the
same seed, and the learners have fixed seeds too. Solver times differ between machines, so plans
that stop at the 20-second limit, and the learners trained on them, can differ slightly in a rerun.

## Case-study data

The M5 data are not redistributed here. Download `sales_train_evaluation.csv` and `calendar.csv` from
the M5 Forecasting competition on Kaggle (<https://www.kaggle.com/competitions/m5-forecasting-accuracy>)
and set the environment variable `M5_DATA` to their folder. The case study uses the weekly unit sales of
FOODS items in store CA_3.

## Licence

Code: MIT licence (`LICENSE`). Results, tables, figures and documentation: CC BY 4.0
(`LICENSE-DATA.txt`).

## Citation

Please cite the paper and this deposit (see `CITATION.cff`).
