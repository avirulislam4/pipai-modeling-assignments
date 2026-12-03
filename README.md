# Projects in Programming & AI (TECH-UB 24), Fall 2026: individual modeling assignments

Avirul Islam

Code and analysis behind the model summary slides for two individual assignments. Every number on the slides is printed by these scripts and saved in each folder's `output/` folder.

| Assignment | Folder | Script |
|---|---|---|
| Modeling: regression (used car prices) | [`regression/`](regression/) | `regression.py` |
| Modeling: decision tree (clinic no-shows) | [`decision_tree/`](decision_tree/) | `decision_tree.py` |

## Run it

```
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python regression/regression.py
python decision_tree/decision_tree.py
```

Each script writes its tables, charts and a full printout (`run_log.txt` when run with output redirected) to its own `output/` folder. Every random step uses `random_state=42`, and the split is `test_size=0.3`, the same settings the class labs use.

---

## Regression: should the dealer buy this car?

**Data.** `used_car_sales.csv`: 240 cars the dealer sold in the last year. Random 70/30 split: 168 training cars and 72 test cars. `auction_lots.csv`: 40 cars from one recent auction, used only to test the buy rule and never to fit.

**Model.** Multiple linear regression (statsmodels OLS) of `Sale_Price` on mileage, age, horsepower, accident (yes = 1) and number of owners, fit on the training cars.

- Full model: `Num_Owners` has p = 0.865, so it does not earn its place. The other four features have p < 0.001.
- v1 drops `Num_Owners`. Adjusted R² goes from 0.869 (full) to 0.870 (v1), so it fits just as well with one fewer feature.

| v1 term | Coefficient | Reading |
|---|---|---|
| Intercept | $21,762 | |
| Mileage_K | −$78 | per 1,000 miles |
| Age_Years | −$1,292 | per year of age |
| Horsepower | +$75 | per horsepower |
| Accident (yes) | −$2,177 | accident on the history report |

**Fit on the 72 test cars**

| | R² | Typical error (RMSE) |
|---|---|---|
| Baseline: training average, $25,851 for every car | −0.01 | $6,494 |
| v1 regression | 0.82 | $2,716 |

**Decision on the 40 auction lots.** Rule: buy if auction price + $1,500 < predicted sale price. Profit per car bought = later sale price − auction price − $1,500.

| Rule | Cars bought | Money-losing cars bought | Total profit |
|---|---|---|---|
| Baseline (predict the average) | 14 | 10 | −$6,000 |
| v1 regression | 17 | 6 | +$15,800 |

The lot-by-lot decisions are in `regression/output/auction_decisions_by_lot.csv`, and the chart is `regression/output/predicted_vs_actual.png`.

---

## Decision tree: should the clinic overbook this slot?

**Data.** `clinic_appointments.csv`: 400 past appointments, 91 of them no-shows (22.8%). Stratified 70/30 split: 280 training appointments (22.9% no-show) and 120 test appointments (22.5% no-show).

**Model.** `DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, class_weight={checked-in: 1, no-show: 2}, random_state=42)`, offered all seven features.

- *Why weight no-shows 2:1?* The cost table makes a missed no-show (an empty slot, −$120) twice as costly as an unneeded overbook (−$60). With a 2:1 weight, a leaf predicts no-show when its no-show rate is above 1/3. That is the break-even point from the dollar table, $120 × p > $60 × (1 − p), the same reasoning as the threshold in the decision tree lab, built into `predict`.
- *Why depth 3 and leaves of at least 5?* These settings came from repeated 5-fold cross-validation on the training appointments only, scored on dollars per appointment (`decision_tree/output/cv_settings_training_only.csv`). Cost-weighted trees of depth 2 to 4 scored about the same and beat unweighted trees. Depth 3 was chosen because it is as good as the rest and still fits on a slide. The test appointments were not used to choose anything.

**What the tree splits on**, from the root: SMS reminder sent? → prior no-shows → lead time (no reminder) or age (reminder sent). Distance, new patient and appointment hour are never used. The tree picture is `decision_tree/output/v1_tree.png`.

**Fit on the 120 test appointments**

| | TN | FP | FN | TP | Accuracy | Precision (no-show) | Recall (no-show) |
|---|---|---|---|---|---|---|---|
| Baseline: everyone shows | 93 | 0 | 27 | 0 | 0.775 | n/a (no no-show predictions) | 0.000 |
| v1 tree | 79 | 14 | 6 | 21 | 0.833 | 0.600 | 0.778 |

v1 training accuracy is 0.857 and test accuracy is 0.833, so the tree did not memorize the training rows.

**Decision rule.** `overbook_decision(appt)` returns "overbook" if v1 predicts a no-show and "hold" otherwise.

| Appointment | Path through the tree | Leaf (training no-show rate) | Decision |
|---|---|---|---|
| D | no SMS → prior no-shows ≥ 1 → lead time > 11.5 days | 20 appts, 90% no-show | overbook |
| E | SMS sent → prior no-shows ≤ 1 → age > 18.5 | 126 appts, 1% no-show | hold |

**Value on the 120 test appointments** (TN $0, FP −$60, FN −$120, TP $0)

| | Total | Per appointment | Per year at 10,000 appointments (assumed) |
|---|---|---|---|
| Baseline: hold every slot | −$3,240 | −$27.00 | −$270,000 |
| v1: overbook when the tree predicts a no-show | −$1,560 | −$13.00 | −$130,000 |

The tree saves $14 per appointment, about $140,000 a year at the assumed 10,000 appointments (roughly 40 per weekday). Change `ANNUAL_VOLUME` in `decision_tree.py` to use the clinic's real volume.
