
### 1. Problem framing

| question | answer |
|---|---|
| Decision the prediction drives | Which subscribers get a retention offer before April 2026. |
| Who acts / what changes | The retention desk contacts and offers a deal to flagged subscribers instead of waiting for a closure request. |
| Target column | churned (1 = cancelled in April 2026) |
| Number, category or absent? | A category: binary classification (stays / churns); the model also outputs a probability. |
| Cost of a wrong prediction | Missed churner: INR 1,200 lost revenue. Needless offer: INR 300. |

Class balance: 514 of 2,400 subscribers churned (21.42%).


### 2. Modelling table, split and leakage

recency_days is missing for 76 subscribers (no successful recharge). 12 numeric + 4 categorical features: tenure_months, age, add_on_count, monthly_recharge_inr, hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched, support_calls_90d, n_success_6m, n_failed_6m, recency_days, city, plan_id, payment_mode, auto_renew.

| set | rows | churners |
|---|---|---|
| train | 1,440 | 308 |
| validation | 480 | 103 |
| test | 480 | 103 |

**Train** fits every preprocessing step and model; **validation** compares models and picks the alert threshold; the **test** set is touched exactly once, at the very end, to report the final performance of the already-chosen model and threshold.

Columns that do not exist at prediction time: **closure_request_logged** (recorded while the subscriber is leaving, inside the label window) and **next_cycle_recharge_inr** (known only after the next cycle completes, and blank for every churner). Neither is a feature in any model below.

| random forest, validation | accuracy | churn F1 |
|---|---|---|
| with the two leaky columns | 0.9833 | 0.9612 |
| without (honest) | 0.8229 | 0.5143 |

The leaky score is not a model you could ship because both columns are consequences of the very event we want to predict, so at prediction time they would be unavailable (or already reveal the answer). The honest score is the one that will hold on real, future subscribers.


### 3. Preprocessing fitted on training rows only

| item | value |
|---|---|
| output columns | 31.0000 |
| median age learned by imputer (train) | 38.0000 |
| mean tenure_months learned by scaler (train) | 22.6528 |
| mean tenure_months, full data | 22.4600 |
| missing values after transform (train and validation) | 0.0000 |

The two tenure means differ because the scaler only saw the 1,440 training rows, a random subset of the 2,400; using the full-data mean would let validation/test rows influence preprocessing.


### 4. Baseline, simple models and overfitting (validation set)

| model | val accuracy | val precision | val recall | val F1 | train accuracy |
|---|---|---|---|---|---|
| majority class (always stays) | 0.7854 | 0.0000 | 0.0000 | 0.0000 | 0.7861 |
| logistic regression | 0.8333 | 0.6456 | 0.4951 | 0.5604 | 0.8333 |
| decision tree (unrestricted) | 0.7500 | 0.4286 | 0.4951 | 0.4595 | 1.0000 |
| random forest (default) | 0.8229 | 0.6250 | 0.4369 | 0.5143 | 1.0000 |

| max_depth | train accuracy | validation F1 |
|---|---|---|
| 1 | 0.8146 | 0.4339 |
| 2 | 0.8319 | 0.4129 |
| 3 | 0.8389 | 0.4076 |
| 4 | 0.8438 | 0.4217 |
| 5 | 0.8625 | 0.5288 |
| 6 | 0.8826 | 0.5446 |
| 7 | 0.9076 | 0.4880 |
| 8 | 0.9243 | 0.4893 |
| 9 | 0.9437 | 0.4679 |
| 10 | 0.9569 | 0.4404 |

Best validation F1 is at depth 6. The widening gap between rising training accuracy and falling validation F1 shows the tree is memorising training rows (including noise) rather than learning patterns that transfer. A greedy tree always takes the locally best split and keeps splitting until leaves are pure, so with enough depth it can isolate individual rows.


### 5. Tuning with 5-fold stratified cross-validation (training rows only)

| model | combinations | model fits (x5 folds) | best params | best mean CV F1 | std of CV F1 |
|---|---|---|---|---|---|
| logistic regression | 5 | 25 | {'C': 100} | 0.5073 | 0.0352 |
| random forest | 45 | 225 | {'max_depth': 8, 'max_features': 5, 'n_estimators': 100} | 0.4385 | 0.0614 |

The logistic regression is more consistent across folds (smaller std). That matters because a model whose score swings between folds may swing just as much on next month's subscribers, so its single validation number is less trustworthy.


### 6. Alert threshold chosen by cost on validation, then one test evaluation

Validation cost curves (cost in INR):

| threshold | logistic regression | random forest |
|---|---|---|
| 0.1000 | 65,400 | 76,800 |
| 0.1500 | 61,200 | 63,600 |
| 0.2000 | 56,400 | 55,800 |
| 0.2500 | 60,600 | 54,300 |
| 0.3000 | 61,500 | 53,100 |
| 0.3500 | 62,400 | 58,800 |
| 0.4000 | 63,900 | 58,200 |
| 0.4500 | 66,600 | 66,000 |
| 0.5000 | 72,300 | 75,600 |
| 0.5500 | 75,300 | 89,700 |
| 0.6000 | 79,500 | 100,500 |
| 0.6500 | 80,400 | 107,100 |
| 0.7000 | 85,800 | 109,200 |
| 0.7500 | 88,500 | 118,800 |
| 0.8000 | 91,800 | 122,400 |
| 0.8500 | 98,400 | 122,400 |
| 0.9000 | 109,200 | 123,600 |

| model | cheapest validation threshold | validation cost INR |
|---|---|---|
| logistic regression | 0.2000 | 56,400 |
| random forest | 0.3000 | 53,100 |

Test set (used once, with each model's validation-chosen threshold):

| model | threshold | TN | FP | FN | TP | precision | recall | F1 | cost INR |
|---|---|---|---|---|---|---|---|---|---|
| logistic regression | 0.2000 | 275 | 102 | 17 | 86 | 0.4574 | 0.8350 | 0.5911 | 51,000 |
| random forest | 0.3000 | 310 | 67 | 29 | 74 | 0.5248 | 0.7184 | 0.6066 | 54,900 |
| policy: no action |  |  |  | 103 | 0 |  |  |  | 123,600 |
| policy: offer everybody |  |  | 377 | 0 | 103 |  |  |  | 113,100 |

**Model choice.** I select the random forest because it has the lower validation cost (INR 53,100 vs INR 56,400), which is the criterion, not the test result. It captures non-linear patterns (for example call counts combined with payment mode) that a linear model misses. The price is explainability: the retention desk gets feature importances rather than signed coefficients, so I would pair it with plain-language reason codes. Because the cost curve is flat, the accuracy gain is modest but consistent with the lower cost.

Selected model on test: cost INR 54,900 (44% of the no-action cost, bar <= 60%), recall 0.718 (bar >= 0.55), F1 0.607 (bar >= 0.50). All three bars met: True.


### 7. Explanation, persistence and scoring

Top-5 random forest feature importances:

| feature | importance | business reading |
|---|---|---|
| num__support_calls_90d | 0.1961 | more support calls signal unresolved frustration, so higher churn risk |
| num__recency_days | 0.0906 | the longer since the last successful recharge, the more the subscriber is drifting away |
| num__tenure_months | 0.0818 | newer subscribers have weaker habits and leave more often |
| num__n_success_6m | 0.0786 | fewer successful recharges means weaker payment habit |
| num__hd_hours_per_week | 0.0668 | contributes to separating leavers from stayers |

Logistic regression coefficients (on standardised features):

| feature | coefficient | sign | business reading |
|---|---|---|---|
| num__support_calls_90d | 1.0747 | positive | more support calls signal unresolved frustration, so higher churn risk |
| num__tenure_months | -0.5112 | negative | newer subscribers have weaker habits and leave more often |
| num__n_failed_6m | 0.2111 | positive | repeated failed payments create friction and involuntary churn |
| num__recency_days | 0.2727 | positive | the longer since the last successful recharge, the more the subscriber is drifting away |

Saved outputs/churn_model.joblib (random forest, threshold 0.3); the reloaded model reproduces the original test probabilities and predictions exactly: True. outputs/test_scores.csv has 480 rows (subscriber_id, churn_probability, churned).

**No leakage statement.** No imputer, scaler, encoder or threshold search saw test rows. Order of use: (1) train rows: fit preprocessing, models and cross-validated grids; (2) validation rows: compare models and choose each model's cost-optimal threshold; (3) test rows: scored once, at the end, with the already-fixed model and threshold.

