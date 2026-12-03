# Overview

The **Tata Play Subscriber Retention & Support Copilot** (synthetic, fictional data; all money in INR) is one repository in four connected parts:
**A** cleans the raw exports into a trusted SQLite database; **B** predicts April-2026 churn without leakage and picks an alert threshold by cost;
**C** segments subscribers, models next-cycle spend and ranks revenue at risk; **D** adds a reliable LLM client (offline `mock_llm.py`), ticket classification and extraction,
a grounded policy assistant (ChromaDB) and validated retention briefs. `generate_data.py` and `mock_llm.py` are unmodified.
Every number below was written by the scripts that produced it.

Environment: Python 3.12.10; pandas 3.1.1, numpy 2.4.6, scikit-learn 1.9.1, pydantic 2.14.4, langchain-core 1.8.4, chromadb 1.5.9, joblib 1.6.0, sentence-transformers 6.3.0.

# Reproduce

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python generate_data.py
python part_a.py
python part_b.py
python part_c.py
python d1_client_demo.py
python d2_classify.py
python d3_extract.py
python d4_rag.py
python copilot.py
```
`python build_readme.py` regenerates this README from the numbers the scripts wrote. The embedding model (about 90 MB) downloads once on first use.

# Part A

### Audit: raw subscribers.csv

Shape: 2,415 rows x 17 columns.

| index | dtype | missing | missing_pct |
|---|---|---|---|
| subscriber_id | str | 0 | 0.0000 |
| city | str | 0 | 0.0000 |
| plan_id | str | 0 | 0.0000 |
| tenure_months | int64 | 0 | 0.0000 |
| age | float64 | 99 | 4.1000 |
| payment_mode | str | 116 | 4.8000 |
| auto_renew | str | 0 | 0.0000 |
| add_on_count | int64 | 0 | 0.0000 |
| monthly_recharge_inr | int64 | 0 | 0.0000 |
| hours_watched_per_week | float64 | 0 | 0.0000 |
| hd_hours_per_week | float64 | 0 | 0.0000 |
| sports_hours_per_week | float64 | 0 | 0.0000 |
| channels_watched | int64 | 0 | 0.0000 |
| support_calls_90d | int64 | 0 | 0.0000 |
| closure_request_logged | str | 0 | 0.0000 |
| next_cycle_recharge_inr | float64 | 516 | 21.3700 |
| churned | int64 | 0 | 0.0000 |


### Audit: raw recharges.csv

Shape: 13,055 rows x 6 columns.

| index | dtype | missing | missing_pct |
|---|---|---|---|
| recharge_id | str | 0 | 0.0000 |
| subscriber_id | str | 0 | 0.0000 |
| recharge_date | str | 0 | 0.0000 |
| amount_inr | str | 0 | 0.0000 |
| status | str | 0 | 0.0000 |
| channel | str | 0 | 0.0000 |


### Audit figures

| item | value |
|---|---|
| subscribers: rows | 2,415 |
| subscribers: exact duplicate rows | 15 |
| subscribers: distinct subscriber_id | 2,400 |
| subscribers: blank age | 99 |
| subscribers: age outside 10-100 | 6 |
| subscribers: blank payment_mode | 116 |
| subscribers: distinct raw city spellings | 22 |
| subscribers: distinct raw auto_renew spellings | 6 |
| subscribers: blank next_cycle_recharge_inr | 516 |
| recharges: rows | 13,055 |
| recharges: exact duplicate rows | 60 |
| recharges: distinct recharge_id | 12,995 |
| recharges: amount_inr not plain numbers | 366 |
| recharges: distinct raw status spellings | 6 |
| recharges: subscriber_id not in subscribers.csv | 10 |


### Cleaning rules and how much each changed

| table | rule | values/rows changed |
|---|---|---|
| subscribers | drop exact duplicate rows | 15 |
| subscribers | city: trim, ignore case, map Bangalore/Bombay/Madras/Calcutta/New Delhi/Hyd to the 7 canonical cities | 892 |
| subscribers | auto_renew: Y/yes -> Yes, N/no -> No | 695 |
| subscribers | age outside 10-100 -> missing | 6 |
| recharges | drop exact duplicate rows | 60 |
| recharges | drop rows whose subscriber does not exist | 10 |
| recharges | status lower-cased | 5,099 |
| recharges | amount_inr text (e.g. 'INR 498') rebuilt as the subscriber's monthly_recharge_inr | 364 |
| recharges | recharge_date parsed to date (stored as ISO yyyy-mm-dd) | 12,985 |

**No missing value was filled in Part A** (blank age, payment_mode, next_cycle_recharge_inr stay blank; impossible ages became missing, not a guess). Imputation happens inside the Part B pipeline, after the split and fitted on training rows only, so no validation or test row can influence an imputed value.


### Cleaned results

City counts: Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156.

auto_renew: No 1,355, Yes 1,045. Remaining missing age: 104; missing payment_mode: 114.

Subscribers after cleaning: 2,400; churned: 514 (21.42%).

Recharge status counts: success 11,442, failed 1,422, pending 121. Rows after cleaning: 12,985. Total successful recharge amount: INR 6,457,573.


### Q1: revenue by plan (successful recharges)

| plan_name | revenue_inr | avg_recharge_inr | n_subscribers |
|---|---|---|---|
| Premium | 1,471,199 | 860.3503 | 339 |
| Standard | 1,323,622 | 492.6022 | 559 |
| Standard HD | 1,283,471 | 645.6092 | 407 |
| Premium Plus | 1,262,398 | 1,075.2964 | 228 |
| Basic | 782,554 | 326.6085 | 493 |
| Basic Lite | 334,329 | 224.8346 | 298 |

Pandas groupby confirmation for Premium: sum 1,471,199, mean 860.35, distinct subscribers 339 - identical to the SQL row.


### Q2: subscribers who never successfully recharged

76 subscribers, of whom 68 have tenure_months = 0. First rows:

| subscriber_id | tenure_months |
|---|---|
| TP00023 | 0 |
| TP00030 | 0 |
| TP00054 | 0 |
| TP00056 | 0 |
| TP00061 | 0 |

An INNER JOIN keeps only subscribers that have at least one matching successful recharge row, so a subscriber with none has no partner row and is silently dropped. Revenue reports would then look complete while hiding exactly the accounts that never paid.


### Q3: ranking within a city

Subscribers with RANK() = 1 per city, and the number with ROW_NUMBER() = 1:

| city | rank1_subscribers | row_number_1 |
|---|---|---|
| Bengaluru | 10 | 1 |
| Chennai | 10 | 1 |
| Delhi | 5 | 1 |
| Hyderabad | 5 | 1 |
| Kolkata | 2 | 1 |
| Mumbai | 6 | 1 |
| Pune | 4 | 1 |

Kolkata, first four rows:

| subscriber_id | city | total | rnk | drnk | rn |
|---|---|---|---|---|---|
| TP00074 | Kolkata | 6,876 | 1 | 1 | 1 |
| TP00917 | Kolkata | 6,876 | 1 | 1 | 2 |
| TP00143 | Kolkata | 6,582 | 3 | 2 | 3 |
| TP01355 | Kolkata | 6,582 | 3 | 2 | 4 |

For "the top spender per city" I would use ROW_NUMBER() = 1, because it returns exactly one row per city, whereas RANK() and DENSE_RANK() return every tied subscriber (for example two in Kolkata, ten in Bengaluru), giving a list that is longer than one per city.


### Q4: running total for TP00010

| recharge_id | recharge_date | amount_inr | running_total |
|---|---|---|---|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

5 rows; the running total ends at 2,490.


# Part B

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


# Part C

### 1. K-means on tenure, weekly hours and monthly recharge

| K | inertia | silhouette |
|---|---|---|
| 2 | 3,728.2189 | 0.4199 |
| 3 | 2,812.9584 | 0.3464 |
| 4 | 2,193.9332 | 0.3400 |
| 5 | 1,781.0921 | 0.3434 |
| 6 | 1,502.4758 | 0.3440 |
| 7 | 1,292.8304 | 0.3638 |
| 8 | 1,191.4169 | 0.3355 |

**Chosen K = 4.** The elbow flattens after K=4 (the drop from 3 to 4 is large, later drops are smaller), silhouette is about the same (0.34) for K=3, 4 and 5, so it cannot separate them, and four segments map to four distinct, actionable business groups (premium heavy viewers, at-risk newcomers and two mid-value groups), whereas K=3 merges groups and K=5 adds a hard-to-act-on split.

K=8 always has lower inertia than K=2 because more centroids can only sit closer to the points, so inertia falls with K whatever the structure; K=2 has the best silhouette here because the data split most cleanly into just two broad blobs. Neither fact alone picks K: inertia always favours more clusters and silhouette favours the coarsest split, so we balance both with business interpretability.


### 2. Segment profile, names and a new subscriber

| cluster | size | mean_tenure | mean_hours | mean_monthly_recharge | churn_rate | segment_name | recommended_action |
|---|---|---|---|---|---|---|---|
| 0 | 593 | 23.5835 | 7.0771 | 301.3255 | 0.2243 | Budget Steady | Keep cheap and stable: avoid price shocks, offer a low-cost upgrade path. |
| 1 | 543 | 34.1621 | 22.2389 | 559.7274 | 0.1344 | Core Family | Grow: bundle family add-on packs and nudge towards auto-renew. |
| 2 | 480 | 34.2021 | 33.6390 | 942.3229 | 0.1062 | Premium | Protect: priority support, early access to HD/sports add-ons, no discounts needed. |
| 3 | 784 | 6.3163 | 14.8508 | 513.5077 | 0.3278 | At-Risk | Intervene early: onboarding calls, auto-renew setup and a retention offer for those with high churn probability. |

Cluster numbers are only labels with no order or meaning (a re-run could number the same groups differently); the names carry the meaning. Premium = highest mean monthly recharge; At-Risk = highest churn rate. The churn label was used only to describe segments, never to build them.

New subscriber (tenure 4, 15 h/week, INR 520), scaled: [-1.2063, -0.3226, -0.1429]. Hand-computed Euclidean distances to the centroids:

| cluster | segment | distance |
|---|---|---|
| 0 | Budget Steady | 1.7083 |
| 1 | Core Family | 2.0937 |
| 2 | Premium | 3.1170 |
| 3 | At-Risk | 0.1529 |

Nearest centroid: cluster 3 (At-Risk) at distance 0.153; kmeans.predict agrees (3).


### 3. Collinearity and the spend model

| index | hours_watched_per_week | hd_hours_per_week | sports_hours_per_week | channels_watched |
|---|---|---|---|---|
| hours_watched_per_week | 1.0000 | 0.9790 | 0.9470 | 0.9380 |
| hd_hours_per_week | 0.9790 | 1.0000 | 0.9270 | 0.9210 |
| sports_hours_per_week | 0.9470 | 0.9270 | 1.0000 | 0.8910 |
| channels_watched | 0.9380 | 0.9210 | 0.8910 | 1.0000 |

Pairs with |correlation| > 0.9: hours_watched_per_week - hd_hours_per_week: 0.979; hours_watched_per_week - sports_hours_per_week: 0.947; hours_watched_per_week - channels_watched: 0.938; hd_hours_per_week - sports_hours_per_week: 0.927; hd_hours_per_week - channels_watched: 0.921.

Subscribers with churned = 0: 1,886; train 1,508 / test 378.

| model | best alpha | CV R2 | test R2 | test MAE | test RMSE |
|---|---|---|---|---|---|
| LinearRegression |  | 0.9941 | 0.9930 | 20.1567 | 24.7015 |
| Ridge | 0.0100 | 0.9941 | 0.9930 | 20.1564 | 24.7010 |
| Lasso | 0.1000 | 0.9941 | 0.9930 | 20.1135 | 24.6488 |

Lasso coefficients (standardised): monthly_recharge_inr 269.600, tenure_months 0.000, hours_watched_per_week -0.000, hd_hours_per_week 30.980, sports_hours_per_week 23.867, channels_watched 0.000, support_calls_90d -0.931. Exactly zero: tenure_months, hours_watched_per_week, channels_watched.

Lasso's L1 penalty charges for every non-zero coefficient, so when several features carry almost the same information (hours, HD, sports, channels move together) it keeps one that does the job and shrinks the redundant ones to exactly zero because they add penalty without adding new signal.

| subsample k | LinearRegression coef (hours) | Ridge(alpha=30) coef (hours) |
|---|---|---|
| 0 | -5.7315 | 13.2598 |
| 1 | -1.7122 | 15.5537 |
| 2 | -4.8386 | 13.5812 |
| 3 | -7.7364 | 13.0237 |
| 4 | -4.7335 | 13.7861 |

Population standard deviation (np.std, ddof=0) of the hours_watched_per_week coefficient across the five 80% subsamples: LinearRegression 1.945 vs Ridge(alpha=30) 0.896. With correlated features, ordinary least squares can swap weight between near-duplicate columns from sample to sample, so a single coefficient is unstable and should not be read as 'the effect of hours'; predictions stay accurate while individual coefficients wander. Ridge shrinks and shares the weight, which stabilises them.


### 4. Revenue at risk (test subscribers)

| subscriber_id | churn_probability | predicted_next_recharge_inr | revenue_at_risk_inr | segment_name | churned |
|---|---|---|---|---|---|
| TP00798 | 0.8176 | 973.5548 | 795.9951 | Premium | 1 |
| TP02346 | 0.7270 | 1,012.0645 | 735.7946 | Premium | 1 |
| TP02228 | 0.5828 | 1,194.0957 | 695.8871 | Premium | 1 |
| TP00923 | 0.5319 | 1,298.7585 | 690.8124 | Premium | 1 |
| TP00986 | 0.7046 | 908.6574 | 640.1950 | At-Risk | 1 |
| TP00453 | 0.5758 | 1,037.0718 | 597.1519 | At-Risk | 1 |
| TP00061 | 0.6887 | 866.3872 | 596.6685 | At-Risk | 1 |
| TP01620 | 0.6533 | 893.3945 | 583.6329 | At-Risk | 1 |
| TP00188 | 0.6572 | 784.0902 | 515.3252 | Core Family | 1 |
| TP02317 | 0.4429 | 1,116.0448 | 494.2714 | Premium | 1 |
| TP01548 | 0.3662 | 1,320.7460 | 483.7138 | Premium | 0 |
| TP01015 | 0.4021 | 1,195.1264 | 480.6040 | Premium | 0 |
| TP00834 | 0.6513 | 726.8224 | 473.3720 | At-Risk | 1 |
| TP00447 | 0.4435 | 1,059.2481 | 469.7611 | At-Risk | 0 |
| TP02113 | 0.7454 | 621.5925 | 463.3457 | Core Family | 1 |

Sum of revenue at risk over the 15: INR 8,717; 12 of the 15 actually churned (base rate about 21%).

This list is built from test-set subscribers whose outcome is already known, so it illustrates the method and is not a forward-looking evaluation.


# Part D

## Task 1: reliable client

### (a) Error handling

No Authorization header -> status 401; wrong URL -> status 404; call_llm with an empty messages list -> LLMError raised without retry (HTTP 400: {"error": {"message": "Request...). 400, 401 and 404 are never retried.


### (b) Truncation

max_tokens=3 -> finish_reason = 'length' (call_llm prints a warning to stderr when this happens).


### (c) The model has no memory

Alone: 'I do not know your name.'. With the earlier turn included in the messages list: 'Your name is Asha.'. The model only knows what is in the list we send each time.


### (d) Rate limits and retry

30 simple calls after a reset: 3 rate-limited (429) responses recovered by retry, 33 calls to post in total.


### Live mode

By default every call goes to the offline mock. Setting the environment variable `LLM_MODE=live` makes the same `call_llm` use `requests.post` against the real endpoint, with the key read from `LLM_API_KEY` (optional `LLM_URL`, `LLM_MODEL`). Keep the key in a `.env` file listed in `.gitignore`; no key is in the code. No live call is made in this project.


## Task 2: ticket classification

### Classification results (146 readable tickets)

| prompt | valid labels | of | correct | accuracy | rate limits recovered |
|---|---|---|---|---|---|
| weak | 0 | 146 | 0 | 0.00% | 18 |
| strong zero-shot | 146 | 146 | 123 | 84.25% | 18 |
| few-shot (13 examples) | 146 | 146 | 142 | 97.26% | 18 |


### Tickets the few-shot prompt still gets wrong

| ticket_id | text | true_category | few_shot |
|---|---|---|---|
| T0041 | Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan. | plan_change | billing |
| T0094 | I want to cancel my subscription because the picture keeps freezing. | cancellation | signal |
| T0110 | Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night. | signal | cancellation |
| T0136 | Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help. | signal | cancellation |

What they have in common: each mentions two intents (for example a cancellation reason that is really a signal fault), and a keyword-driven model is pulled to the secondary topic. Fix: add few-shot examples of mixed tickets whose label is the main request, and state in the prompt that the label is the customer's primary requested action, not the cause they mention.

Chain-of-thought is worth its extra tokens when the label needs multi-step reasoning (conflicting signals, policy rules, arithmetic). Here it is not needed because the task is a single-step choice among four labels and the few-shot examples already reach about 97%, while reasoning would cost more tokens per ticket.


## Task 3: validated extraction

### What Pydantic does

| input | result | detail |
|---|---|---|
| urgency='3' (string) | accepted | urgency converted to 3 (int) |
| urgency=9 | ValidationError | field=urgency, type=less_than_equal |
| category='refund' | ValidationError | field=category, type=literal_error |


### Extraction run (150 tickets, file order)

| item | value |
|---|---|
| valid on first attempt | 118 |
| valid after retry | 28 |
| manual_review | 4 |
| first-attempt failures | 32 |
| rate-limited responses recovered | 23 |
| valid records with wants_refund true | 31 |
| valid records with null subscriber_id | 75 |

First-attempt failure kinds:

| kind | count |
|---|---|
| not valid JSON: chatty prose | 12 |
| valid JSON, category outside list | 10 |
| valid JSON, urgency out of range | 6 |
| not valid JSON: unreadable ticket | 4 |

In production a `manual_review` ticket would not crash or block the queue: it goes to a human review queue (with the raw text, the model's last reply and the validation errors), the subscriber receives a normal acknowledgement, and the case is counted so recurring failure types can be used to improve the prompt or schema.


## Task 4: retrieval-augmented policy assistant

### (a)-(b) Chunking and store

Chunks per file (size 400, overlap 60): cancellation_policy.txt 2, plan_change_policy.txt 3, recharge_and_refund_policy.txt 3, retention_offers_policy.txt 3, technical_support_policy.txt 2. Total 13.

Embedding function used: **SentenceTransformerEmbeddingFunction (all-MiniLM-L6-v2)**; in-memory `chromadb.Client()`, cosine distance, similarity = 1 - distance.

Sanity check of the cosine setting: querying with the exact text of a stored chunk gives top similarity 1.000 (about 1.0 expected).


### (c) Retrieval evaluation

| item | value |
|---|---|
| answerable: correct file in top 3 | 12 of 12 |
| answerable: top-1 file correct | 12 of 12 |
| answerable top-1 similarity range | 0.334 to 0.637 (mean 0.514) |
| unanswerable top-1 similarities | 0.069, -0.047, 0.295, 0.304 |
| keyword baseline top-1 correct | 9 of 12 |

Meaning-based search beats keyword matching because embeddings match paraphrases ('top-up' vs 'recharge', 'cheaper pack' vs 'downgrade') that share few literal words with the policy text, while keyword overlap is dominated by common words and ties. The unanswerable question closest to looking answerable is "Is international roaming available on the mobile app?" (similarity 0.304), because it shares topic vocabulary (subscription/discount/app) with policy text even though no policy covers it.


### (d) Calibrated threshold and grounded answers

Rejection threshold = midpoint of lowest answerable (0.334) and highest unanswerable (0.304) top-1 similarity = **0.319**. Honest margin: the window between the two ranges is only 0.030 wide, so it is thin; a different embedding build could move a borderline question across the line, and any such flip should be reported rather than hidden. Twelve+four questions are also a tiny calibration sample.

| item | value |
|---|---|
| grounded answers containing the expected fact (12 answerable) | 12 of 12 |
| unanswerable questions given the exact fallback sentence | 4 of 4 |
| distinct ungrounded answers over 16 questions | 1 |

Every ungrounded answer is the same confident invention: "As of my last update, this is usually processed within 3 working days and the fee is typically INR 500.". Grounding plus a threshold replaces that with source-based answers or an honest refusal.

Threshold flips (answerable refused or unanswerable answered): none.


### (e) Chunk size matters

| size / overlap | chunks | expected fact in top-3 chunks | grounded answers containing fact |
|---|---|---|---|
| 400 / 60 | 13 | 12 of 12 | 12 of 12 |
| 200 / 30 | 25 | 11 of 12 | 8 of 12 |

(For 200/30 the grounded count above calls the model on the retrieved chunks without the threshold; with the 0.32 threshold applied it is 8 of 12.)

Smaller chunks cut sentences and facts apart, so the sentence that holds the answer (or its key number) can be split across two chunks, and a fragment alone is often not retrieved or not enough for the model to answer. A chunk must be large enough to keep a whole policy sentence together, with overlap only partly rescuing the cut.


## Task 5: Retention Copilot

### Retention briefs

Valid and consistent briefs: 15 of 15. Each brief's probability was re-scored from SQLite with the saved model and agrees with outputs/retention_priority.csv to 4 decimals.

Per risk band: High 14, Medium 1.

| recommended_action | briefs |
|---|---|
| Offer a free add-on pack for 2 months. | 6 |
| Offer an auto-renew setup call and a 7 day grace extension. | 4 |
| Offer a loyalty discount of 15 percent on the next three recharges. | 4 |
| No retention offer applies; keep monitoring the account. | 1 |

Rule check (from retention_offers_policy.txt): High with >= 3 failed recharges -> setup call + 7 day grace; else High with tenure >= 12 -> 15 percent loyalty discount; else High -> free add-on pack for 2 months; Medium/Low -> no offer.

| subscriber_id | churn_probability | risk_band | tenure | failed_6m | recommended_action | policy_source | follows rule |
|---|---|---|---|---|---|---|---|
| TP00798 | 0.8176 | High | 13 | 3 | Offer an auto-renew setup call and a 7 day grace extension. | retention_offers_policy.txt | True |
| TP02346 | 0.7270 | High | 52 | 4 | Offer an auto-renew setup call and a 7 day grace extension. | retention_offers_policy.txt | True |
| TP02228 | 0.5828 | High | 22 | 1 | Offer a loyalty discount of 15 percent on the next three recharges. | retention_offers_policy.txt | True |
| TP00923 | 0.5319 | High | 46 | 1 | Offer a loyalty discount of 15 percent on the next three recharges. | retention_offers_policy.txt | True |
| TP00986 | 0.7046 | High | 0 | 0 | Offer a free add-on pack for 2 months. | retention_offers_policy.txt | True |
| TP00453 | 0.5758 | High | 6 | 1 | Offer a free add-on pack for 2 months. | retention_offers_policy.txt | True |
| TP00061 | 0.6887 | High | 0 | 0 | Offer a free add-on pack for 2 months. | retention_offers_policy.txt | True |
| TP01620 | 0.6533 | High | 5 | 1 | Offer a free add-on pack for 2 months. | retention_offers_policy.txt | True |
| TP00188 | 0.6572 | High | 38 | 3 | Offer an auto-renew setup call and a 7 day grace extension. | retention_offers_policy.txt | True |
| TP02317 | 0.4429 | High | 34 | 2 | Offer a loyalty discount of 15 percent on the next three recharges. | retention_offers_policy.txt | True |
| TP01548 | 0.3662 | Medium | 34 | 2 | No retention offer applies; keep monitoring the account. | retention_offers_policy.txt | True |
| TP01015 | 0.4021 | High | 16 | 2 | Offer a loyalty discount of 15 percent on the next three recharges. | retention_offers_policy.txt | True |
| TP00834 | 0.6513 | High | 10 | 2 | Offer a free add-on pack for 2 months. | retention_offers_policy.txt | True |
| TP00447 | 0.4435 | High | 1 | 0 | Offer a free add-on pack for 2 months. | retention_offers_policy.txt | True |
| TP02113 | 0.7454 | High | 50 | 3 | Offer an auto-renew setup call and a 7 day grace extension. | retention_offers_policy.txt | True |


All 15 briefs were produced from the top-3 retrieval as specified. `copilot.py` also contains a fallback that retries with retrieval restricted to `retention_offers_policy.txt`, but it was never triggered in this run (the `retrieval` field in `outputs/retention_briefs.jsonl` is `top3` for every line).

# Limitations and Next Steps

1. **Synthetic data.** All data comes from one generator with known rules; real subscribers are noisier, so real performance will be lower and thresholds must be re-tuned.
2. **Single time window.** One snapshot (Oct 2025-Mar 2026) and one label month; seasonality and drift are untested. Next step: rolling-window evaluation.
3. **Deterministic mock instead of a real model.** The mock follows prompt rules perfectly; a hosted model needs its own evaluation, cost and latency tests (the `LLM_MODE=live` switch is ready).
4. **Test-set-based priority list.** The Part C/D priority list uses test subscribers whose outcome is already known, so it illustrates the method and is not a forward-looking evaluation.
5. **Thin retrieval-threshold margin.** The gap between answerable and unanswerable similarities is about 0.03 and rests on 16 questions; a different embedding build could flip a borderline question.
6. **Flat cost curve and small test set.** Validation and test sets have 480 rows (about 100 churners each), so costs and F1 carry noticeable noise.
7. **Cost assumptions.** INR 1,200 and INR 300 are given, not measured; offer acceptance rates and offer discounts are not modelled.
