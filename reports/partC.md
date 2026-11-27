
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

