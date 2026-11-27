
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

