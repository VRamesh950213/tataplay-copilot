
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

