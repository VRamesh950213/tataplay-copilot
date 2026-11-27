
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

