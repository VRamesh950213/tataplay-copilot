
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

