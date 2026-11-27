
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

