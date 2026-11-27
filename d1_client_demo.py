"""Part D task 1: demonstrations of the client."""
import mock_llm
from llm_client import LLMError, call_llm, reset_stats, stats
from report import Report

R = Report("partD1")
H = {"Authorization": "Bearer test-key", "Content-Type": "application/json"}
P = {"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]}

mock_llm.reset()
s401 = mock_llm.post(mock_llm.URL, headers={"Content-Type": "application/json"}, json=P).status_code
mock_llm.reset()
s404 = mock_llm.post("https://example.com/wrong", headers=H, json=P).status_code
mock_llm.reset()
try:
    call_llm([])
    err = "no error"
except LLMError as e:
    err = f"LLMError raised without retry ({str(e)[:40]}...)"
R.h("(a) Error handling")
R.p(f"No Authorization header -> status {s401}; wrong URL -> status {s404}; call_llm with an empty messages list -> {err}. "
    "400, 401 and 404 are never retried.")
mock_llm.reset()
r = mock_llm.post(mock_llm.URL, headers=H, json={**P, "max_tokens": 3})
R.h("(b) Truncation")
R.p(f"max_tokens=3 -> finish_reason = '{r.json()['choices'][0]['finish_reason']}' (call_llm prints a warning to stderr when this happens).")
mock_llm.reset()
a1 = call_llm([{"role": "user", "content": "What is my name?"}])
a2 = call_llm([{"role": "user", "content": "My name is Asha."}, {"role": "assistant", "content": "Nice to meet you, Asha."},
               {"role": "user", "content": "What is my name?"}])
R.h("(c) The model has no memory")
R.p(f"Alone: '{a1}'. With the earlier turn included in the messages list: '{a2}'. The model only knows what is in the list we send each time.")
mock_llm.reset()
reset_stats()
for _ in range(30):
    call_llm([{"role": "user", "content": "hello"}])
R.h("(d) Rate limits and retry")
R.p(f"30 simple calls after a reset: {stats['rate_limited']} rate-limited (429) responses recovered by retry, {mock_llm._state['calls']} calls to post in total.")
R.h("Live mode")
R.p("By default every call goes to the offline mock. Setting the environment variable `LLM_MODE=live` makes the same `call_llm` use `requests.post` "
    "against the real endpoint, with the key read from `LLM_API_KEY` (optional `LLM_URL`, `LLM_MODEL`). Keep the key in a `.env` file listed in `.gitignore`; no key is in the code. No live call is made in this project.")
R.save()
print("D1 done")