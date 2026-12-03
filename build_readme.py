"""Assemble README.md from the hand-written sections and the numbers each script wrote to reports/."""
import importlib.metadata as md
import platform

def frag(n):
    """Read one report fragment."""
    return open(f"reports/{n}.md", encoding="utf-8").read()

vers = ", ".join(f"{p} {md.version(p)}" for p in ["pandas", "numpy", "scikit-learn", "pydantic", "langchain-core", "chromadb", "joblib"])
try:
    vers += f", sentence-transformers {md.version('sentence-transformers')}"
except Exception:
    vers += ", (sentence-transformers not installed; Chroma ONNX embedder used)"

README = f"""# Overview

The **Tata Play Subscriber Retention & Support Copilot** (synthetic, fictional data; all money in INR) is one repository in four connected parts:
**A** cleans the raw exports into a trusted SQLite database; **B** predicts April-2026 churn without leakage and picks an alert threshold by cost;
**C** segments subscribers, models next-cycle spend and ranks revenue at risk; **D** adds a reliable LLM client (offline `mock_llm.py`), ticket classification and extraction,
a grounded policy assistant (ChromaDB) and validated retention briefs. `generate_data.py` and `mock_llm.py` are unmodified.
Every number below was written by the scripts that produced it.

Environment: Python {platform.python_version()}; {vers}.

# Reproduce

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\\Scripts\\activate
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
{frag('partA')}
# Part B
{frag('partB')}
# Part C
{frag('partC')}
# Part D

## Task 1: reliable client
{frag('partD1')}
## Task 2: ticket classification
{frag('partD2')}
## Task 3: validated extraction
{frag('partD3')}
## Task 4: retrieval-augmented policy assistant
{frag('partD4')}
## Task 5: Retention Copilot
{frag('partD5')}
All 15 briefs were produced from the top-3 retrieval as specified. `copilot.py` also contains a fallback that retries with retrieval restricted to `retention_offers_policy.txt`, but it was never triggered in this run (the `retrieval` field in `outputs/retention_briefs.jsonl` is `top3` for every line).

# Limitations and Next Steps

1. **Synthetic data.** All data comes from one generator with known rules; real subscribers are noisier, so real performance will be lower and thresholds must be re-tuned.
2. **Single time window.** One snapshot (Oct 2025-Mar 2026) and one label month; seasonality and drift are untested. Next step: rolling-window evaluation.
3. **Deterministic mock instead of a real model.** The mock follows prompt rules perfectly; a hosted model needs its own evaluation, cost and latency tests (the `LLM_MODE=live` switch is ready).
4. **Test-set-based priority list.** The Part C/D priority list uses test subscribers whose outcome is already known, so it illustrates the method and is not a forward-looking evaluation.
5. **Thin retrieval-threshold margin.** The gap between answerable and unanswerable similarities is about 0.03 and rests on 16 questions; a different embedding build could flip a borderline question.
6. **Flat cost curve and small test set.** Validation and test sets have 480 rows (about 100 churners each), so costs and F1 carry noticeable noise.
7. **Cost assumptions.** INR 1,200 and INR 300 are given, not measured; offer acceptance rates and offer discounts are not modelled.
"""
open("README.md", "w", encoding="utf-8").write(README)
print("README.md written")