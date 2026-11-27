"""Part D task 4: chunking, retrieval evaluation, calibration, grounding, chunk-size experiment."""
import re
import mock_llm
import numpy as np
import pandas as pd
import rag
from report import Report

R = Report("partD4")
ev = pd.read_csv("data/raw/policy_eval.csv").fillna("")
norm = lambda s: " ".join(s.split()).lower()
pol = rag.load_policies()

col, chunks = rag.build_collection(400, 60)
_, emb_name = rag.get_embedder()
R.h("(a)-(b) Chunking and store")
R.p("Chunks per file (size 400, overlap 60): " + ", ".join(f"{k} {len(rag.chunk_text(v))}" for k, v in pol.items()) + f". Total {len(chunks)}.")
R.p(f"Embedding function used: **{emb_name}**; in-memory `chromadb.Client()`, cosine distance, similarity = 1 - distance.")
sample = next(iter(chunks.values()))
R.p(f"Sanity check of the cosine setting: querying with the exact text of a stored chunk gives top similarity {rag.retrieve(col, sample, 1)[0]['similarity']:.3f} (about 1.0 expected).")

rows = []
for q, ef, fact in ev.itertuples(index=False):
    res = rag.retrieve(col, q, 3)
    rows.append(dict(question=q, expected_file=ef, expected_fact=fact, top1=res[0]["source"], sim=res[0]["similarity"],
                     hit3=(ef in [r["source"] for r in res]) if ef else None))
E = pd.DataFrame(rows)
ans_df, un_df = E[E["expected_file"] != ""], E[E["expected_file"] == ""]


def keyword_top1(q):
    """Keyword baseline: the policy file sharing the most non-stop words with the question (ties to the alphabetically first)."""
    qw = set(re.findall(r"[a-z]+", q.lower())) - mock_llm.STOP
    best, bs = None, -1
    for f in sorted(pol):
        s = len(qw & (set(re.findall(r"[a-z]+", pol[f].lower())) - mock_llm.STOP))
        if s > bs:
            best, bs = f, s
    return best


kw_ok = sum(keyword_top1(r["question"]) == r["expected_file"] for _, r in ans_df.iterrows())
R.h("(c) Retrieval evaluation")
R.kv({"answerable: correct file in top 3": f"{int(ans_df['hit3'].sum())} of 12",
      "answerable: top-1 file correct": f"{int((ans_df['top1'] == ans_df['expected_file']).sum())} of 12",
      "answerable top-1 similarity range": f"{ans_df['sim'].min():.3f} to {ans_df['sim'].max():.3f} (mean {ans_df['sim'].mean():.3f})",
      "unanswerable top-1 similarities": ", ".join(f"{x:.3f}" for x in un_df["sim"]),
      "keyword baseline top-1 correct": f"{kw_ok} of 12"})
closest = un_df.loc[un_df["sim"].idxmax(), "question"]
R.p("Meaning-based search beats keyword matching because embeddings match paraphrases ('top-up' vs 'recharge', 'cheaper pack' vs 'downgrade') that share few literal words with the policy text, "
    "while keyword overlap is dominated by common words and ties. "
    f"The unanswerable question closest to looking answerable is \"{closest}\" (similarity {un_df['sim'].max():.3f}), because it shares topic vocabulary (subscription/discount/app) with policy text even though no policy covers it.")

thr = float((ans_df["sim"].min() + un_df["sim"].max()) / 2)
gap = float(ans_df["sim"].min() - un_df["sim"].max())
R.h("(d) Calibrated threshold and grounded answers")
R.p(f"Rejection threshold = midpoint of lowest answerable ({ans_df['sim'].min():.3f}) and highest unanswerable ({un_df['sim'].max():.3f}) top-1 similarity = **{thr:.3f}**. "
    f"Honest margin: the window between the two ranges is only {gap:.3f} wide, so it is thin; a different embedding build could move a borderline question across the line, "
    "and any such flip should be reported rather than hidden. Twelve+four questions are also a tiny calibration sample.")
mock_llm.reset()
G = [rag.answer(q, col, thr) for q in ev["question"]]
mock_llm.reset()
U = [rag.answer_ungrounded(q) for q in ev["question"]]
fact_ok = [bool(f) and norm(f) in norm(g["answer"]) for f, g in zip(ev["expected_fact"], G)]
ans_mask = (ev["expected_file"] != "").values
fb = [g["answer"] == rag.FALLBACK for g in G]
pd.DataFrame({"question": ev["question"], "expected_file": ev["expected_file"], "top1_source": E["top1"], "top1_similarity": E["sim"],
              "hit_at_3": E["hit3"], "grounded_answer": [g["answer"] for g in G], "ungrounded_answer": U}).to_csv("outputs/rag_eval.csv", index=False)
R.kv({"grounded answers containing the expected fact (12 answerable)": f"{int(np.sum(np.array(fact_ok)[ans_mask]))} of 12",
      "unanswerable questions given the exact fallback sentence": f"{int(np.sum(np.array(fb)[~ans_mask]))} of 4",
      "distinct ungrounded answers over 16 questions": len(set(U))})
R.p(f"Every ungrounded answer is the same confident invention: \"{U[0]}\". Grounding plus a threshold replaces that with source-based answers or an honest refusal.")
flipped = [q for q, g, a in zip(ev["question"], G, ans_mask) if (g["answer"] == rag.FALLBACK) == a]
R.p("Threshold flips (answerable refused or unanswerable answered): " + (", ".join(flipped) if flipped else "none."))

col2, ch2 = rag.build_collection(200, 30)
in_top3, ok_ans, ok_thr = 0, 0, 0
for q, ef, fact in ev.itertuples(index=False):
    if not ef:
        continue
    res = rag.retrieve(col2, q, 3)
    in_top3 += any(norm(fact) in norm(r["text"]) for r in res)
    mock_llm.reset()
    ok_ans += norm(fact) in norm(rag.answer(q, col2, None)["answer"])
    mock_llm.reset()
    ok_thr += norm(fact) in norm(rag.answer(q, col2, thr)["answer"])
R.h("(e) Chunk size matters")
base_top3 = sum(any(norm(f) in norm(r["text"]) for r in rag.retrieve(col, q, 3)) for q, ef, f in ev.itertuples(index=False) if ef)
R.table(pd.DataFrame([["400 / 60", len(chunks), f"{base_top3} of 12", f"{int(np.sum(np.array(fact_ok)[ans_mask]))} of 12"],
                      ["200 / 30", len(ch2), f"{in_top3} of 12", f"{ok_ans} of 12"]],
                     columns=["size / overlap", "chunks", "expected fact in top-3 chunks", "grounded answers containing fact"]))
R.p(f"(For 200/30 the grounded count above calls the model on the retrieved chunks without the threshold; with the {thr:.2f} threshold applied it is {ok_thr} of 12.)")
R.p("Smaller chunks cut sentences and facts apart, so the sentence that holds the answer (or its key number) can be split across two chunks, and a fragment alone is often not retrieved or not enough for the model to answer. "
    "A chunk must be large enough to keep a whole policy sentence together, with overlap only partly rescuing the cut.")
R.save()
print("D4 done; threshold", thr)