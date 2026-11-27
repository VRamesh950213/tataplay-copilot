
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

