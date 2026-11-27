"""Retrieval-augmented policy assistant: chunking, Chroma store, retrieval, grounded answers."""
import glob, os
import chromadb
from chromadb.utils import embedding_functions
from llm_client import call_llm

POL_DIR = "data/policies"
FALLBACK = "I don't have enough information to answer that."
_state = {"ef": None, "name": None}


def load_policies():
    """Return {file name: text} for the policy files, sorted by name."""
    return {os.path.basename(p): open(p, encoding="utf-8").read() for p in sorted(glob.glob(os.path.join(POL_DIR, "*.txt")))}


def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping chunks starting every size-overlap characters while start + overlap < len(text)."""
    step, start, chunks = size - overlap, 0, []
    while start == 0 or start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += step
    return chunks


def get_embedder():
    """SentenceTransformer all-MiniLM-L6-v2 if available, else Chroma's ONNX build of the same model (set EMBEDDER=onnx to force)."""
    if _state["ef"] is None:
        if os.environ.get("EMBEDDER", "").lower() != "onnx":
            try:
                _state["ef"] = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
                _state["name"] = "SentenceTransformerEmbeddingFunction (all-MiniLM-L6-v2)"
            except Exception:
                pass
        if _state["ef"] is None:
            _state["ef"] = embedding_functions.ONNXMiniLM_L6_V2()
            _state["name"] = "Chroma ONNXMiniLM_L6_V2 (all-MiniLM-L6-v2 without PyTorch)"
    return _state["ef"], _state["name"]


def build_collection(size=400, overlap=60):
    """Chunk the policies and store them in an in-memory Chroma collection using cosine distance."""
    ef, _ = get_embedder()
    client = chromadb.Client()
    name = f"policies_{size}_{overlap}"
    try:
        client.delete_collection(name)
    except Exception:
        pass
    try:
        col = client.create_collection(name, embedding_function=ef, configuration={"hnsw": {"space": "cosine"}})
    except Exception:
        try:
            client.delete_collection(name)
        except Exception:
            pass
        col = client.create_collection(name, embedding_function=ef, metadata={"hnsw:space": "cosine"})
    ids, docs, metas = [], [], []
    for fname, text in load_policies().items():
        for i, ch in enumerate(chunk_text(text, size, overlap)):
            ids.append(f"{fname}::{i}"); docs.append(ch); metas.append({"source": fname, "chunk": i})
    col.add(ids=ids, documents=docs, metadatas=metas)
    return col, dict(zip(ids, docs))


def retrieve(col, query, k=3, source=None):
    """Return the top-k chunks as dicts with source, similarity (1 - cosine distance) and text; optionally restricted to one file."""
    kw = {"where": {"source": source}} if source else {}
    r = col.query(query_texts=[query], n_results=k, **kw)
    return [{"source": m["source"], "similarity": 1 - d, "text": t}
            for m, d, t in zip(r["metadatas"][0], r["distances"][0], r["documents"][0])]


def context_block(chunks):
    """Chunks, each preceded by [file name] on its own line, separated by blank lines."""
    return "\n\n".join(f"[{c['source']}]\n{c['text']}" for c in chunks)


def answer(question, col, threshold=0.32, k=3):
    """Grounded answer: fallback sentence (no model call) below the similarity threshold, else a model answer from the context only."""
    chunks = retrieve(col, question, k)
    top = chunks[0]["similarity"]
    if threshold is not None and top < threshold:
        return {"answer": FALLBACK, "sources": [], "top_similarity": top, "chunks": chunks}
    system = ("POLICY ASSISTANT. Answer the question using only the context below. "
              "If the context does not contain the answer, say you do not have enough information.")
    user = f"CONTEXT:\n{context_block(chunks)}\nQUESTION:\n{question}"
    ans = call_llm([{"role": "system", "content": system}, {"role": "user", "content": user}])
    return {"answer": ans, "sources": sorted({c["source"] for c in chunks}), "top_similarity": top, "chunks": chunks}


def answer_ungrounded(question):
    """Ungrounded baseline: no context, no threshold."""
    return call_llm([{"role": "system", "content": "POLICY ASSISTANT. Answer the question."}, {"role": "user", "content": question}])