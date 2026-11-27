"""Part D task 5: the Retention Copilot - one validated retention brief per priority subscriber."""
import json, sqlite3
from typing import Literal
import joblib
import mock_llm
import numpy as np
import pandas as pd
import rag
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel
from features import FEATURES, build_features, clean_missing
from llm_client import call_llm
from report import Report

DB = "data/tataplay.db"
RETENTION_FILE = "retention_offers_policy.txt"
MODEL = joblib.load("outputs/churn_model.joblib")
PRIORITY = pd.read_csv("outputs/retention_priority.csv")
SEG = pd.read_csv("outputs/segments.csv").set_index("subscriber_id")["segment_name"].to_dict()
COL, _ = rag.build_collection(400, 60)
POLICY_FILES = set(rag.load_policies())


class RetentionBrief(BaseModel):
    """Validated retention brief."""
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


PARSER = PydanticOutputParser(pydantic_object=RetentionBrief)
ACTIONS = {"setup": "Offer an auto-renew setup call and a 7 day grace extension.",
           "loyalty": "Offer a loyalty discount of 15 percent on the next three recharges.",
           "addon": "Offer a free add-on pack for 2 months.",
           "none": "No retention offer applies; keep monitoring the account."}


def risk_band(p):
    """High >= 0.40, Medium >= 0.20, else Low."""
    return "High" if p >= 0.40 else ("Medium" if p >= 0.20 else "Low")


def expected_action(band, tenure, n_failed):
    """The policy rule verifiable from retention_offers_policy.txt."""
    if band != "High":
        return ACTIONS["none"]
    if n_failed >= 3:
        return ACTIONS["setup"]
    return ACTIONS["loyalty"] if tenure >= 12 else ACTIONS["addon"]


def _ask(facts, sid, band):
    """Call the model, validate with Pydantic plus consistency checks, retry up to 2 times with VALIDATION ERROR feedback."""
    system = ("RETENTION BRIEF. You write retention briefs for the retention desk. Reply with one JSON object only, with the keys "
              "subscriber_id, risk_band, recommended_action, policy_source. Use only the policy context.")
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": facts}]
    err = None
    for attempt in range(1, 4):
        reply = call_llm(msgs)
        try:
            b = PARSER.parse(reply)
            if b.subscriber_id != sid or b.risk_band != band:
                raise ValueError("subscriber_id/risk_band differ from the facts sent")
            if b.policy_source not in POLICY_FILES:
                raise ValueError("policy_source is not a real policy file")
            return b, attempt, None
        except (OutputParserException, ValueError) as e:
            err = str(e)
            msgs = msgs + [{"role": "assistant", "content": reply}, {"role": "user", "content": f"VALIDATION ERROR: {err}"}]
    return None, 3, err


def build_brief(sid):
    """Build, validate and return the retention brief for one subscriber."""
    con = sqlite3.connect(DB)
    row = pd.read_sql("SELECT * FROM subscribers WHERE subscriber_id = ?", con, params=(sid,))
    rech = pd.read_sql("SELECT * FROM recharges WHERE subscriber_id = ?", con, params=(sid,))
    tenure = int(con.execute("SELECT tenure_months FROM subscribers WHERE subscriber_id = ?", (sid,)).fetchone()[0])
    n_failed = int(con.execute("SELECT COALESCE(SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END), 0) FROM recharges WHERE subscriber_id = ?",
                               (sid,)).fetchone()[0])
    con.close()
    feat = clean_missing(build_features(row, rech))[FEATURES]
    rescored = float(MODEL.predict_proba(feat)[:, 1][0])
    p = float(PRIORITY.loc[PRIORITY["subscriber_id"] == sid, "churn_probability"].iloc[0])
    assert abs(rescored - p) < 1e-4, f"{sid}: file {p:.4f} vs re-scored {rescored:.4f}"
    band = risk_band(p)
    seg = SEG[sid]
    query = f"retention offer for a {band} risk subscriber with {tenure} months tenure and {n_failed} failed recharges"
    want = expected_action(band, tenure, n_failed)
    for strategy in ("top3", "retention_file_only"):
        chunks = rag.retrieve(COL, query, 3, source=None if strategy == "top3" else RETENTION_FILE)
        facts = (f"FACTS:\nsubscriber_id: {sid}\nrisk_band: {band}\ntenure_months: {tenure}\nfailed_recharges_6m: {n_failed}\nsegment: {seg}\n\n"
                 f"POLICY CONTEXT:\n{rag.context_block(chunks)}")
        brief, attempts, err = _ask(facts, sid, band)
        if brief and brief.recommended_action == want and brief.policy_source == RETENTION_FILE:
            break
    ok = bool(brief and brief.recommended_action == want and brief.policy_source == RETENTION_FILE)
    return {"subscriber_id": sid, "churn_probability": p, "rescored_probability": rescored, "segment": seg,
            "facts": {"risk_band": band, "tenure_months": tenure, "failed_recharges_6m": n_failed},
            "retrieval": strategy, "attempts": attempts, "valid": ok, "error": err,
            "brief": brief.model_dump() if brief else None}


if __name__ == "__main__":
    mock_llm.reset()
    results = [build_brief(s) for s in PRIORITY["subscriber_id"]]
    with open("outputs/retention_briefs.jsonl", "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    R = Report("partD5")
    R.h("Retention briefs")
    R.p(f"Valid and consistent briefs: {sum(r['valid'] for r in results)} of {len(results)}. "
        "Each brief's probability was re-scored from SQLite with the saved model and agrees with outputs/retention_priority.csv to 4 decimals.")
    R.p("Per risk band: " + ", ".join(f"{k} {v}" for k, v in pd.Series([r['facts']['risk_band'] for r in results]).value_counts().items()) + ".")
    acts = pd.Series([r["brief"]["recommended_action"] for r in results if r["brief"]]).value_counts()
    R.table(acts.rename_axis("recommended_action").reset_index(name="briefs"))
    R.p("Rule check (from retention_offers_policy.txt): High with >= 3 failed recharges -> setup call + 7 day grace; else High with tenure >= 12 -> 15 percent loyalty discount; "
        "else High -> free add-on pack for 2 months; Medium/Low -> no offer.")
    R.table(pd.DataFrame([[r["subscriber_id"], round(r["churn_probability"], 4), r["facts"]["risk_band"], r["facts"]["tenure_months"],
                           r["facts"]["failed_recharges_6m"], r["brief"]["recommended_action"] if r["brief"] else "",
                           r["brief"]["policy_source"] if r["brief"] else "",
                           r["brief"] is not None and r["brief"]["recommended_action"] == expected_action(
                               r["facts"]["risk_band"], r["facts"]["tenure_months"], r["facts"]["failed_recharges_6m"])]
                          for r in results],
                         columns=["subscriber_id", "churn_probability", "risk_band", "tenure", "failed_6m", "recommended_action", "policy_source", "follows rule"]))
    R.save()
    print("valid:", sum(r["valid"] for r in results), "/", len(results))