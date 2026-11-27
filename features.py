"""Shared feature-building code used by Part B (training) and copilot.py (re-scoring)."""
import numpy as np
import pandas as pd

SNAP = pd.Timestamp("2026-03-31")
NUM = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr", "hours_watched_per_week",
       "hd_hours_per_week", "sports_hours_per_week", "channels_watched", "support_calls_90d",
       "n_success_6m", "n_failed_6m", "recency_days"]
CAT = ["city", "plan_id", "payment_mode", "auto_renew"]
FEATURES = NUM + CAT
LEAK_NUM = ["next_cycle_recharge_inr"]       # known only after the next cycle -> leakage
LEAK_CAT = ["closure_request_logged"]        # recorded while the subscriber is leaving -> leakage


def build_features(subs, rech):
    """Add n_success_6m, n_failed_6m, recency_days (as of 2026-03-31) to a subscribers frame.
    Subscribers without recharge rows get 0 counts; recency stays missing if no successful recharge."""
    out = subs.copy().reset_index(drop=True)
    r = rech.copy()
    r["recharge_date"] = pd.to_datetime(r["recharge_date"])
    ok = r[r["status"] == "success"]
    bad = r[r["status"] == "failed"]
    out["n_success_6m"] = out["subscriber_id"].map(ok.groupby("subscriber_id").size()).fillna(0).astype(int)
    out["n_failed_6m"] = out["subscriber_id"].map(bad.groupby("subscriber_id").size()).fillna(0).astype(int)
    last = ok.groupby("subscriber_id")["recharge_date"].max().rename("last_success").reset_index()
    out = out.merge(last, on="subscriber_id", how="left")
    out["recency_days"] = (SNAP - pd.to_datetime(out["last_success"])).dt.days.astype("float64")
    return out.drop(columns=["last_success"])


def clean_missing(df):
    """Turn Python None / pandas NA into NaN so the pipeline's imputers treat them as missing."""
    df = df.copy()
    for c in NUM:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in CAT:
        if c in df:
            df[c] = df[c].astype(object).where(df[c].notna(), np.nan)
    return df