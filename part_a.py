"""Part A: audit, clean, store and query."""
import os, re, sqlite3
import numpy as np
import pandas as pd
from report import Report

R = Report("partA")
os.makedirs("data/clean", exist_ok=True)
subs = pd.read_csv("data/raw/subscribers.csv")
rech = pd.read_csv("data/raw/recharges.csv")
plans = pd.read_csv("data/raw/plans.csv")


def audit(df, name):
    """Report shape, dtypes and missing values of a raw table."""
    R.h(f"Audit: raw {name}")
    R.p(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns.")
    a = pd.DataFrame({"dtype": df.dtypes.astype(str), "missing": df.isna().sum(),
                      "missing_pct": (df.isna().mean() * 100).round(2)})
    R.table(a, index=True)


audit(subs, "subscribers.csv")
audit(rech, "recharges.csv")
amt_num = pd.to_numeric(rech["amount_inr"], errors="coerce")
age_bad_raw = subs["age"].notna() & ~subs["age"].between(10, 100)
R.h("Audit figures")
R.kv({
    "subscribers: rows": len(subs), "subscribers: exact duplicate rows": int(subs.duplicated().sum()),
    "subscribers: distinct subscriber_id": subs["subscriber_id"].nunique(),
    "subscribers: blank age": int(subs["age"].isna().sum()), "subscribers: age outside 10-100": int(age_bad_raw.sum()),
    "subscribers: blank payment_mode": int(subs["payment_mode"].isna().sum()),
    "subscribers: distinct raw city spellings": subs["city"].nunique(),
    "subscribers: distinct raw auto_renew spellings": subs["auto_renew"].nunique(),
    "subscribers: blank next_cycle_recharge_inr": int(subs["next_cycle_recharge_inr"].isna().sum()),
    "recharges: rows": len(rech), "recharges: exact duplicate rows": int(rech.duplicated().sum()),
    "recharges: distinct recharge_id": rech["recharge_id"].nunique(),
    "recharges: amount_inr not plain numbers": int(amt_num.isna().sum()),
    "recharges: distinct raw status spellings": rech["status"].nunique(),
    "recharges: subscriber_id not in subscribers.csv": int((~rech["subscriber_id"].isin(subs["subscriber_id"])).sum()),
})

# ------------------------------------------------------------------ clean subscribers
s = subs.drop_duplicates().copy()
n_dup_s = len(subs) - len(s)
CITY_MAP = {"bangalore": "Bengaluru", "bombay": "Mumbai", "madras": "Chennai", "calcutta": "Kolkata",
            "new delhi": "Delhi", "hyd": "Hyderabad"}
raw_city = s["city"].copy()
key = s["city"].str.strip().str.lower()
s["city"] = key.map(CITY_MAP).fillna(key.str.title())
n_city = int((raw_city != s["city"]).sum())
AUTO = {"y": "Yes", "yes": "Yes", "n": "No", "no": "No"}
raw_auto = s["auto_renew"].copy()
s["auto_renew"] = s["auto_renew"].str.strip().str.lower().map(AUTO)
n_auto = int((raw_auto != s["auto_renew"]).sum())
bad_age = s["age"].notna() & ~s["age"].between(10, 100)
s.loc[bad_age, "age"] = np.nan
assert s["city"].nunique() == 7 and s["auto_renew"].notna().all()

# ------------------------------------------------------------------ clean recharges
r = rech.drop_duplicates().copy()
n_dup_r = len(rech) - len(r)
orphan = ~r["subscriber_id"].isin(s["subscriber_id"])
n_orphan = int(orphan.sum())
r = r[~orphan].copy()
n_status = int((r["status"] != r["status"].str.lower()).sum())
r["status"] = r["status"].str.lower()
num = pd.to_numeric(r["amount_inr"], errors="coerce")
bad = num.isna()
fallback = r["subscriber_id"].map(s.set_index("subscriber_id")["monthly_recharge_inr"])
r["amount_inr"] = num.where(~bad, fallback).round().astype("int64")
n_amt = int(bad.sum())
r["recharge_date"] = pd.to_datetime(r["recharge_date"]).dt.strftime("%Y-%m-%d")

R.h("Cleaning rules and how much each changed")
R.table(pd.DataFrame([
    ["subscribers", "drop exact duplicate rows", n_dup_s],
    ["subscribers", "city: trim, ignore case, map Bangalore/Bombay/Madras/Calcutta/New Delhi/Hyd to the 7 canonical cities", n_city],
    ["subscribers", "auto_renew: Y/yes -> Yes, N/no -> No", n_auto],
    ["subscribers", "age outside 10-100 -> missing", int(bad_age.sum())],
    ["recharges", "drop exact duplicate rows", n_dup_r],
    ["recharges", "drop rows whose subscriber does not exist", n_orphan],
    ["recharges", "status lower-cased", n_status],
    ["recharges", "amount_inr text (e.g. 'INR 498') rebuilt as the subscriber's monthly_recharge_inr", n_amt],
    ["recharges", "recharge_date parsed to date (stored as ISO yyyy-mm-dd)", len(r)],
], columns=["table", "rule", "values/rows changed"]))
R.p("**No missing value was filled in Part A** (blank age, payment_mode, next_cycle_recharge_inr stay blank; impossible ages "
    "became missing, not a guess). Imputation happens inside the Part B pipeline, after the split and fitted on training rows only, "
    "so no validation or test row can influence an imputed value.")
R.h("Cleaned results")
R.p("City counts: " + ", ".join(f"{k} {v}" for k, v in s["city"].value_counts().items()) + ".")
R.p("auto_renew: " + ", ".join(f"{k} {v:,}" for k, v in s["auto_renew"].value_counts().items()) +
    f". Remaining missing age: {int(s['age'].isna().sum())}; missing payment_mode: {int(s['payment_mode'].isna().sum())}.")
R.p(f"Subscribers after cleaning: {len(s):,}; churned: {int(s['churned'].sum())} ({s['churned'].mean()*100:.2f}%).")
R.p("Recharge status counts: " + ", ".join(f"{k} {v:,}" for k, v in r["status"].value_counts().items()) +
    f". Rows after cleaning: {len(r):,}. Total successful recharge amount: INR {int(r.loc[r['status']=='success','amount_inr'].sum()):,}.")

s.to_csv("data/clean/subscribers.csv", index=False)
r.to_csv("data/clean/recharges.csv", index=False)
plans.to_csv("data/clean/plans.csv", index=False)

# ------------------------------------------------------------------ SQLite
if os.path.exists("data/tataplay.db"):
    os.remove("data/tataplay.db")
con = sqlite3.connect("data/tataplay.db")
s.to_sql("subscribers", con, index=False)
r.to_sql("recharges", con, index=False)
plans.to_sql("plans", con, index=False)

txt = open("sql/queries.sql", encoding="utf-8").read()
parts = re.split(r"^-- name: (\w+)\s*$", txt, flags=re.M)
Q = dict(zip(parts[1::2], [p.strip() for p in parts[2::2]]))
res = {k: pd.read_sql(v, con) for k, v in Q.items()}

R.h("Q1: revenue by plan (successful recharges)")
R.table(res["q1_revenue_by_plan"])
ok = r[r["status"] == "success"].merge(s[["subscriber_id", "plan_id"]], on="subscriber_id").merge(plans, on="plan_id")
g = ok.groupby("plan_name").agg(revenue_inr=("amount_inr", "sum"), avg=("amount_inr", "mean"), n=("subscriber_id", "nunique"))
row = res["q1_revenue_by_plan"].set_index("plan_name").loc["Premium"]
assert g.loc["Premium", "revenue_inr"] == row["revenue_inr"] and abs(g.loc["Premium", "avg"] - row["avg_recharge_inr"]) < 1e-9
R.p(f"Pandas groupby confirmation for Premium: sum {int(g.loc['Premium','revenue_inr']):,}, mean {g.loc['Premium','avg']:.2f}, "
    f"distinct subscribers {int(g.loc['Premium','n'])} - identical to the SQL row.")

q2 = res["q2_never_recharged"]
R.h("Q2: subscribers who never successfully recharged")
R.p(f"{len(q2)} subscribers, of whom {int((q2['tenure_months']==0).sum())} have tenure_months = 0. First rows:")
R.table(q2.head(5))
R.p("An INNER JOIN keeps only subscribers that have at least one matching successful recharge row, so a subscriber with none has no partner row "
    "and is silently dropped. Revenue reports would then look complete while hiding exactly the accounts that never paid.")

q3 = res["q3_rank_within_city"]
R.h("Q3: ranking within a city")
R.p("Subscribers with RANK() = 1 per city, and the number with ROW_NUMBER() = 1:")
R.table(pd.DataFrame({"rank1_subscribers": q3[q3["rnk"] == 1].groupby("city").size(),
                      "row_number_1": q3[q3["rn"] == 1].groupby("city").size()}), index=True)
R.p("Kolkata, first four rows:")
R.table(q3[q3["city"] == "Kolkata"].head(4))
R.p("For \"the top spender per city\" I would use ROW_NUMBER() = 1, because it returns exactly one row per city, whereas RANK() and DENSE_RANK() "
    "return every tied subscriber (for example two in Kolkata, ten in Bengaluru), giving a list that is longer than one per city.")

q4 = res["q4_running_total"]
R.h("Q4: running total for TP00010")
R.table(q4)
R.p(f"{len(q4)} rows; the running total ends at {int(q4['running_total'].iloc[-1]):,}.")
R.save()
con.close()
print("Part A done")