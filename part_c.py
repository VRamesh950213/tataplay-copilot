"""Part C: K-means segments, collinearity, Ridge/Lasso spend model, revenue at risk."""
import itertools, os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from report import Report

R = Report("partC")
sub = pd.read_csv("data/clean/subscribers.csv")

# ---------------------------------------------------------------- 1. K-means
R.h("1. K-means on tenure, weekly hours and monthly recharge")
cols = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
scaler = StandardScaler()
Z = scaler.fit_transform(sub[cols])
rows = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
    rows.append([k, km.inertia_, silhouette_score(Z, km.labels_)])
R.table(pd.DataFrame(rows, columns=["K", "inertia", "silhouette"]))
K = 4
R.p("**Chosen K = 4.** The elbow flattens after K=4 (the drop from 3 to 4 is large, later drops are smaller), silhouette is about the same (0.34) for K=3, 4 and 5, "
    "so it cannot separate them, and four segments map to four distinct, actionable business groups (premium heavy viewers, at-risk newcomers and two mid-value groups), whereas K=3 merges groups and K=5 adds a hard-to-act-on split.")
R.p("K=8 always has lower inertia than K=2 because more centroids can only sit closer to the points, so inertia falls with K whatever the structure; K=2 has the best silhouette here because the data split most cleanly into just two broad blobs. "
    "Neither fact alone picks K: inertia always favours more clusters and silhouette favours the coarsest split, so we balance both with business interpretability.")

# ---------------------------------------------------------------- 2. profile, name, assign
R.h("2. Segment profile, names and a new subscriber")
km = KMeans(n_clusters=K, n_init=10, random_state=42).fit(Z)
sub["seg"] = km.labels_
prof = sub.groupby("seg").agg(size=("subscriber_id", "size"), mean_tenure=("tenure_months", "mean"), mean_hours=("hours_watched_per_week", "mean"),
                              mean_monthly_recharge=("monthly_recharge_inr", "mean"), churn_rate=("churned", "mean"))
prem, risk = prof["mean_monthly_recharge"].idxmax(), prof["churn_rate"].idxmax()
names = {prem: "Premium", risk: "At-Risk"}
rest = [k for k in prof["mean_monthly_recharge"].sort_values(ascending=False).index if k not in names]
for k, nm in zip(rest, ["Core Family", "Budget Steady", "Segment X", "Segment Y"]):
    names[k] = nm
ACT = {"Premium": "Protect: priority support, early access to HD/sports add-ons, no discounts needed.",
       "At-Risk": "Intervene early: onboarding calls, auto-renew setup and a retention offer for those with high churn probability.",
       "Core Family": "Grow: bundle family add-on packs and nudge towards auto-renew.",
       "Budget Steady": "Keep cheap and stable: avoid price shocks, offer a low-cost upgrade path."}
prof["segment_name"] = [names[k] for k in prof.index]
prof["recommended_action"] = [ACT[n] for n in prof["segment_name"]]
R.table(prof.reset_index().rename(columns={"seg": "cluster"}))
R.p("Cluster numbers are only labels with no order or meaning (a re-run could number the same groups differently); the names carry the meaning. "
    "Premium = highest mean monthly recharge; At-Risk = highest churn rate. The churn label was used only to describe segments, never to build them.")
new = pd.DataFrame([[4, 15, 520]], columns=cols)
zn = scaler.transform(new)
dist = np.sqrt(((km.cluster_centers_ - zn) ** 2).sum(axis=1))
hand = int(np.argmin(dist))
assert hand == int(km.predict(zn)[0])
R.p(f"New subscriber (tenure 4, 15 h/week, INR 520), scaled: {np.round(zn[0], 4).tolist()}. Hand-computed Euclidean distances to the centroids:")
R.table(pd.DataFrame({"cluster": range(K), "segment": [names[k] for k in range(K)], "distance": dist}))
R.p(f"Nearest centroid: cluster {hand} ({names[hand]}) at distance {dist[hand]:.3f}; kmeans.predict agrees ({int(km.predict(zn)[0])}).")
os.makedirs("outputs", exist_ok=True)
pd.DataFrame({"subscriber_id": sub["subscriber_id"], "segment_id": sub["seg"], "segment_name": sub["seg"].map(names)}) \
    .to_csv("outputs/segments.csv", index=False)
seg_map = dict(zip(sub["subscriber_id"], sub["seg"].map(names)))

# ---------------------------------------------------------------- 3. collinearity + spend model
R.h("3. Collinearity and the spend model")
beh = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
cm = sub[beh].corr()
R.table(cm.round(3), index=True)
pairs = [(a, b, cm.loc[a, b]) for a, b in itertools.combinations(beh, 2) if abs(cm.loc[a, b]) > 0.9]
R.p("Pairs with |correlation| > 0.9: " + "; ".join(f"{a} - {b}: {c:.3f}" for a, b, c in pairs) + ".")
feats = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
         "channels_watched", "support_calls_90d"]
stay = sub[sub["churned"] == 0]
X_tr, X_te, y_tr, y_te = train_test_split(stay[feats], stay["next_cycle_recharge_inr"], test_size=0.2, random_state=42)
R.p(f"Subscribers with churned = 0: {len(stay):,}; train {len(X_tr):,} / test {len(X_te):,}.")
ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
lin = Pipeline([("sc", StandardScaler()), ("m", LinearRegression())]).fit(X_tr, y_tr)
g_r = GridSearchCV(Pipeline([("sc", StandardScaler()), ("m", Ridge())]), {"m__alpha": ALPHAS}, cv=5, scoring="r2").fit(X_tr, y_tr)
g_l = GridSearchCV(Pipeline([("sc", StandardScaler()), ("m", Lasso(max_iter=10000))]), {"m__alpha": ALPHAS}, cv=5, scoring="r2").fit(X_tr, y_tr)
res = []
for nm, mdl, alpha, cvr2 in [("LinearRegression", lin, "", cross_val_score(lin, X_tr, y_tr, cv=5, scoring="r2").mean()),
                             ("Ridge", g_r.best_estimator_, g_r.best_params_["m__alpha"], g_r.best_score_),
                             ("Lasso", g_l.best_estimator_, g_l.best_params_["m__alpha"], g_l.best_score_)]:
    p = mdl.predict(X_te)
    res.append([nm, alpha, cvr2, r2_score(y_te, p), mean_absolute_error(y_te, p), np.sqrt(mean_squared_error(y_te, p))])
R.table(pd.DataFrame(res, columns=["model", "best alpha", "CV R2", "test R2", "test MAE", "test RMSE"]))
lc = pd.Series(g_l.best_estimator_.named_steps["m"].coef_, index=feats)
zeros = [f for f in feats if lc[f] == 0]
R.p("Lasso coefficients (standardised): " + ", ".join(f"{k} {v:.3f}" for k, v in lc.items()) + f". Exactly zero: {', '.join(zeros) if zeros else 'none'}.")
R.p("Lasso's L1 penalty charges for every non-zero coefficient, so when several features carry almost the same information (hours, HD, sports, channels move together) "
    "it keeps one that does the job and shrinks the redundant ones to exactly zero because they add penalty without adding new signal.")
cl, cr = [], []
for k in range(5):
    sm = X_tr.sample(frac=0.8, random_state=k)
    ys = y_tr.loc[sm.index]
    a = Pipeline([("sc", StandardScaler()), ("m", LinearRegression())]).fit(sm, ys)
    b = Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=30))]).fit(sm, ys)
    i = feats.index("hours_watched_per_week")
    cl.append(a.named_steps["m"].coef_[i]); cr.append(b.named_steps["m"].coef_[i])
R.table(pd.DataFrame({"subsample k": range(5), "LinearRegression coef (hours)": cl, "Ridge(alpha=30) coef (hours)": cr}))
R.p(f"Population standard deviation (np.std, ddof=0) of the hours_watched_per_week coefficient across the five 80% subsamples: "
    f"LinearRegression {np.std(cl):.3f} vs Ridge(alpha=30) {np.std(cr):.3f}. "
    "With correlated features, ordinary least squares can swap weight between near-duplicate columns from sample to sample, so a single coefficient is unstable and should not be read as 'the effect of hours'; "
    "predictions stay accurate while individual coefficients wander. Ridge shrinks and shares the weight, which stabilises them.")

# ---------------------------------------------------------------- 4. revenue at risk
R.h("4. Revenue at risk (test subscribers)")
ts = pd.read_csv("outputs/test_scores.csv").merge(sub[["subscriber_id"] + feats], on="subscriber_id", how="left")
ts["predicted_next_recharge_inr"] = g_r.best_estimator_.predict(ts[feats])
ts["revenue_at_risk_inr"] = ts["churn_probability"] * ts["predicted_next_recharge_inr"]
ts["segment_name"] = ts["subscriber_id"].map(seg_map)
top = ts.sort_values("revenue_at_risk_inr", ascending=False).head(15)[
    ["subscriber_id", "churn_probability", "predicted_next_recharge_inr", "revenue_at_risk_inr", "segment_name", "churned"]]
top.to_csv("outputs/retention_priority.csv", index=False)
R.table(top)
R.p(f"Sum of revenue at risk over the 15: INR {top['revenue_at_risk_inr'].sum():,.0f}; {int(top['churned'].sum())} of the 15 actually churned (base rate about 21%).")
R.p("This list is built from test-set subscribers whose outcome is already known, so it illustrates the method and is not a forward-looking evaluation.")
R.save()
print("Part C done; churned in top15:", int(top["churned"].sum()))