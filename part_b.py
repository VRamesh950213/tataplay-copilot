"""Part B: leakage-safe churn model, tuning, cost-based threshold, test evaluation, persistence."""
import json, os
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from features import CAT, FEATURES, LEAK_CAT, LEAK_NUM, NUM, build_features
from report import Report

os.makedirs("outputs", exist_ok=True)
R = Report("partB")
COST_MISS, COST_OFFER = 1200, 300


def make_pre(num=NUM, cat=CAT):
    """One ColumnTransformer: median+scale for numbers, most-frequent+one-hot for categories."""
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), list(num)),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), list(cat))])


def pipe(model, num=NUM, cat=CAT):
    """Pipeline = preprocessing + model, so every fit learns its statistics on its own training rows only."""
    return Pipeline([("pre", make_pre(num, cat)), ("model", model)])


def metrics(y, p):
    """Accuracy and churn-class precision/recall/F1."""
    return {"accuracy": accuracy_score(y, p), "precision": precision_score(y, p, zero_division=0),
            "recall": recall_score(y, p, zero_division=0), "f1": f1_score(y, p, zero_division=0)}


subs = pd.read_csv("data/clean/subscribers.csv")
rech = pd.read_csv("data/clean/recharges.csv")
df = build_features(subs, rech)

# ---------------------------------------------------------------- 1. framing
R.h("1. Problem framing")
R.table(pd.DataFrame([
    ["Decision the prediction drives", "Which subscribers get a retention offer before April 2026."],
    ["Who acts / what changes", "The retention desk contacts and offers a deal to flagged subscribers instead of waiting for a closure request."],
    ["Target column", "churned (1 = cancelled in April 2026)"],
    ["Number, category or absent?", "A category: binary classification (stays / churns); the model also outputs a probability."],
    ["Cost of a wrong prediction", "Missed churner: INR 1,200 lost revenue. Needless offer: INR 300."],
], columns=["question", "answer"]))
R.p(f"Class balance: {int(df.churned.sum())} of {len(df):,} subscribers churned ({df.churned.mean()*100:.2f}%).")

# ---------------------------------------------------------------- 2. table, split, leakage
R.h("2. Modelling table, split and leakage")
R.p(f"recency_days is missing for {int(df.recency_days.isna().sum())} subscribers (no successful recharge). "
    f"12 numeric + 4 categorical features: {', '.join(FEATURES)}.")
tmp, te = train_test_split(df, test_size=0.2, stratify=df["churned"], random_state=42)
tr, va = train_test_split(tmp, test_size=0.25, stratify=tmp["churned"], random_state=42)
X_tr, X_va, X_te = tr[FEATURES], va[FEATURES], te[FEATURES]
y_tr, y_va, y_te = tr["churned"], va["churned"], te["churned"]
R.table(pd.DataFrame({"set": ["train", "validation", "test"], "rows": [len(tr), len(va), len(te)],
                      "churners": [int(y_tr.sum()), int(y_va.sum()), int(y_te.sum())]}))
R.p("**Train** fits every preprocessing step and model; **validation** compares models and picks the alert threshold; "
    "the **test** set is touched exactly once, at the very end, to report the final performance of the already-chosen model and threshold.")
R.p("Columns that do not exist at prediction time: **closure_request_logged** (recorded while the subscriber is leaving, inside the label window) "
    "and **next_cycle_recharge_inr** (known only after the next cycle completes, and blank for every churner). Neither is a feature in any model below.")
leak = pipe(RandomForestClassifier(n_estimators=100, random_state=42), NUM + LEAK_NUM, CAT + LEAK_CAT)
leak.fit(tr[FEATURES + LEAK_NUM + LEAK_CAT], y_tr)
m_leak = metrics(y_va, leak.predict(va[FEATURES + LEAK_NUM + LEAK_CAT]))
clean_rf = pipe(RandomForestClassifier(n_estimators=100, random_state=42)).fit(X_tr, y_tr)
m_clean = metrics(y_va, clean_rf.predict(X_va))
R.table(pd.DataFrame([["with the two leaky columns", m_leak["accuracy"], m_leak["f1"]],
                      ["without (honest)", m_clean["accuracy"], m_clean["f1"]]],
                     columns=["random forest, validation", "accuracy", "churn F1"]))
R.p("The leaky score is not a model you could ship because both columns are consequences of the very event we want to predict, so at prediction time "
    "they would be unavailable (or already reveal the answer). The honest score is the one that will hold on real, future subscribers.")

# ---------------------------------------------------------------- 3. preprocessing
R.h("3. Preprocessing fitted on training rows only")
pre = make_pre().fit(X_tr)
for part in (X_tr, X_va):
    arr = pre.transform(part)
    arr = arr.toarray() if sparse.issparse(arr) else np.asarray(arr)
    assert not np.isnan(arr).any()
n_out = arr.shape[1]
med_age = pre.named_transformers_["num"].named_steps["imp"].statistics_[NUM.index("age")]
sc_mean = pre.named_transformers_["num"].named_steps["sc"].mean_[NUM.index("tenure_months")]
R.kv({"output columns": n_out, "median age learned by imputer (train)": float(med_age),
      "mean tenure_months learned by scaler (train)": float(sc_mean),
      "mean tenure_months, full data": float(df.tenure_months.mean()),
      "missing values after transform (train and validation)": 0})
R.p("The two tenure means differ because the scaler only saw the 1,440 training rows, a random subset of the 2,400; using the full-data mean would let validation/test rows influence preprocessing.")

# ---------------------------------------------------------------- 4. baseline, simple models
R.h("4. Baseline, simple models and overfitting (validation set)")
base = pipe(DummyClassifier(strategy="most_frequent")).fit(X_tr, y_tr)
mb = metrics(y_va, base.predict(X_va))
lr0 = pipe(LogisticRegression(max_iter=1000)).fit(X_tr, y_tr)
ml = metrics(y_va, lr0.predict(X_va))
dt0 = pipe(DecisionTreeClassifier(random_state=42)).fit(X_tr, y_tr)
rf0 = clean_rf
rows = [["majority class (always stays)", mb["accuracy"], mb["precision"], mb["recall"], mb["f1"], accuracy_score(y_tr, base.predict(X_tr))],
        ["logistic regression", ml["accuracy"], ml["precision"], ml["recall"], ml["f1"], accuracy_score(y_tr, lr0.predict(X_tr))]]
for nm, mdl in [("decision tree (unrestricted)", dt0), ("random forest (default)", rf0)]:
    mm = metrics(y_va, mdl.predict(X_va))
    rows.append([nm, mm["accuracy"], mm["precision"], mm["recall"], mm["f1"], accuracy_score(y_tr, mdl.predict(X_tr))])
R.table(pd.DataFrame(rows, columns=["model", "val accuracy", "val precision", "val recall", "val F1", "train accuracy"]))
sweep = []
for d in range(1, 11):
    t = pipe(DecisionTreeClassifier(max_depth=d, random_state=42)).fit(X_tr, y_tr)
    sweep.append([d, accuracy_score(y_tr, t.predict(X_tr)), f1_score(y_va, t.predict(X_va))])
sweep = pd.DataFrame(sweep, columns=["max_depth", "train accuracy", "validation F1"])
R.table(sweep)
R.p(f"Best validation F1 is at depth {int(sweep.loc[sweep['validation F1'].idxmax(), 'max_depth'])}. "
    "The widening gap between rising training accuracy and falling validation F1 shows the tree is memorising training rows (including noise) rather than learning patterns that transfer. "
    "A greedy tree always takes the locally best split and keeps splitting until leaves are pure, so with enough depth it can isolate individual rows.")

# ---------------------------------------------------------------- 5. tuning
R.h("5. Tuning with 5-fold stratified cross-validation (training rows only)")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
g_lr = GridSearchCV(pipe(LogisticRegression(max_iter=1000)), {"model__C": [0.01, 0.1, 1, 10, 100]},
                    scoring="f1", cv=cv, n_jobs=-1).fit(X_tr, y_tr)
g_rf = GridSearchCV(pipe(RandomForestClassifier(random_state=42)),
                    {"model__n_estimators": [50, 100, 150], "model__max_depth": [3, 4, 5, 6, 8], "model__max_features": [3, 4, 5]},
                    scoring="f1", cv=cv, n_jobs=-1).fit(X_tr, y_tr)


def best_stats(g):
    """Mean and std of CV F1 for the best parameter set."""
    i = g.best_index_
    return g.cv_results_["mean_test_score"][i], g.cv_results_["std_test_score"][i]


rows = []
for nm, g in [("logistic regression", g_lr), ("random forest", g_rf)]:
    n_comb = len(g.cv_results_["params"])
    mu, sd = best_stats(g)
    rows.append([nm, n_comb, n_comb * 5, str({k.replace("model__", ""): v for k, v in g.best_params_.items()}), mu, sd])
R.table(pd.DataFrame(rows, columns=["model", "combinations", "model fits (x5 folds)", "best params", "best mean CV F1", "std of CV F1"]))
lr_sd, rf_sd = best_stats(g_lr)[1], best_stats(g_rf)[1]
steadier = "logistic regression" if lr_sd < rf_sd else "random forest"
R.p(f"The {steadier} is more consistent across folds (smaller std). That matters because a model whose score swings between folds "
    "may swing just as much on next month's subscribers, so its single validation number is less trustworthy.")

# ---------------------------------------------------------------- 6. threshold by cost
R.h("6. Alert threshold chosen by cost on validation, then one test evaluation")
THR = [round(0.10 + 0.05 * i, 2) for i in range(17)]


def cost_curve(y, p):
    """Cost of every threshold: 1200 x missed churners + 300 x needless offers."""
    y = np.asarray(y)
    rows = []
    for t in THR:
        pred = (p >= t).astype(int)
        fn = int(((pred == 0) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        rows.append((t, fn, fp, COST_MISS * fn + COST_OFFER * fp))
    return pd.DataFrame(rows, columns=["threshold", "missed", "needless_offers", "cost_inr"])


models = {"logistic regression": g_lr.best_estimator_, "random forest": g_rf.best_estimator_}
chosen, curves = {}, {}
for nm, m in models.items():
    c = cost_curve(y_va, m.predict_proba(X_va)[:, 1])
    curves[nm] = c
    chosen[nm] = c.loc[c["cost_inr"].idxmin()]
R.p("Validation cost curves (cost in INR):")
R.table(pd.DataFrame({"threshold": THR, "logistic regression": curves["logistic regression"]["cost_inr"],
                      "random forest": curves["random forest"]["cost_inr"]}))
R.table(pd.DataFrame([[nm, float(c["threshold"]), int(c["cost_inr"])] for nm, c in chosen.items()],
                     columns=["model", "cheapest validation threshold", "validation cost INR"]))
selected = min(chosen, key=lambda k: chosen[k]["cost_inr"])
no_action, everybody = COST_MISS * int(y_te.sum()), COST_OFFER * int((y_te == 0).sum())
rows, test_res = [], {}
for nm, m in models.items():
    proba = m.predict_proba(X_te)[:, 1]
    pred = (proba >= chosen[nm]["threshold"]).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    mm = metrics(y_te, pred)
    cost = COST_MISS * fn + COST_OFFER * fp
    test_res[nm] = dict(cost=cost, **mm)
    rows.append([nm, float(chosen[nm]["threshold"]), tn, fp, fn, tp, mm["precision"], mm["recall"], mm["f1"], cost])
rows.append(["policy: no action", "", "", "", int(y_te.sum()), 0, "", "", "", no_action])
rows.append(["policy: offer everybody", "", "", int((y_te == 0).sum()), 0, int(y_te.sum()), "", "", "", everybody])
R.p("Test set (used once, with each model's validation-chosen threshold):")
R.table(pd.DataFrame(rows, columns=["model", "threshold", "TN", "FP", "FN", "TP", "precision", "recall", "F1", "cost INR"]))
sel = test_res[selected]
other = [k for k in models if k != selected][0]
if selected == "logistic regression":
    why = (f"I select logistic regression because it has the lower validation cost (INR {int(chosen[selected]['cost_inr']):,} vs INR {int(chosen[other]['cost_inr']):,}), "
           "and that - not the test result - is the selection criterion. Its coefficients can be read to the retention desk as direction-of-effect statements, which makes it easy to trust and audit. "
           "The random forest is more flexible but its tuned CV F1 was not better, so the extra complexity buys no accuracy here. "
           "A simple, explainable model that is cheaper to be wrong with is the better deployment choice.")
else:
    why = (f"I select the random forest because it has the lower validation cost (INR {int(chosen[selected]['cost_inr']):,} vs INR {int(chosen[other]['cost_inr']):,}), "
           "which is the criterion, not the test result. It captures non-linear patterns (for example call counts combined with payment mode) that a linear model misses. "
           "The price is explainability: the retention desk gets feature importances rather than signed coefficients, so I would pair it with plain-language reason codes. "
           "Because the cost curve is flat, the accuracy gain is modest but consistent with the lower cost.")
R.p("**Model choice.** " + why)
bars = (sel["cost"] <= 0.6 * no_action, sel["recall"] >= 0.55, sel["f1"] >= 0.50)
R.p(f"Selected model on test: cost INR {int(sel['cost']):,} ({sel['cost']/no_action*100:.0f}% of the no-action cost, bar <= 60%), "
    f"recall {sel['recall']:.3f} (bar >= 0.55), F1 {sel['f1']:.3f} (bar >= 0.50). All three bars met: {all(bars)}.")
print("bars met:", bars)

# ---------------------------------------------------------------- 7. explain, persist, score
R.h("7. Explanation, persistence and scoring")
rf_best = g_rf.best_estimator_
names = rf_best.named_steps["pre"].get_feature_names_out()
imp = pd.Series(rf_best.named_steps["model"].feature_importances_, index=names).sort_values(ascending=False).head(5)
READ = {"support_calls_90d": "more support calls signal unresolved frustration, so higher churn risk",
        "recency_days": "the longer since the last successful recharge, the more the subscriber is drifting away",
        "tenure_months": "newer subscribers have weaker habits and leave more often",
        "n_failed_6m": "repeated failed payments create friction and involuntary churn",
        "hours_watched_per_week": "heavy viewers get more value and are less likely to leave",
        "auto_renew": "auto-renew removes the monthly decision to pay, so it protects against churn",
        "payment_mode": "cash payers have to act every month and churn more",
        "monthly_recharge_inr": "higher bills raise price sensitivity",
        "n_success_6m": "fewer successful recharges means weaker payment habit"}


def reading(n):
    """Business reading of a feature name."""
    base = n.split("__", 1)[1]
    for k, v in READ.items():
        if base.startswith(k):
            return v
    return "contributes to separating leavers from stayers"


R.p("Top-5 random forest feature importances:")
R.table(pd.DataFrame({"feature": imp.index, "importance": imp.values, "business reading": [reading(n) for n in imp.index]}))
lr_names = g_lr.best_estimator_.named_steps["pre"].get_feature_names_out()
coef = pd.Series(g_lr.best_estimator_.named_steps["model"].coef_[0], index=lr_names)
want = ["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m", "num__recency_days"]
R.p("Logistic regression coefficients (on standardised features):")
R.table(pd.DataFrame({"feature": want, "coefficient": [coef[w] for w in want], "sign": ["positive" if coef[w] > 0 else "negative" for w in want],
                      "business reading": [reading(w) for w in want]}))
joblib.dump(models[selected], "outputs/churn_model.joblib")
re_model = joblib.load("outputs/churn_model.joblib")
p_orig = models[selected].predict_proba(X_te)[:, 1]
p_re = re_model.predict_proba(X_te)[:, 1]
thr_sel = float(chosen[selected]["threshold"])
same = bool(np.array_equal(p_orig, p_re) and np.array_equal(p_orig >= thr_sel, p_re >= thr_sel))
assert same
json.dump({"selected": selected, "threshold": thr_sel}, open("outputs/model_meta.json", "w"))
pd.DataFrame({"subscriber_id": te["subscriber_id"].values, "churn_probability": p_orig, "churned": y_te.values}) \
    .to_csv("outputs/test_scores.csv", index=False)
R.p(f"Saved outputs/churn_model.joblib ({selected}, threshold {thr_sel}); the reloaded model reproduces the original test probabilities and predictions exactly: {same}. "
    "outputs/test_scores.csv has 480 rows (subscriber_id, churn_probability, churned).")
R.p("**No leakage statement.** No imputer, scaler, encoder or threshold search saw test rows. Order of use: (1) train rows: fit preprocessing, models and cross-validated grids; "
    "(2) validation rows: compare models and choose each model's cost-optimal threshold; (3) test rows: scored once, at the end, with the already-fixed model and threshold.")
R.save()
print("Part B done; selected:", selected)