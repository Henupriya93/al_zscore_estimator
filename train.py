"""A/L Z-score predictor: data cleaning, baseline, LightGBM tuning, evaluation.
Run:  python train.py
"""
import os, json, time
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance
import lightgbm as lgb

SEED = 42
CSV = "data/2020_al_data_kaggle_upload_new_old_syllabi.csv"
GRADE = {"A": 4, "B": 3, "C": 2, "S": 1, "F": 0}
CAT = ["stream", "syllabus", "sub1", "sub2", "sub3"]
NUM = ["g1", "g2", "g3", "ge", "cgt"]
FEATURES = CAT + NUM
log = {}

# ---------- 1. Load and clean ----------
raw = pd.read_csv(CSV, low_memory=False)
log["rows_raw"] = len(raw)
df = raw.copy()
df["z"] = pd.to_numeric(df["Zscore"], errors="coerce")        # target; non-numeric => no Z-score
df = df[df["z"].notna()]
log["rows_with_zscore"] = len(df)
for i in (1, 2, 3):                                           # letter grades -> ordinal 0..4
    df[f"g{i}"] = df[f"sub{i}_r"].map(GRADE)
df = df.dropna(subset=["g1", "g2", "g3"])                      # drop Absent / Withheld / malformed
# Canonical subject order: the three subject slots are mostly fixed by subject in the raw data,
# so we sort each student's (subject, grade) pairs by the subject's average slot position.
# The app applies exactly the same ordering, so the order a user types subjects in does not matter.
slot_pos = (pd.concat([pd.DataFrame({"s": df[f"sub{i}"].to_numpy(), "p": i}) for i in (1, 2, 3)])
            .groupby("s")["p"].mean().round(3))
SUBJECT_RANK = {s: (float(p), s) for s, p in slot_pos.items()}
def _key(s): return SUBJECT_RANK[s]
subs = df[["sub1", "sub2", "sub3"]].to_numpy(); grs = df[["g1", "g2", "g3"]].to_numpy()
rk = np.vectorize(lambda s: SUBJECT_RANK[s][0])(subs) + np.arange(3) * 1e-6   # stable tie-break
order = np.argsort(rk, axis=1)
df[["sub1", "sub2", "sub3"]] = np.take_along_axis(subs, order, axis=1)
df[["g1", "g2", "g3"]] = np.take_along_axis(grs, order, axis=1)
df["ge"] = df["ge_r"].map(GRADE)                               # General English grade (Absent -> NaN)
df["cgt"] = pd.to_numeric(df["cgt_r"], errors="coerce")        # Common General Test (Absent -> NaN)
df["stream"] = df["stream"].replace({"-": "NOT RECORDED"})
df["syllabus"] = df["syllabus"].str.lower()
# Leakage columns (district_rank, island_rank derive from the Z-score) and personal data
# (index, birth date, gender) are intentionally NOT used.
df = df[FEATURES + ["z"]].reset_index(drop=True)
log["rows_final"] = len(df)
log["missing_pct"] = (df[FEATURES].isna().mean() * 100).round(2).to_dict()
for c in CAT:
    df[c] = df[c].astype("category")
log["subjects"] = sorted(set(df.sub1.astype(str)) | set(df.sub2.astype(str)) | set(df.sub3.astype(str)))
log["streams"] = sorted(df.stream.astype(str).unique())
print(json.dumps({k: log[k] for k in ("rows_raw", "rows_with_zscore", "rows_final", "missing_pct")}, indent=1))

X, y = df[FEATURES], df["z"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED)
log["n_train"], log["n_test"] = len(Xtr), len(Xte)

def scores(y_true, pred):
    return {"MAE": float(mean_absolute_error(y_true, pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, pred))),
            "R2": float(r2_score(y_true, pred))}

# ---------- 2. Baseline: Linear Regression ----------
pre = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
    ("num", SimpleImputer(strategy="median"), NUM)])
baseline = Pipeline([("pre", pre), ("lr", LinearRegression())]).fit(Xtr, ytr)
log["baseline"] = scores(yte, baseline.predict(Xte))
print("Baseline LinearRegression:", log["baseline"])

# ---------- 3. LightGBM with randomized hyperparameter search ----------
space = {
    "num_leaves": [15, 31, 63, 127],
    "learning_rate": [0.03, 0.05, 0.1],
    "n_estimators": [200, 400, 600],
    "min_child_samples": [20, 50, 100],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.7, 0.85, 1.0],
    "reg_lambda": [0.0, 1.0, 5.0],
}
sub = Xtr.sample(60000, random_state=SEED)                      # tune on a 60k subsample for speed
t0 = time.time()
search = RandomizedSearchCV(
    lgb.LGBMRegressor(subsample_freq=1, random_state=SEED, verbose=-1, n_jobs=-1),
    space, n_iter=20, cv=3, scoring="neg_mean_absolute_error", random_state=SEED, n_jobs=1)
search.fit(sub, ytr.loc[sub.index])
log["best_params"] = search.best_params_
log["cv_mae_subsample"] = float(-search.best_score_)
log["tuning_seconds"] = round(time.time() - t0, 1)
print("Best params:", search.best_params_, "CV MAE", round(-search.best_score_, 4))

model = lgb.LGBMRegressor(subsample_freq=1, random_state=SEED, verbose=-1, n_jobs=-1,
                          **search.best_params_).fit(Xtr, ytr)
pred = model.predict(Xte)
log["lightgbm"] = scores(yte, pred)
log["improvement_mae_pct"] = round(100 * (1 - log["lightgbm"]["MAE"] / log["baseline"]["MAE"]), 2)
print("LightGBM:", log["lightgbm"], "| MAE improvement %", log["improvement_mae_pct"])

# ---------- 4. Explainability and plots ----------
pi = permutation_importance(model, Xte.sample(20000, random_state=SEED), yte.loc[Xte.sample(20000, random_state=SEED).index],
                            n_repeats=3, random_state=SEED, scoring="neg_mean_absolute_error")
imp = pd.Series(pi.importances_mean, index=FEATURES).sort_values()
log["permutation_importance_mae"] = imp.sort_values(ascending=False).round(4).to_dict()
os.makedirs("assets", exist_ok=True)
plt.figure(figsize=(6, 4)); imp.plot.barh(color="#2a6fdb")
plt.xlabel("Increase in MAE when feature is shuffled"); plt.title("Permutation importance"); plt.tight_layout()
plt.savefig("assets/feature_importance.png", dpi=150); plt.close()

plt.figure(figsize=(5.5, 5)); idx = np.random.RandomState(SEED).choice(len(yte), 4000, replace=False)
plt.scatter(yte.values[idx], pred[idx], s=5, alpha=.35, color="#2a6fdb")
lim = [yte.min(), yte.max()]; plt.plot(lim, lim, "r--", lw=1)
plt.xlabel("Actual Z-score"); plt.ylabel("Predicted Z-score"); plt.title("LightGBM: predicted vs actual (test)"); plt.tight_layout()
plt.savefig("assets/pred_vs_actual.png", dpi=150); plt.close()

plt.figure(figsize=(6, 4)); plt.hist(yte.values - pred, bins=60, color="#2a6fdb")
plt.xlabel("Error (actual - predicted)"); plt.ylabel("Students"); plt.title("Residual distribution (test)"); plt.tight_layout()
plt.savefig("assets/residuals.png", dpi=150); plt.close()

plt.figure(figsize=(5, 4)); m = ["MAE", "RMSE"]
w = .35; xs = np.arange(2)
plt.bar(xs - w/2, [log["baseline"][k] for k in m], w, label="Linear Regression", color="#9aa5b1")
plt.bar(xs + w/2, [log["lightgbm"][k] for k in m], w, label="LightGBM", color="#2a6fdb")
plt.xticks(xs, m); plt.ylabel("Error (Z-score units)"); plt.legend(); plt.title("Baseline vs LightGBM"); plt.tight_layout()
plt.savefig("assets/model_comparison.png", dpi=150); plt.close()

# error by stream
te = Xte.assign(y=yte, p=pred); te["ae"] = (te.y - te.p).abs()
log["mae_by_stream"] = te.groupby("stream", observed=True)["ae"].mean().round(4).to_dict()
log["mae_by_stream_baseline"] = (Xte.assign(ae=(yte - baseline.predict(Xte)).abs())
                                 .groupby("stream", observed=True)["ae"].mean().round(4).to_dict())
print("MAE by stream:", log["mae_by_stream"])
log["z_range"] = [float(y.min()), float(y.max())]
log["z_quantiles"] = np.percentile(y, np.arange(0, 101)).round(4).tolist()
_c, _e = np.histogram(y, bins=40)
log["z_hist"] = {"edges": _e.round(4).tolist(), "counts": _c.tolist()}
log["subject_rank"] = {k: v[0] for k, v in SUBJECT_RANK.items()}

# ---------- 5. Save ----------
joblib.dump({"model": model, "features": FEATURES, "cat": CAT, "num": NUM,
             "subject_rank": {k: v[0] for k, v in SUBJECT_RANK.items()}, "z_quantiles": log["z_quantiles"],
             "categories": {c: [str(v) for v in df[c].cat.categories] for c in CAT}}, "model.pkl", compress=3)
json.dump(log, open("metrics.json", "w"), indent=2)
print("Saved model.pkl, metrics.json, assets/*.png")
