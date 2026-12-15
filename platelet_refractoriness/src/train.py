"""Train and internally validate an XGBoost model for platelet refractoriness.

Steps
  1. Repeated nested stratified cross-validation (outer 5x5, inner 3-fold
     random search) for XGBoost, with an L2 logistic regression baseline
     evaluated the same way. Tuning never sees the outer test fold.
  2. Discrimination (AUROC, AUPRC), calibration (Brier, intercept, slope),
     bootstrap 95% CIs on the out-of-fold predictions.
  3. Screening thresholds: sensitivity / specificity / PPV / NPV and the
     share of patients who would be sent for upfront antibody screening.
  4. Decision curve analysis: net benefit of "screen by model" versus
     "screen everyone" and "screen no one".
  5. Optional temporal validation (train on earlier, test on later patients).
  6. Final model refit on all data, SHAP explanations, saved bundle for
     predict.py.

Usage:
    python src/train.py data/patients_labelled.csv --out outputs [--temporal]
"""
import argparse
import json
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV,
                                     StratifiedKFold)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

import config as C

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load(path):
    df = pd.read_csv(path)
    missing = [c for c in C.feature_columns() + [C.TARGET] if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing columns in {path}: {missing}")
    df = df[df[C.TARGET].notna()].copy()
    for c in C.CATEGORICAL_FEATURES:
        df[c] = df[c].fillna("MISSING").astype(str).str.upper()
    for c in C.numeric_columns():
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def preprocessor(kind):
    cat = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    if kind == "xgb":   # XGBoost handles missing numeric values natively
        num = "passthrough"
    else:
        num = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scale", StandardScaler())])
    return ColumnTransformer([("num", num, C.numeric_columns()),
                              ("cat", cat, C.CATEGORICAL_FEATURES)],
                             verbose_feature_names_out=False)


def xgb_search(y, seed):
    pipe = Pipeline([("pre", preprocessor("xgb")),
                     ("model", XGBClassifier(objective="binary:logistic",
                                             eval_metric="logloss",
                                             tree_method="hist", n_jobs=1,
                                             random_state=seed))])
    return RandomizedSearchCV(
        pipe, C.XGB_SEARCH_SPACE, n_iter=C.N_SEARCH_ITER, scoring="neg_log_loss",
        cv=StratifiedKFold(C.INNER_FOLDS, shuffle=True, random_state=seed),
        random_state=seed, n_jobs=-1, refit=True)


def lr_search(y, seed):
    pipe = Pipeline([("pre", preprocessor("lr")),
                     ("model", LogisticRegression(max_iter=5000))])
    return GridSearchCV(
        pipe, {"model__C": [0.01, 0.03, 0.1, 0.3, 1, 3]}, scoring="neg_log_loss",
        cv=StratifiedKFold(C.INNER_FOLDS, shuffle=True, random_state=seed),
        n_jobs=-1, refit=True)


MODELS = {"XGBoost": xgb_search, "LogisticRegression": lr_search}


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _newton_logistic(X, y, offset=0.0, iters=100):
    """Unpenalised logistic fit by Newton-Raphson (no sklearn version quirks)."""
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        mu = 1 / (1 + np.exp(-(X @ beta + offset)))
        H = X.T @ (X * (mu * (1 - mu))[:, None]) + 1e-9 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - mu))
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return beta


def calibration_intercept_slope(y, p):
    lp = _logit(p)
    ones = np.ones((len(y), 1))
    slope = _newton_logistic(np.column_stack([ones, lp]), y)[1]
    # calibration-in-the-large: intercept with logit(p) as a fixed offset
    intercept = _newton_logistic(ones, y, offset=lp)[0]
    return intercept, slope


def metrics(y, p):
    a, b = calibration_intercept_slope(y, p)
    return {"auroc": roc_auc_score(y, p), "auprc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), "cal_intercept": a, "cal_slope": b}


def bootstrap_ci(y, p, n, seed):
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ("auroc", "auprc", "brier")}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        out["auroc"].append(roc_auc_score(y[i], p[i]))
        out["auprc"].append(average_precision_score(y[i], p[i]))
        out["brier"].append(brier_score_loss(y[i], p[i]))
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
            for k, v in out.items()}


def threshold_row(y, p, t):
    pred = p >= t
    tp, fp = np.sum(pred & (y == 1)), np.sum(pred & (y == 0))
    fn, tn = np.sum(~pred & (y == 1)), np.sum(~pred & (y == 0))
    div = lambda a, b: a / b if b else np.nan
    return {"threshold": round(float(t), 3),
            "sensitivity": div(tp, tp + fn), "specificity": div(tn, tn + fp),
            "ppv": div(tp, tp + fp), "npv": div(tn, tn + fn),
            "pct_flagged_for_screening": pred.mean(),
            "refractory_missed_per_100": 100 * fn / len(y)}


def threshold_for_sensitivity(y, p, target):
    fpr, tpr, thr = roc_curve(y, p)
    ok = np.where(tpr >= target)[0]
    return float(min(thr[ok[0]], 1.0))


def net_benefit(y, p, pts):
    n, prev = len(y), y.mean()
    rows = []
    for t in pts:
        pred = p >= t
        tp, fp = np.sum(pred & (y == 1)), np.sum(pred & (y == 0))
        w = t / (1 - t)
        rows.append({"threshold": t, "model": tp / n - fp / n * w,
                     "screen_all": prev - (1 - prev) * w, "screen_none": 0.0})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Cross-validation
# --------------------------------------------------------------------------
def nested_cv(X, y):
    oof = {m: np.zeros((C.OUTER_REPEATS, len(y))) for m in MODELS}
    per_repeat = {m: [] for m in MODELS}
    for r in range(C.OUTER_REPEATS):
        seed = C.RANDOM_STATE + r
        outer = StratifiedKFold(C.OUTER_FOLDS, shuffle=True, random_state=seed)
        for k, (tr, te) in enumerate(outer.split(X, y)):
            for name, make in MODELS.items():
                s = make(y[tr], seed).fit(X.iloc[tr], y[tr])
                oof[name][r, te] = s.predict_proba(X.iloc[te])[:, 1]
            print(f"  repeat {r + 1}/{C.OUTER_REPEATS} fold {k + 1}/{C.OUTER_FOLDS}",
                  end="\r", flush=True)
        for name in MODELS:
            per_repeat[name].append(metrics(y, oof[name][r]))
    print()
    return oof, per_repeat


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------
def plot_roc(y, probs, path):
    fig, ax = plt.subplots(figsize=(5, 5))
    for name, p in probs.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, label=f"{name} (AUROC {roc_auc_score(y, p):.2f})")
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1)
    ax.set(xlabel="1 - specificity", ylabel="Sensitivity",
           title="ROC (out-of-fold, repeated nested CV)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_calibration(y, probs, path, bins=10):
    fig, ax = plt.subplots(figsize=(5, 5))
    for name, p in probs.items():
        q = pd.qcut(p, bins, duplicates="drop")
        g = pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q", observed=True).mean()
        ax.plot(g["p"], g["y"], "o-", label=name, ms=4)
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1)
    lim = max(0.05, max(p.max() for p in probs.values()))
    ax.set(xlim=(0, lim), ylim=(0, lim), xlabel="Predicted risk",
           ylabel="Observed proportion refractory", title="Calibration (deciles)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_dca(dca, path):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(dca["threshold"], dca["model"], label="Screen if model risk >= threshold")
    ax.plot(dca["threshold"], dca["screen_all"], label="Screen all patients")
    ax.plot(dca["threshold"], dca["screen_none"], c="k", lw=1, label="Screen none")
    lo = min(-0.02, dca["model"].min() - 0.01)
    ax.set(ylim=(lo, max(dca["screen_all"].max(), dca["model"].max()) + 0.02),
           xlabel="Threshold probability", ylabel="Net benefit",
           title="Decision curve: upfront antibody screening")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def shap_outputs(final, X, out):
    pre, model = final.named_steps["pre"], final.named_steps["model"]
    Xt = pd.DataFrame(pre.transform(X), columns=pre.get_feature_names_out(),
                      index=X.index)
    from xgboost import DMatrix
    contrib = model.get_booster().predict(DMatrix(Xt), pred_contribs=True)[:, :-1]
    imp = pd.Series(np.abs(contrib).mean(0), index=Xt.columns)
    # collapse one-hot columns back to their source variable
    src = {c: next((f for f in C.CATEGORICAL_FEATURES if c.startswith(f + "_")), c)
           for c in Xt.columns}
    imp.groupby(src).sum().sort_values(ascending=False).rename("mean_abs_shap") \
        .to_csv(out / "shap_importance.csv")
    try:
        import shap
        shap.summary_plot(contrib, Xt, show=False, max_display=20)
        plt.title("SHAP: contribution to log-odds of refractoriness")
        plt.tight_layout(); plt.savefig(out / "shap_summary.png", dpi=150); plt.close()
    except ImportError:
        print("shap not installed: skipping beeswarm plot (importance CSV written)")
    return imp.groupby(src).sum().sort_values(ascending=False)


# --------------------------------------------------------------------------
def temporal_validation(df, out):
    if C.DATE_COL not in df.columns:
        print(f"--temporal requested but no '{C.DATE_COL}' column; skipping")
        return None
    df = df.sort_values(C.DATE_COL)
    cut = int(len(df) * 0.7)
    tr, te = df.iloc[:cut], df.iloc[cut:]
    res = {"train_period": f"{tr[C.DATE_COL].min()} to {tr[C.DATE_COL].max()}",
           "test_period": f"{te[C.DATE_COL].min()} to {te[C.DATE_COL].max()}",
           "n_train": len(tr), "n_test": len(te)}
    for name, make in MODELS.items():
        s = make(tr[C.TARGET].values, C.RANDOM_STATE).fit(
            tr[C.feature_columns()], tr[C.TARGET].values)
        p = s.predict_proba(te[C.feature_columns()])[:, 1]
        res[name] = metrics(te[C.TARGET].values, p)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", help="patient-level CSV with predictors and outcome")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--temporal", action="store_true",
                    help="also train on the earliest 70%% and test on the latest 30%%")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    df = load(a.data)
    X, y = df[C.feature_columns()], df[C.TARGET].values.astype(int)
    n_events = int(y.sum())
    print(f"{len(y)} patients, {n_events} refractory ({y.mean():.1%}), "
          f"{len(C.feature_columns())} candidate predictors")
    if n_events < 100:
        print(f"WARNING: only {n_events} events. Expect optimistic, unstable "
              "estimates; external/temporal validation is essential.")

    print("Repeated nested cross-validation ...")
    oof, per_rep = nested_cv(X, y)
    mean_p = {m: oof[m].mean(0) for m in MODELS}

    summary = {}
    for m in MODELS:
        rep = pd.DataFrame(per_rep[m])
        summary[m] = {"cv_mean": rep.mean().to_dict(), "cv_sd": rep.std().to_dict(),
                      "bootstrap_95ci": bootstrap_ci(y, mean_p[m], C.N_BOOTSTRAP,
                                                     C.RANDOM_STATE)}

    p = mean_p["XGBoost"]
    thr = threshold_for_sensitivity(y, p, C.TARGET_SENSITIVITY)
    cutoffs = sorted({thr, *[threshold_for_sensitivity(y, p, s) for s in (0.8, 0.95)],
                      0.1, 0.2, 0.3, 0.5})
    thr_table = pd.DataFrame([threshold_row(y, p, t) for t in cutoffs])
    thr_table.to_csv(out / "threshold_table.csv", index=False)
    dca = net_benefit(y, p, np.round(np.arange(0.02, 0.61, 0.01), 2))
    dca.to_csv(out / "decision_curve.csv", index=False)

    plot_roc(y, mean_p, out / "roc.png")
    plot_calibration(y, mean_p, out / "calibration.png")
    plot_dca(dca, out / "decision_curve.png")
    pd.DataFrame({C.ID_COL: df[C.ID_COL].values if C.ID_COL in df else np.arange(len(y)),
                  "y": y, **{f"p_{m}": v for m, v in mean_p.items()}}) \
        .to_csv(out / "oof_predictions.csv", index=False)

    temporal = temporal_validation(df, out) if a.temporal else None

    print("Fitting final model on all data ...")
    search = xgb_search(y, C.RANDOM_STATE).fit(X, y)
    final = search.best_estimator_
    importance = shap_outputs(final, X, out)

    joblib.dump({"model": final, "features": C.feature_columns(),
                 "categorical": C.CATEGORICAL_FEATURES, "threshold": thr,
                 "target_sensitivity": C.TARGET_SENSITIVITY,
                 "train_prevalence": float(y.mean()), "n_train": int(len(y)),
                 "best_params": search.best_params_,
                 "trained": datetime.now().isoformat(timespec="seconds")},
                out / "model_bundle.joblib")

    results = {"n": int(len(y)), "events": n_events, "prevalence": float(y.mean()),
               "models": summary, "screening_threshold": thr,
               "xgb_best_params": search.best_params_, "temporal_validation": temporal}
    (out / "metrics.json").write_text(json.dumps(results, indent=2, default=float))
    write_report(out, results, thr_table, importance)
    print(f"Done. See {out}/report.md")


def write_report(out, r, thr_table, importance):
    L = ["# Platelet refractoriness model: internal validation report", "",
         f"Generated {datetime.now():%Y-%m-%d %H:%M}. Cohort: **{r['n']} patients, "
         f"{r['events']} refractory ({r['prevalence']:.1%})**.", "",
         f"Validation: {C.OUTER_REPEATS}x repeated {C.OUTER_FOLDS}-fold nested CV "
         f"(inner {C.INNER_FOLDS}-fold tuning). CIs: {C.N_BOOTSTRAP} bootstrap "
         "resamples of the repeat-averaged out-of-fold predictions.", "",
         "## Discrimination and calibration", "",
         "| Model | AUROC (95% CI) | AUPRC (95% CI) | Brier | Cal. intercept | Cal. slope |",
         "|---|---|---|---|---|---|"]
    for m, s in r["models"].items():
        mu, ci = s["cv_mean"], s["bootstrap_95ci"]
        L.append(f"| {m} | {mu['auroc']:.3f} ({ci['auroc'][0]:.3f}-{ci['auroc'][1]:.3f}) "
                 f"| {mu['auprc']:.3f} ({ci['auprc'][0]:.3f}-{ci['auprc'][1]:.3f}) "
                 f"| {mu['brier']:.3f} | {mu['cal_intercept']:.2f} | {mu['cal_slope']:.2f} |")
    L += ["", "Ideal calibration: intercept 0, slope 1. Slope < 1 means predictions "
          "are too extreme (overfitting).", "",
          "If logistic regression performs as well as XGBoost, prefer it: it is "
          "simpler to audit and to publish as a score.", ""]
    if r["temporal_validation"]:
        t = r["temporal_validation"]
        L += ["## Temporal validation", "",
              f"Train {t['train_period']} (n={t['n_train']}); test {t['test_period']} "
              f"(n={t['n_test']}).", "", "| Model | AUROC | AUPRC | Brier | Slope |",
              "|---|---|---|---|---|"]
        for m in MODELS:
            x = t[m]
            L.append(f"| {m} | {x['auroc']:.3f} | {x['auprc']:.3f} | {x['brier']:.3f} "
                     f"| {x['cal_slope']:.2f} |")
        L.append("")
    L += ["## Screening thresholds (XGBoost, out-of-fold)", "",
          f"Recommended cut-off for upfront HLA/HPA antibody screening: "
          f"**{r['screening_threshold']:.3f}** (sensitivity >= {C.TARGET_SENSITIVITY:.0%}).",
          "", thr_table.to_markdown(index=False, floatfmt=".3f"), "",
          "## Decision curve", "",
          "![DCA](decision_curve.png)", "",
          "The model is useful at thresholds where its net benefit is above both "
          "'screen all' and 'screen none'.", "",
          "## Figures", "", "![ROC](roc.png) ![Calibration](calibration.png)", "",
          "## Most influential predictors (mean |SHAP|, final model)", "",
          importance.head(15).rename("mean_abs_shap").to_frame()
          .to_markdown(floatfmt=".3f"), "", "![SHAP](shap_summary.png)", ""]
    (out / "report.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
