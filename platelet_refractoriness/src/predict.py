"""Score new patients at their first platelet transfusion.

Usage:
    python src/predict.py outputs/model_bundle.joblib new_patients.csv|.xlsx -o scored.csv

Output adds: risk (predicted probability), risk_group, suggested_action,
and the top 3 factors pushing this patient's risk up.

This is decision support only: the cut-off and suggested actions must be
approved locally (transfusion committee) after validation on your own data.
"""
import argparse

import joblib
import numpy as np
import pandas as pd
from xgboost import DMatrix

from tables import read_table

HIGH_ACTION = ("Upfront HLA class I (+/- HPA) antibody screen; if positive, issue "
               "crossmatched / HLA-selected SDAP. Check 1 h CCI after each transfusion.")
LOW_ACTION = ("Standard platelet support. Check 1 h CCI; if 2 consecutive "
              "ABO-compatible CCIs < 7500, investigate for refractoriness.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle")
    ap.add_argument("data")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--threshold", type=float, help="override saved cut-off")
    a = ap.parse_args()

    b = joblib.load(a.bundle)
    df = read_table(a.data, "Patients")
    missing = [c for c in b["features"] if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing columns: {missing}")
    X = df[b["features"]].copy()
    for c in b["categorical"]:
        X[c] = X[c].fillna("MISSING").astype(str).str.upper()
    num = [c for c in b["features"] if c not in b["categorical"]]
    X[num] = X[num].apply(pd.to_numeric, errors="coerce")

    model = b["model"]
    thr = a.threshold if a.threshold is not None else b["threshold"]
    risk = model.predict_proba(X)[:, 1]

    pre, xgb = model.named_steps["pre"], model.named_steps["model"]
    Xt = pd.DataFrame(pre.transform(X), columns=pre.get_feature_names_out())
    contrib = xgb.get_booster().predict(DMatrix(Xt), pred_contribs=True)[:, :-1]
    names = np.array(Xt.columns)
    top = [", ".join(f"{names[j]}={Xt.iloc[i, j]:g}" for j in np.argsort(-row)[:3]
                     if row[j] > 0) for i, row in enumerate(contrib)]

    df["risk"] = risk.round(3)
    df["risk_group"] = np.where(risk >= thr, "HIGH", "LOW")
    df["suggested_action"] = np.where(risk >= thr, HIGH_ACTION, LOW_ACTION)
    df["top_risk_factors"] = top
    df.to_csv(a.out, index=False)
    print(f"Scored {len(df)} patients with cut-off {thr:.3f}: "
          f"{(risk >= thr).sum()} HIGH risk -> {a.out}")


if __name__ == "__main__":
    main()
