"""Generate a SYNTHETIC cohort to test the pipeline end to end.

These are made-up patients. The risk relationships are loosely based on
published risk factors (parity, prior donor exposure, non-leukoreduced
products, splenomegaly, fever/sepsis, DIC, amphotericin, HSCT) but the
numbers mean nothing clinically. Never report results from this data.

Usage:
    python src/synthetic.py --n 600 --outdir data/synthetic
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def make_patients(n, rng):
    female = rng.binomial(1, 0.45, n)
    age = np.clip(rng.normal(42, 17, n), 15, 85).round()
    diagnosis = rng.choice(["AML", "ALL", "MDS", "AA", "LYMPHOMA", "MYELOMA", "OTHER"],
                           n, p=[.35, .2, .1, .1, .12, .08, .05])
    phase = rng.choice(["INDUCTION", "CONSOLIDATION", "SALVAGE", "HSCT", "SUPPORTIVE"],
                       n, p=[.4, .2, .15, .15, .1])
    n_preg = np.where(female == 1, rng.poisson(1.6 * (age > 22), n), 0)
    prior_rbc = rng.poisson(np.where(diagnosis == "AA", 10, 4))
    prior_rdp = rng.poisson(np.where(np.isin(diagnosis, ["AA", "MDS"]), 12, 4))
    prior_sdap = rng.poisson(1.5, n)
    non_lr = rng.binomial(1, 0.35, n)
    prior_tx = rng.binomial(1, np.where(phase == "SALVAGE", 0.25, 0.05))
    spleen = np.where(rng.random(n) < 0.2, rng.gamma(2, 3, n), 0).round(1)
    fever = rng.binomial(1, 0.3, n)
    sepsis = rng.binomial(1, 0.12 + 0.15 * fever)
    dic = rng.binomial(1, np.where(diagnosis == "AML", 0.12, 0.04))
    df = pd.DataFrame({
        "patient_id": [f"P{i:04d}" for i in range(n)],
        "age": age, "female": female,
        "bsa": np.clip(rng.normal(1.65 - 0.12 * female, 0.18, n), 1.1, 2.4).round(2),
        "diagnosis": diagnosis, "treatment_phase": phase,
        "n_pregnancies": n_preg,
        "prior_rbc_units": prior_rbc, "prior_rdp_units": prior_rdp,
        "prior_sdap_units": prior_sdap,
        "prior_non_leukoreduced": non_lr, "prior_transplant": prior_tx,
        "allo_hsct_planned": rng.binomial(1, np.where(phase == "HSCT", .9, .1)),
        "baseline_plt": np.clip(rng.gamma(2, 8, n), 2, 90).round(),
        "baseline_hb": np.clip(rng.normal(8, 1.3, n), 4, 13).round(1),
        "baseline_wbc": np.clip(rng.lognormal(1, 1.2, n), 0.1, 150).round(1),
        "albumin": np.clip(rng.normal(3.4, 0.5, n), 1.8, 5).round(1),
        "spleen_size_cm": spleen,
        "fever_at_index": fever, "sepsis_at_index": sepsis, "dic_at_index": dic,
        "active_bleeding": rng.binomial(1, 0.15, n),
        "vod_sos": rng.binomial(1, np.where(phase == "HSCT", .08, .01)),
        "gvhd": rng.binomial(1, np.where(phase == "HSCT", .1, 0)),
        "amphotericin": rng.binomial(1, 0.2, n),
        "vancomycin": rng.binomial(1, 0.35, n),
        "heparin": rng.binomial(1, 0.05, n),
        "atg": rng.binomial(1, np.where(diagnosis == "AA", .5, .03)),
    })
    # introduce some missingness, as in real records
    for c in ["albumin", "n_pregnancies", "spleen_size_cm", "prior_rdp_units"]:
        df.loc[rng.random(n) < 0.08, c] = np.nan
    return df


def latent_risk(df, rng):
    exposures = df["prior_rdp_units"].fillna(4) + df["prior_sdap_units"]
    lp = (-3.5
          + 0.45 * np.minimum(df["n_pregnancies"].fillna(0), 4)
          + 0.9 * np.log1p(exposures) - 0.9
          + 0.8 * df["prior_non_leukoreduced"]
          + 0.6 * df["prior_transplant"]
          + 0.12 * df["spleen_size_cm"].fillna(0)
          + 0.6 * df["fever_at_index"] + 0.7 * df["sepsis_at_index"]
          + 0.8 * df["dic_at_index"] + 0.5 * df["amphotericin"]
          + 0.6 * df["vod_sos"] + 0.5 * df["gvhd"]
          + 0.4 * (df["diagnosis"] == "AA")
          + 0.5 * (df["n_pregnancies"].fillna(0) > 0) * df["prior_non_leukoreduced"])
    return rng.binomial(1, 1 / (1 + np.exp(-lp)))


def make_transfusions(df, refractory, rng):
    rows = []
    start = pd.Timestamp("2021-01-01")
    for (_, p), ref in zip(df.iterrows(), refractory):
        t = start + pd.Timedelta(days=int(rng.integers(0, 4 * 365)))
        n_tx = int(rng.integers(3, 16))
        onset = int(rng.integers(0, max(1, n_tx - 2))) if ref else 10**6
        for k in range(n_tx):
            prod = "SDAP" if rng.random() < 0.6 else "RDP"
            dose = 3.0 * rng.uniform(.9, 1.4) if prod == "SDAP" else 0.55 * 4 * rng.uniform(.9, 1.2)
            pre = max(2, rng.normal(10, 4))
            cci = rng.normal(4000, 1500) if k >= onset else rng.normal(14000, 4000)
            cci = max(cci, -500)
            inc = cci * dose / (1000 * p["bsa"])
            post1 = pre + inc if rng.random() > 0.1 else np.nan
            post24 = pre + inc * rng.uniform(0.4, 0.8)
            rows.append({
                "patient_id": p["patient_id"], "tx_datetime": t,
                "product_type": prod,
                "dose_e11": round(dose, 2) if prod == "SDAP" else np.nan,
                "pre_plt": round(pre), "post_plt_1h": None if np.isnan(post1) else round(post1),
                "post_plt_24h": round(post24), "bsa": p["bsa"],
                "abo_compatible": int(rng.random() > 0.1),
            })
            t += pd.Timedelta(days=int(rng.integers(1, 5)))
    tx = pd.DataFrame(rows)
    # RDP rows without dose: default per-unit dose would be wrong for a pool
    tx.loc[tx["product_type"] == "RDP", "dose_e11"] = 0.55 * 4
    return tx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--outdir", default="data/synthetic")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    pts = make_patients(a.n, rng)
    tx = make_transfusions(pts, latent_risk(pts, rng), rng)
    pts.to_csv(out / "patients.csv", index=False)
    tx.to_csv(out / "transfusions.csv", index=False)
    print(f"wrote {len(pts)} patients, {len(tx)} transfusions to {out}/ (SYNTHETIC)")


if __name__ == "__main__":
    main()
