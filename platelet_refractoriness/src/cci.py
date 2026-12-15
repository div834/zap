"""Derive the refractoriness outcome from a transfusion-level log.

    CCI = (post_count - pre_count) [x10^9/L] * 1000 * BSA [m^2] / dose [x10^11]

A patient is labelled refractory if, within FOLLOW_UP_DAYS of the index
transfusion, there are >= CONSECUTIVE_POOR_REQUIRED consecutive ABO-compatible
transfusions with a poor increment (1 h CCI < 7500, or 18-24 h CCI < 5000
when no 1 h count was taken).

Input CSV columns (see data/template_transfusions.csv):
    patient_id, tx_datetime, product_type, dose_e11 (blank = default),
    pre_plt, post_plt_1h, post_plt_24h, bsa, abo_compatible (1/0)

Usage:
    python src/cci.py transfusions.csv patients.csv -o patients_labelled.csv
"""
import argparse

import numpy as np
import pandas as pd

import config as C


def compute_cci(tx: pd.DataFrame) -> pd.DataFrame:
    tx = tx.copy()
    tx["tx_datetime"] = pd.to_datetime(tx["tx_datetime"])
    default = tx["product_type"].str.upper().map(C.DEFAULT_DOSE_E11)
    if "n_units" in tx:   # e.g. a pool of 4-6 RDP units
        default = default * pd.to_numeric(tx["n_units"], errors="coerce").fillna(1)
    tx["dose_e11"] = pd.to_numeric(tx.get("dose_e11"), errors="coerce").fillna(default)
    for h in ("1h", "24h"):
        inc = tx[f"post_plt_{h}"] - tx["pre_plt"]
        tx[f"cci_{h}"] = inc * 1000 * tx["bsa"] / tx["dose_e11"]
    poor_1h = tx["cci_1h"] < C.CCI_1H_THRESHOLD
    poor_24h = tx["cci_24h"] < C.CCI_24H_THRESHOLD
    # 1 h result takes priority; fall back to 24 h; NaN if neither measured
    tx["poor_increment"] = np.where(
        tx["cci_1h"].notna(), poor_1h,
        np.where(tx["cci_24h"].notna(), poor_24h, np.nan))
    return tx


def label_patients(tx: pd.DataFrame) -> pd.DataFrame:
    tx = compute_cci(tx).sort_values(["patient_id", "tx_datetime"])
    rows = []
    for pid, g in tx.groupby("patient_id", sort=False):
        index_dt = g["tx_datetime"].iloc[0]
        first_cci = g["cci_1h"].iloc[0]
        win = g[(g["tx_datetime"] - index_dt).dt.days <= C.FOLLOW_UP_DAYS]
        # only evaluable transfusions: ABO-compatible with a measured increment
        ev = win[(win["abo_compatible"] == 1) & win["poor_increment"].notna()]
        run, refractory, onset = 0, 0, pd.NaT
        for _, r in ev.iterrows():
            run = run + 1 if r["poor_increment"] == 1 else 0
            if run >= C.CONSECUTIVE_POOR_REQUIRED:
                refractory, onset = 1, r["tx_datetime"]
                break
        rows.append({
            "patient_id": pid,
            "index_date": index_dt.date(),
            "n_evaluable_tx": len(ev),
            "first_cci_1h": first_cci,
            C.TARGET: refractory,
            "days_to_refractory": (onset - index_dt).days if refractory else np.nan,
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("transfusions")
    ap.add_argument("patients", help="patient-level predictors CSV")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--min-evaluable", type=int, default=C.CONSECUTIVE_POOR_REQUIRED,
                    help="exclude patients with fewer evaluable transfusions "
                         "(outcome cannot be assessed)")
    a = ap.parse_args()

    labels = label_patients(pd.read_csv(a.transfusions))
    pts = pd.read_csv(a.patients)
    drop = [c for c in labels.columns if c in pts.columns and c != "patient_id"]
    df = pts.drop(columns=drop).merge(labels, on="patient_id", how="inner")
    n0 = len(df)
    df = df[df["n_evaluable_tx"] >= a.min_evaluable]
    df.to_csv(a.out, index=False)
    print(f"{len(df)} patients labelled ({n0 - len(df)} excluded: "
          f"<{a.min_evaluable} evaluable transfusions). "
          f"Refractory: {df[C.TARGET].sum()} ({df[C.TARGET].mean():.1%})")


if __name__ == "__main__":
    main()
