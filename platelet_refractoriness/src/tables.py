"""Read patient / transfusion tables from CSV or from the Excel workbook."""
import pandas as pd

import config as C


def read_table(path, sheet):
    """Read a CSV, or one sheet ('Patients' / 'Transfusions') of an .xlsx file.

    Drops blank rows (the workbook has pre-filled formula rows) and the
    example rows whose patient_id starts with 'EXAMPLE'.
    """
    path = str(path)
    if path.lower().endswith((".xlsx", ".xlsm")):
        df = pd.read_excel(path, sheet_name=sheet)
    else:
        df = pd.read_csv(path)
    ids = df[C.ID_COL].astype("string").str.strip()
    keep = ids.notna() & (ids != "") & ~ids.str.upper().str.startswith("EXAMPLE", na=False)
    df = df[keep].copy()
    df[C.ID_COL] = ids[keep]
    # formula cells left blank come through as empty strings
    return df.replace(r"^\s*$", pd.NA, regex=True).infer_objects()
