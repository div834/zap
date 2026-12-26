"""Build the Excel data-collection workbook: data/data_collection_template.xlsx

Sheets: Instructions, Patients, Transfusions, Data_Dictionary, Lists (hidden).
Row 1 of Patients / Transfusions holds the exact column names the pipeline
reads, so do not rename them. Row 2 is an example (patient_id EXAMPLE001),
which the pipeline ignores.

Usage:
    python src/make_excel_template.py
"""
from pathlib import Path

from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

OUT = Path(__file__).resolve().parent.parent / "data" / "data_collection_template.xlsx"
PAT_ROWS, TX_ROWS = 2000, 30000

FONT = Font(name="Arial", size=10)
HEAD = Font(name="Arial", size=10, bold=True, color="FFFFFF")
INPUT_FILL = PatternFill("solid", fgColor="FFFF00")     # yellow: fill in
FORMULA_FILL = PatternFill("solid", fgColor="D9D9D9")   # grey: automatic
OUTCOME_FILL = PatternFill("solid", fgColor="C6E0B4")   # green: outcome data
HEAD_FILL = {"input": PatternFill("solid", fgColor="1F4E78"),
             "formula": PatternFill("solid", fgColor="595959"),
             "outcome": PatternFill("solid", fgColor="375623")}
EXAMPLE_FONT = Font(name="Arial", size=10, italic=True, color="0000FF")
THIN = Border(bottom=Side(style="thin", color="BFBFBF"))

LISTS = {
    "diagnosis": ["AML", "ALL", "MDS", "AA", "LYMPHOMA", "MYELOMA", "OTHER"],
    "treatment_phase": ["INDUCTION", "CONSOLIDATION", "SALVAGE", "HSCT", "SUPPORTIVE"],
    "product_type": ["SDAP", "RDP", "BC"],
    "antibody": ["POS", "NEG", "NOT_DONE"],
    "abo_group": ["A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"],
}

# (name, kind, validation, unit, definition, example)
#   kind: input | formula | outcome
#   validation: ("list", key) | ("bin",) | ("num", min, max) | ("int", min, max)
#               | ("date",) | None
PATIENTS = [
    ("patient_id", "input", None, "text", "Pseudonymised study ID (no name or MRN)", "EXAMPLE001"),
    ("index_date", "input", ("date",), "date", "Date of FIRST platelet transfusion of this episode at our centre (time zero)", "2024-03-14"),
    ("age", "input", ("int", 1, 100), "years", "Age at index", 38),
    ("female", "input", ("bin",), "0/1", "1 = female, 0 = male", 1),
    ("height_cm", "input", ("num", 50, 220), "cm", "Height (used to calculate BSA)", 158),
    ("weight_kg", "input", ("num", 5, 200), "kg", "Weight at index (used to calculate BSA)", 56),
    ("bsa", "formula", ("num", 0.3, 3), "m2", "Mosteller BSA, calculated from height and weight. You may overwrite it with a measured value", None),
    ("diagnosis", "input", ("list", "diagnosis"), "list", "Primary haematological diagnosis", "AML"),
    ("treatment_phase", "input", ("list", "treatment_phase"), "list", "Phase of therapy at index", "INDUCTION"),
    ("n_pregnancies", "input", ("int", 0, 20), "count", "Gravidity, including miscarriage or abortion. 0 for males. Leave blank if unknown", 3),
    ("prior_rbc_units", "input", ("int", 0, 500), "units", "Red cell units received BEFORE index, at any hospital", 6),
    ("prior_rdp_units", "input", ("int", 0, 500), "units", "Random-donor platelet units BEFORE index (count each donor unit in a pool)", 8),
    ("prior_sdap_units", "input", ("int", 0, 200), "units", "Single-donor apheresis platelet units BEFORE index", 1),
    ("prior_non_leukoreduced", "input", ("bin",), "0/1", "Ever received non-leukoreduced blood products", 1),
    ("prior_transplant", "input", ("bin",), "0/1", "Previous HSCT or solid organ transplant", 0),
    ("allo_hsct_planned", "input", ("bin",), "0/1", "Allogeneic HSCT in this episode", 0),
    ("baseline_plt", "input", ("num", 0, 1000), "x10^9/L", "Platelet count just before the index transfusion", 8),
    ("baseline_hb", "input", ("num", 2, 20), "g/dL", "Haemoglobin at index", 7.6),
    ("baseline_wbc", "input", ("num", 0, 500), "x10^9/L", "Total leucocyte count at index", 1.2),
    ("albumin", "input", ("num", 1, 6), "g/dL", "Serum albumin within 72 h before index", 3.1),
    ("spleen_size_cm", "input", ("num", 0, 30), "cm", "Spleen below costal margin (clinical or USG). 0 if not enlarged", 0),
    ("fever_at_index", "input", ("bin",), "0/1", "Temperature >= 38.3 C within 24 h of index", 1),
    ("sepsis_at_index", "input", ("bin",), "0/1", "Clinical or culture-proven sepsis at index", 0),
    ("dic_at_index", "input", ("bin",), "0/1", "ISTH overt DIC score >= 5 at index", 0),
    ("active_bleeding", "input", ("bin",), "0/1", "WHO grade >= 2 bleeding at index", 0),
    ("vod_sos", "input", ("bin",), "0/1", "Veno-occlusive disease / sinusoidal obstruction syndrome", 0),
    ("gvhd", "input", ("bin",), "0/1", "Active graft-versus-host disease", 0),
    ("amphotericin", "input", ("bin",), "0/1", "Receiving amphotericin B at index", 1),
    ("vancomycin", "input", ("bin",), "0/1", "Receiving vancomycin at index", 0),
    ("heparin", "input", ("bin",), "0/1", "Receiving heparin at index", 0),
    ("atg", "input", ("bin",), "0/1", "Received ATG in the last 14 days", 0),
    ("abo_group", "input", ("list", "abo_group"), "list", "Patient ABO/RhD group (descriptive only, not a predictor)", "B+"),
    ("hla_class1_antibody", "outcome", ("list", "antibody"), "list", "HLA class I antibody screen result, if done at any time (OUTCOME data, not a predictor)", "NOT_DONE"),
    ("hpa_antibody", "outcome", ("list", "antibody"), "list", "HPA antibody result, if done (OUTCOME data, not a predictor)", "NOT_DONE"),
]

TRANSFUSIONS = [
    ("patient_id", "input", None, "text", "Same study ID as on the Patients sheet", "EXAMPLE001"),
    ("tx_datetime", "input", ("date",), "date time", "Start of the platelet transfusion (yyyy-mm-dd hh:mm)", "2024-03-14 10:30"),
    ("product_type", "input", ("list", "product_type"), "list", "SDAP, RDP or BC (buffy-coat)", "SDAP"),
    ("n_units", "input", ("int", 1, 12), "count", "Donor units in this transfusion: 1 for SDAP, e.g. 4-6 for an RDP pool", 1),
    ("dose_e11", "input", ("num", 0.1, 10), "x10^11", "Measured platelet content of the bag or pool from component QC. Leave blank to use the default (SDAP 3.0, RDP 0.55/unit, BC 0.6/unit)", 3.4),
    ("pre_plt", "input", ("num", 0, 1000), "x10^9/L", "Platelet count within 12 h BEFORE the transfusion", 6),
    ("post_plt_1h", "input", ("num", 0, 1000), "x10^9/L", "Count 10-60 min after the transfusion ends. Blank if not done", 31),
    ("post_plt_24h", "input", ("num", 0, 1000), "x10^9/L", "Count 18-24 h after the transfusion. Blank if not done", 22),
    ("bsa", "formula", ("num", 0.3, 3), "m2", "Looked up from the Patients sheet. Overwrite if BSA changed", None),
    ("abo_compatible", "input", ("bin",), "0/1", "1 if ABO-identical or compatible. Only these count towards the outcome", 1),
    ("dose_used", "formula", None, "x10^11", "Dose used for the CCI: measured dose, otherwise default x n_units", None),
    ("cci_1h", "formula", None, "", "1 h corrected count increment (automatic)", None),
    ("cci_24h", "formula", None, "", "18-24 h corrected count increment (automatic)", None),
    ("poor_increment", "formula", None, "0/1", "1 if 1 h CCI < 7500 (or 24 h CCI < 5000 when no 1 h count)", None),
]


def col(spec, name):
    return get_column_letter([s[0] for s in spec].index(name) + 1)


def formulas_patients(r):
    h, w = col(PATIENTS, "height_cm"), col(PATIENTS, "weight_kg")
    return {"bsa": f'=IF(AND(ISNUMBER({h}{r}),ISNUMBER({w}{r})),ROUND(SQRT({h}{r}*{w}{r}/3600),2),"")'}


def formulas_transfusions(r):
    c = lambda n: f"{col(TRANSFUSIONS, n)}{r}"
    pid_p, bsa_p = col(PATIENTS, "patient_id"), col(PATIENTS, "bsa")
    dose = c("dose_used")
    cci = lambda post: (f'=IF(AND(ISNUMBER({c("pre_plt")}),ISNUMBER({c(post)}),'
                        f'ISNUMBER({c("bsa")}),ISNUMBER({dose})),'
                        f'ROUND(({c(post)}-{c("pre_plt")})*1000*{c("bsa")}/{dose},0),"")')
    return {
        "bsa": (f'=IF({c("patient_id")}="","",IFERROR(INDEX(Patients!${bsa_p}:${bsa_p},'
                f'MATCH({c("patient_id")},Patients!${pid_p}:${pid_p},0)),""))'),
        "dose_used": (f'=IF(ISNUMBER({c("dose_e11")}),{c("dose_e11")},'
                      f'IF({c("product_type")}="","",IF({c("product_type")}="SDAP",3,'
                      f'IF({c("product_type")}="BC",0.6,0.55))*IF(ISNUMBER({c("n_units")}),{c("n_units")},1)))'),
        "cci_1h": cci("post_plt_1h"),
        "cci_24h": cci("post_plt_24h"),
        "poor_increment": (f'=IF(ISNUMBER({c("cci_1h")}),IF({c("cci_1h")}<7500,1,0),'
                           f'IF(ISNUMBER({c("cci_24h")}),IF({c("cci_24h")}<5000,1,0),""))'),
    }


def build_sheet(wb, title, spec, n_rows, formula_fn, list_ranges):
    ws = wb.create_sheet(title)
    for j, (name, kind, val, unit, desc, example) in enumerate(spec, start=1):
        L = get_column_letter(j)
        h = ws.cell(1, j, name)
        h.font, h.fill = HEAD, HEAD_FILL[kind]
        h.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        h.comment = Comment(f"{desc}" + (f"\nUnit: {unit}" if unit else ""), "Template",
                            width=320, height=110)
        ws.column_dimensions[L].width = max(12, min(len(name) + 4, 26))

        dv = None
        if val is not None:
            t = val[0]
            if t == "list":
                dv = DataValidation(type="list", formula1=list_ranges[val[1]], allow_blank=True)
            elif t == "bin":
                dv = DataValidation(type="list", formula1='"0,1"', allow_blank=True)
            elif t in ("num", "int"):
                dv = DataValidation(type="decimal" if t == "num" else "whole",
                                    operator="between", formula1=str(val[1]),
                                    formula2=str(val[2]), allow_blank=True)
            elif t == "date":
                dv = DataValidation(type="date", operator="greaterThan",
                                    formula1="DATE(2000,1,1)", allow_blank=True)
            if dv is not None:
                dv.error = f"{name}: check the value (see the header note)"
                dv.errorStyle = "warning" if t in ("num", "int", "date") else "stop"
                dv.showErrorMessage = True
                ws.add_data_validation(dv)
                dv.add(f"{L}2:{L}{n_rows + 1}")

        fmt = None
        if name == "tx_datetime":
            fmt = "yyyy-mm-dd hh:mm"
        elif name == "index_date":
            fmt = "yyyy-mm-dd"
        for r in range(2, n_rows + 2):
            cell = ws.cell(r, j)
            cell.font = FONT
            if fmt:
                cell.number_format = fmt
            if kind == "formula":
                cell.value = formula_fn(r)[name]
                cell.fill = FORMULA_FILL
            elif kind == "outcome":
                cell.fill = OUTCOME_FILL if r == 2 else PatternFill()

        # example row
        if example is not None:
            from datetime import datetime
            v = example
            if name == "index_date":
                v = datetime.strptime(example, "%Y-%m-%d")
            elif name == "tx_datetime":
                v = datetime.strptime(example, "%Y-%m-%d %H:%M")
            ws.cell(2, j, v).font = EXAMPLE_FONT
            ws.cell(2, j).fill = INPUT_FILL
    ws.freeze_panes = "B2"
    ws.row_dimensions[1].height = 32
    ws.auto_filter.ref = f"A1:{get_column_letter(len(spec))}1"
    return ws


def build():
    wb = Workbook()
    ins = wb.active
    ins.title = "Instructions"

    lists = wb.create_sheet("Lists")
    list_ranges = {}
    for j, (key, vals) in enumerate(LISTS.items(), start=1):
        L = get_column_letter(j)
        lists.cell(1, j, key).font = Font(name="Arial", bold=True)
        for i, v in enumerate(vals, start=2):
            lists.cell(i, j, v).font = FONT
        list_ranges[key] = f"Lists!${L}$2:${L}${len(vals) + 1}"
    lists.sheet_state = "hidden"

    build_sheet(wb, "Patients", PATIENTS, PAT_ROWS, formulas_patients, list_ranges)
    build_sheet(wb, "Transfusions", TRANSFUSIONS, TX_ROWS, formulas_transfusions, list_ranges)

    dd = wb.create_sheet("Data_Dictionary")
    heads = ["sheet", "column", "type", "unit / values", "definition", "how to fill"]
    for j, h in enumerate(heads, start=1):
        c = dd.cell(1, j, h)
        c.font, c.fill = HEAD, HEAD_FILL["input"]
    r = 2
    for sheet, spec in (("Patients", PATIENTS), ("Transfusions", TRANSFUSIONS)):
        for name, kind, val, unit, desc, _ in spec:
            vals = unit
            if val and val[0] == "list":
                vals = ", ".join(LISTS[val[1]])
            elif val and val[0] in ("num", "int"):
                vals = f"{unit} (expected {val[1]}-{val[2]})"
            how = {"input": "Enter", "formula": "Automatic (grey)",
                   "outcome": "Enter if available (outcome, not predictor)"}[kind]
            for j, v in enumerate([sheet, name, kind, vals, desc, how], start=1):
                c = dd.cell(r, j, v)
                c.font = FONT
                c.alignment = Alignment(wrap_text=True, vertical="top")
                c.border = THIN
            r += 1
    for L, w in zip("ABCDEF", (13, 24, 9, 34, 70, 22)):
        dd.column_dimensions[L].width = w
    dd.freeze_panes = "A2"

    # Instructions sheet
    lines = [
        ("Platelet refractoriness study: data collection workbook", Font(name="Arial", size=14, bold=True)),
        ("", FONT),
        ("Who to include", Font(name="Arial", size=11, bold=True)),
        ("Haemato-oncology patients (AML, ALL, MDS, aplastic anaemia, lymphoma, myeloma, HSCT) with >= 2 platelet transfusions.", FONT),
        ("Time zero (index) = the FIRST platelet transfusion of the treatment episode at our centre.", FONT),
        ("", FONT),
        ("How to fill", Font(name="Arial", size=11, bold=True)),
        ("1. Patients sheet: one row per patient, with values known AT or BEFORE the index transfusion.", FONT),
        ("2. Transfusions sheet: one row per platelet transfusion from the index onwards (at least 90 days of follow-up).", FONT),
        ("3. Hover over any column header to see its definition and unit. Full list: Data_Dictionary sheet.", FONT),
        ("4. Use the drop-down lists. Binary columns are 1 = yes, 0 = no.", FONT),
        ("5. Leave a cell BLANK if the value is unknown. Do not type 'NA', '-' or '?'.", FONT),
        ("6. Do not rename, reorder or delete the column headers in row 1. The analysis reads them by name.", FONT),
        ("7. Use pseudonymised study IDs only. Keep the ID-to-MRN key in a separate, secured file.", FONT),
        ("8. Row 2 on each sheet is an EXAMPLE (patient_id EXAMPLE001). The analysis ignores it, so you can leave it or overwrite it.", FONT),
        ("", FONT),
        ("Colour legend", Font(name="Arial", size=11, bold=True)),
        ("Dark blue header = enter data", FONT),
        ("Grey header and grey cells = calculated automatically (BSA, dose used, CCI, poor increment). Do not type here unless overwriting BSA.", FONT),
        ("Dark green header = outcome information (antibody results). Enter if available, but it is NOT used as a predictor.", FONT),
        ("Blue italic text on a yellow background = example values.", FONT),
        ("", FONT),
        ("Do NOT add as predictors", Font(name="Arial", size=11, bold=True)),
        ("Total transfusions over the whole admission, CCIs after the index, antibody results, length of stay: these leak the outcome and make the model look falsely good.", FONT),
        ("", FONT),
        ("Formulas", Font(name="Arial", size=11, bold=True)),
        ("BSA (Mosteller) = SQRT(height cm x weight kg / 3600)", FONT),
        ("CCI = (post count - pre count) [x10^9/L] x 1000 x BSA [m2] / platelets transfused [x10^11]", FONT),
        ("Default doses if not measured: SDAP 3.0 x10^11; RDP 0.55 x10^11 per unit x n_units; buffy-coat 0.6 x10^11 per unit.", FONT),
        ("Refractory = >= 2 consecutive ABO-compatible transfusions with 1 h CCI < 7500 (or 18-24 h CCI < 5000 when no 1 h count), within 90 days.", FONT),
        ("", FONT),
        ("When done", Font(name="Arial", size=11, bold=True)),
        ("Save as .xlsx and run:  python src/cci.py data_collection.xlsx -o patients_labelled.csv", FONT),
    ]
    for i, (text, font) in enumerate(lines, start=1):
        c = ins.cell(i, 1, text)
        c.font = font
    for row, fill in ((18, HEAD_FILL["input"]), (19, FORMULA_FILL), (20, OUTCOME_FILL), (21, INPUT_FILL)):
        ins.cell(row, 1).fill = fill
    ins.cell(18, 1).font = Font(name="Arial", size=10, color="FFFFFF")
    ins.cell(21, 1).font = EXAMPLE_FONT
    ins.column_dimensions["A"].width = 150

    wb.move_sheet("Lists", offset=len(wb.sheetnames))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    build()
