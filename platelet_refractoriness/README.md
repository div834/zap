# Predicting platelet refractoriness in multiply transfused haemato-oncology patients (XGBoost)

**Goal:** at a patient's **first platelet transfusion** in our centre, estimate the risk of
developing platelet refractoriness. High-risk patients get an **upfront HLA class I (± HPA)
antibody screen**. If they are alloimmunised, they get **crossmatched or HLA-selected SDAPs**
from the start, instead of after several failed transfusions.

> Status: research and decision-support tool. The numbers in this repository come from a
> **synthetic** cohort and only show that the code runs. Results that mean anything clinically
> need the centre's own data, ethics approval and validation.

---

## 1. Study design (summary for the protocol / IEC submission)

| Item | Proposal |
|---|---|
| Design | Retrospective cohort for development, then prospective temporal validation |
| Population | Adults (and adolescents, if applicable) with AML, ALL, MDS, aplastic anaemia, lymphoma or myeloma, including those undergoing HSCT, who receive ≥ 2 platelet transfusions |
| Index (time zero) | First platelet transfusion of the treatment episode at our centre |
| Predictors | Only information available **at or before the index**. See `data/data_dictionary.csv` |
| Outcome | **Platelet refractoriness** within 90 days: ≥ 2 consecutive ABO-compatible transfusions with a 1 h CCI < 7500 (or an 18–24 h CCI < 5000 when no 1 h count was taken) |
| Secondary outcome | **Immune refractoriness**: refractory *and* HLA class I / HPA antibody positive. This is the subgroup that actually benefits from crossmatched SDAP |
| Exclusions | < 2 evaluable (ABO-compatible, with measured increment) transfusions in the window. Report these numbers |
| Model | XGBoost (shallow, regularised), compared with penalised logistic regression |
| Validation | Repeated nested 5×5-fold CV with bootstrap CIs, plus temporal validation (earliest 70 % vs latest 30 %) |
| Reporting | TRIPOD+AI checklist |

### Corrected count increment
`CCI = (post − pre count, ×10⁹/L) × 1000 × BSA (m²) ÷ platelets transfused (×10¹¹)`

Use the measured platelet content from component QC where available. Otherwise
`config.py` applies these defaults: SDAP 3.0 × 10¹¹, RDP 0.55 × 10¹¹ per unit × `n_units`.

### Sample size
Usable models need enough **events** (refractory patients). As a rough guide, aim for at
least 100–150 events. With about 25 candidate predictors, also check the Riley et al. (2020)
minimum sample size, for example with `pmsampsize` in R or Stata. If refractoriness occurs in
about 20 % of patients, that means roughly **500–750 patients**. With fewer patients, cut the
predictor list (keep the strongest a priori factors: parity, donor exposures,
non-leukoreduced products, splenomegaly, fever/sepsis, DIC, amphotericin, HSCT) and expect
logistic regression to match or beat XGBoost.

### Avoiding data leakage (the most common error)
Do **not** use any of these as predictors:
- total transfusions over the whole admission (refractory patients receive more *because*
  they are refractory)
- CCIs after the index transfusion
- antibody results (they are what the model is meant to decide whether to order)
- length of stay
- anything recorded after refractoriness was diagnosed

If you want to use the first transfusion's 1 h CCI, which is a strong predictor, move the
index to the *second* transfusion and set `USE_LANDMARK_FEATURES = True` in `config.py`.

---

## 2. Data preparation

**Easiest route: the Excel workbook** `data/data_collection_template.xlsx`. It has two sheets:

- **Patients:** one row per patient, with values known at or before the index transfusion.
  The columns cover demographics, height and weight (BSA is calculated automatically),
  diagnosis, treatment phase, parity, prior RBC/RDP/SDAP units, non-leukoreduced exposure,
  previous transplant, baseline counts, albumin, spleen size, fever, sepsis, DIC, bleeding,
  VOD, GVHD and drugs. ABO group and HLA/HPA antibody results are recorded as outcome data.
- **Transfusions:** one row per platelet transfusion from the index onwards. The columns are
  date and time, product (SDAP, RDP or buffy-coat), number of units, measured dose,
  pre-transfusion count, 1 h count, 24 h count and ABO compatibility. BSA, dose used,
  1 h and 24 h CCI and the poor-increment flag are calculated automatically.

The workbook has drop-down lists and range checks, a definition note on every column header,
a Data_Dictionary sheet and an Instructions sheet. Row 2 of each sheet is an example
(`EXAMPLE001`), which the pipeline ignores. Leave unknown values **blank**: XGBoost handles
missing values natively. Do not rename the headers in row 1.

To regenerate the workbook: `python src/make_excel_template.py`.

CSV is also accepted: see `data/template_patients.csv`, `data/template_transfusions.csv`
and `data/data_dictionary.csv`. Keep `patient_id` pseudonymised and never commit real data
(`.gitignore` already excludes `data/*.csv`, other Excel files and `outputs/`).

If HLA class I / HPA antibody results are entered, `cci.py` also creates
`immune_refractory`. It is blank for refractory patients who were never tested.

## 3. Running the pipeline

```bash
pip install -r requirements.txt
cd src

# (a) derive the outcome from the transfusion log (Excel workbook or two CSVs)
python cci.py ../data/data_collection.xlsx -o ../data/patients_labelled.csv
# python cci.py ../data/transfusions.csv ../data/patients.csv -o ../data/patients_labelled.csv

# (b) develop and validate the model
python train.py ../data/patients_labelled.csv --out ../outputs --temporal

# (c) score new patients at their first transfusion
python predict.py ../outputs/model_bundle.joblib ../data/new_patients.csv -o ../outputs/scored.csv
```

To try everything on synthetic data first:
```bash
cd src
python synthetic.py --n 600 --outdir ../data/synthetic
python cci.py ../data/synthetic/transfusions.csv ../data/synthetic/patients.csv -o ../data/synthetic/patients_labelled.csv
python train.py ../data/synthetic/patients_labelled.csv --out ../outputs --temporal
```
The run takes about one minute on 4 CPU cores for 600 patients.

If antibody screening results are available for refractory patients, set
`TARGET = "immune_refractory"` in `config.py` to model alloimmune refractoriness directly.

## 4. Outputs (`outputs/`)

| File | Content |
|---|---|
| `report.md` | AUROC/AUPRC with 95 % CI, calibration, temporal validation, screening table, SHAP |
| `threshold_table.csv` | Sensitivity, specificity, PPV, NPV, % of patients screened, refractory cases missed per 100 |
| `decision_curve.png/.csv` | Net benefit of "screen by model" vs "screen all" vs "screen none" |
| `roc.png`, `calibration.png` | Out-of-fold curves |
| `shap_summary.png`, `shap_importance.csv` | Which factors drive predictions |
| `model_bundle.joblib` | Final model and screening cut-off, used by `predict.py` |
| `oof_predictions.csv` | Per-patient cross-validated risk, for further analysis |

## 5. Interpreting the results for the screening policy

- **Cut-off.** By default the cut-off is chosen to reach 90 % sensitivity
  (`TARGET_SENSITIVITY`), because an antibody screen is cheap compared with a missed
  alloimmunised patient. The threshold table shows the trade-off as the share of patients
  you would screen.
- **Decision curve.** The model is worth using only where its curve is above *both*
  "screen all" and "screen none". If screening everyone costs little at your centre,
  "screen all" may win, and that is a valid finding.
- **Model choice.** If logistic regression is as good as XGBoost, report it as the primary
  model (it is easier to publish as a bedside score) and XGBoost as a sensitivity analysis.
- **Next steps.** Run temporal or external validation, then a prospective impact study:
  for example, time to first adequate increment, platelet units per patient, bleeding
  events and cost, comparing antibody screening guided by the model with usual care.

## 6. Files

```
src/config.py      outcome definition, predictor lists, hyperparameter grid
src/cci.py         CCI calculation and refractoriness labelling from the transfusion log
src/train.py       nested CV, metrics, thresholds, DCA, SHAP, final model
src/predict.py     scores new patients (CSV or the workbook's Patients sheet)
src/tables.py      reads CSV or Excel and skips example and blank rows
src/make_excel_template.py  builds the data-collection workbook
src/synthetic.py   synthetic cohort for testing only
data/              Excel data-collection workbook, data dictionary, CSV templates
```
