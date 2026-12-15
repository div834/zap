"""Central configuration: outcome definition, feature lists and model settings.

Edit this file to match your centre's data extract. Every predictor listed here
MUST be known at the prediction time point (the "index"), which by default is
the patient's FIRST platelet transfusion at our centre for the current
treatment episode. Anything measured after the index (later CCIs, antibody
results, total transfusions over the whole admission, etc.) leaks the outcome
and must not be used as a predictor.
"""

# --------------------------------------------------------------------------
# Outcome definition (used by cci.py to derive the label from transfusion log)
# --------------------------------------------------------------------------
CCI_1H_THRESHOLD = 7500        # 10-60 min post-transfusion CCI
CCI_24H_THRESHOLD = 5000       # 18-24 h CCI (used when no 1 h count)
CONSECUTIVE_POOR_REQUIRED = 2  # >=2 consecutive ABO-compatible poor increments
FOLLOW_UP_DAYS = 90            # outcome window from the index transfusion

# Default platelet content (x10^11) if the bag count is not recorded.
DEFAULT_DOSE_E11 = {
    "SDAP": 3.0,   # single-donor apheresis platelets (>=3.0 x10^11 per unit)
    "RDP": 0.55,   # one random-donor (whole-blood derived) unit, >=5.5 x10^10
    "PRP": 0.55,
    "BC": 0.6,     # buffy-coat derived, per unit
}

TARGET = "platelet_refractory"   # alternative: "immune_refractory"
ID_COL = "patient_id"
DATE_COL = "index_date"          # used for the optional temporal validation

# --------------------------------------------------------------------------
# Predictors (all known at the index transfusion)
# --------------------------------------------------------------------------
NUMERIC_FEATURES = [
    "age",
    "bsa",                         # m^2
    "n_pregnancies",               # gravidity; 0 for males
    "prior_rbc_units",             # before index (incl. outside hospitals)
    "prior_rdp_units",             # random-donor platelet units before index
    "prior_sdap_units",            # apheresis platelet units before index
    "baseline_plt",                # x10^9/L, pre-index
    "baseline_hb",                 # g/dL
    "baseline_wbc",                # x10^9/L
    "albumin",                     # g/dL
    "spleen_size_cm",              # below costal margin, 0 if not palpable
]

BINARY_FEATURES = [
    "female",
    "prior_non_leukoreduced",      # ever received non-leukoreduced products
    "prior_transplant",            # prior HSCT / solid organ
    "allo_hsct_planned",
    "fever_at_index",              # >=38.3 C
    "sepsis_at_index",
    "dic_at_index",
    "active_bleeding",
    "vod_sos",
    "gvhd",
    "amphotericin",
    "vancomycin",
    "heparin",
    "atg",
]

CATEGORICAL_FEATURES = [
    "diagnosis",                   # AML, ALL, MDS, AA, LYMPHOMA, MYELOMA, OTHER
    "treatment_phase",             # INDUCTION, CONSOLIDATION, SALVAGE, HSCT, SUPPORTIVE
]

# Optional "landmark" predictors: only valid if the index is moved to AFTER the
# first transfusion (e.g. predict at transfusion #2). Off by default.
LANDMARK_FEATURES = [
    "first_cci_1h",
]
USE_LANDMARK_FEATURES = False

# --------------------------------------------------------------------------
# Modelling
# --------------------------------------------------------------------------
RANDOM_STATE = 42
OUTER_FOLDS = 5
OUTER_REPEATS = 5
INNER_FOLDS = 3
N_SEARCH_ITER = 25
N_BOOTSTRAP = 1000

# Small single-centre cohorts: keep trees shallow and regularised.
XGB_SEARCH_SPACE = {
    "model__max_depth": [2, 3, 4],
    "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
    "model__n_estimators": [100, 200, 400, 600],
    "model__min_child_weight": [1, 3, 5, 10],
    "model__subsample": [0.7, 0.8, 1.0],
    "model__colsample_bytree": [0.6, 0.8, 1.0],
    "model__reg_lambda": [1, 5, 10],
    "model__gamma": [0, 0.5, 1],
}

# Screening policy: pick the probability cut-off that gives at least this
# sensitivity in cross-validation (missing an alloimmunised patient is the
# costlier error when the intervention is a cheap antibody screen).
TARGET_SENSITIVITY = 0.90


def feature_columns():
    cols = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES
    if USE_LANDMARK_FEATURES:
        cols = cols + LANDMARK_FEATURES
    return cols


def numeric_columns():
    cols = NUMERIC_FEATURES + BINARY_FEATURES
    if USE_LANDMARK_FEATURES:
        cols = cols + LANDMARK_FEATURES
    return cols
