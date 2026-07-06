"""
Wraps the trained personalized-salary model so the frontend can show users a
salary prediction based on THEIR profile (experience, education, leadership,
target company size) rather than just the job listing's geography-adjusted
baseline from the dbt layer.

Before this module existed, `2_train_model.py` produced
`gehalts_modell_linear.pkl` but nothing in the app ever loaded it -- all that
training was happening for a model nobody used. This closes that loop.
"""
import os

import joblib
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "gehalts_modell_linear.pkl")

# These must match the categorical values the model was trained on
# (see 2_dbt_transformations/seeds/experience_multipliers.csv and categorical_multipliers.csv).
EXPERIENCE_BUCKETS = ['< 1 Jahr', '1 - 2 Jahre', '3 - 5 Jahre', '6 - 10 Jahre', '11 - 25 Jahre', '> 25 Jahre']
EDUCATION_LEVELS = ['Mit Hochschulabschluss', 'Ohne Hochschulabschluss']
LEADERSHIP_LEVELS = ['Mit Personalverantwortung', 'Ohne Personalverantwortung']
COMPANY_SIZES = ['1-50 Mitarbeitende', '51-500 Mitarbeitende', '501-5.000 Mitarbeitende', '>5.000 Mitarbeitende']

# ==========================================
# FEATURE ENGINEERING (shared by training and inference)
# ==========================================
# The full list of categorical columns the model is trained on. Both
# 2_train_model.py (fitting) and predict_salary() (inference) build features
# by calling add_interaction_feature() and reading this constant, so the two
# can never silently drift apart -- the same class of bug that used to hit
# the RAG matching logic before it was consolidated into matching_core.py.
CATEGORICAL_FEATURES = [
    'search_category', 'clean_location', 'experience_level',
    'education', 'leadership', 'company_size', 'category_experience',
]


def add_interaction_feature(df):
    """Add an explicit search_category x experience_level interaction column.

    Why this exists: the model is a linear (Ridge) regression on one-hot
    categorical columns, chosen deliberately over a black-box model (e.g. a
    gradient-boosted tree) because every coefficient has a direct, euro-
    denominated meaning -- "why did it predict this?" always has a plain
    answer (see 3_explain_model.py). The tradeoff is that a *purely additive*
    linear model can only learn a generic "Data Scientist" effect and a
    separate generic "senior" effect -- it can't learn that senior Data
    Scientists specifically behave differently from senior Data Engineers.

    We hit this concretely while calibrating against real salaries: real
    "Principal Data Scientist" pay (~EUR 150k+) was being averaged in with
    regular senior pay across every category, diluting the signal instead of
    being recognised as a Data-Scientist-specific pattern.

    This column lets Ridge learn a third, more specific correction on top of
    the two generic ones -- e.g. "senior Data Scientist" carries its own
    +/- EUR adjustment beyond what "Data Scientist" and "senior" separately
    predict -- while staying 100% inspectable: it's just another one-hot
    column with its own coefficient, plotted like any other in the
    explanation chart.
    """
    df = df.copy()
    df['category_experience'] = df['search_category'] + ' × ' + df['experience_level']
    return df


_pipeline = None
_pipeline_load_attempted = False


def load_salary_model():
    """Load and cache the trained Ridge pipeline. Returns None (rather than
    raising) if it's missing/unloadable, so callers can degrade gracefully."""
    global _pipeline, _pipeline_load_attempted
    if _pipeline_load_attempted:
        return _pipeline

    _pipeline_load_attempted = True
    if not os.path.exists(MODEL_PATH):
        print(f"WARN: Salary model not found at {MODEL_PATH}. Run the 3_ml_pipeline scripts to train it.")
        return None
    try:
        _pipeline = joblib.load(MODEL_PATH)
    except Exception as e:
        print(f"WARN: Could not load salary model ({e}).")
        _pipeline = None
    return _pipeline


def infer_experience_bucket(resume_years):
    """Map a continuous resume-years estimate onto the model's training buckets."""
    if resume_years < 1:
        return EXPERIENCE_BUCKETS[0]
    if resume_years < 3:
        return EXPERIENCE_BUCKETS[1]
    if resume_years < 6:
        return EXPERIENCE_BUCKETS[2]
    if resume_years < 11:
        return EXPERIENCE_BUCKETS[3]
    if resume_years < 26:
        return EXPERIENCE_BUCKETS[4]
    return EXPERIENCE_BUCKETS[5]


_EDU_KEYWORDS = [
    'bachelor', 'master', 'phd', 'm.sc', 'b.sc', 'msc', 'bsc', 'diplom',
    'universität', 'university', 'hochschule', "college degree",
]


def infer_education(resume_text):
    """Best-effort guess at degree status from resume text. Meant as a
    sensible starting point the user can override in the UI, not ground truth."""
    text_lower = resume_text.lower()
    if any(k in text_lower for k in _EDU_KEYWORDS):
        return EDUCATION_LEVELS[0]
    return EDUCATION_LEVELS[1]


_LEADERSHIP_KEYWORDS = [
    'team lead', 'tech lead', 'manager', 'head of', 'director',
    'personalverantwortung', 'managed a team', 'led a team',
    'supervised', 'people management',
]


def infer_leadership(resume_text):
    """Best-effort guess at people-management experience from resume text."""
    text_lower = resume_text.lower()
    if any(k in text_lower for k in _LEADERSHIP_KEYWORDS):
        return LEADERSHIP_LEVELS[0]
    return LEADERSHIP_LEVELS[1]


def predict_salary(search_category, clean_location, experience_level, education, leadership, company_size):
    """Predict a personalized salary in EUR for one job/profile combination.
    Returns None if the model isn't available or prediction fails."""
    pipeline = load_salary_model()
    if pipeline is None:
        return None

    row = pd.DataFrame([{
        'search_category': search_category,
        'clean_location': clean_location,
        'experience_level': experience_level,
        'education': education,
        'leadership': leadership,
        'company_size': company_size,
    }])
    # Must mirror the feature engineering 2_train_model.py applies before
    # fitting -- see add_interaction_feature()'s docstring for why it exists.
    row = add_interaction_feature(row)
    try:
        prediction = pipeline.predict(row)[0]
        return round(float(prediction), 2)
    except Exception as e:
        print(f"WARN: salary prediction failed ({e}).")
        return None
