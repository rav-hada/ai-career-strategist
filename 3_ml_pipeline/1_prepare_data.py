import duckdb
import pandas as pd
import numpy as np
import os

# Make the path absolute based on where THIS script is located
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(SCRIPT_DIR, "..", "data", "career_strategist.duckdb")

# german_salary_baselines / experience_multipliers / categorical_multipliers are
# all extracted from the same salary report, but real observed salaries (see
# build_real_anchor_rows below) are the only ground truth we have -- everything
# else is a plausible reconstruction from aggregate report figures. CURRENT_YEAR
# is used to bring those older real salaries up to today's terms; adjust when
# refreshing the underlying report/data.
CURRENT_YEAR = 2026
ANNUAL_WAGE_GROWTH = 0.035  # Rough German tech-sector nominal wage growth/year.

# Kaggle's ds_salaries.csv doesn't include education or leadership, so those are
# inferred from the job title with the same kind of keyword heuristic
# salary_predictor.py uses on resume text -- a reasonable default, not ground
# truth on those two dimensions specifically.
_LEADERSHIP_TITLE_KEYWORDS = ('director', 'head', 'lead', 'principal', 'manager', 'chief')

_CATEGORY_TITLE_KEYWORDS = [
    ('Machine Learning', ('machine learning', ' ml ', 'ml engineer')),
    ('Data Engineer', ('data engineer', 'analytics engineer')),
    ('Data Analyst', ('analyst',)),
    ('Data Scientist', ('data scientist', 'data science')),
]

_KAGGLE_COMPANY_SIZE_MAP = {
    'S': '1-50 Mitarbeitende',
    'M': '51-500 Mitarbeitende',
    'L': '501-5.000 Mitarbeitende',
}

_KAGGLE_EXPERIENCE_MAP = {
    'EN': '1 - 2 Jahre',
    'MI': '3 - 5 Jahre',
    'SE': '6 - 10 Jahre',
    'EX': '11 - 25 Jahre',
}

# Kaggle codes "Principal"/"Staff" individual-contributor titles as merely 'SE'
# (senior), the same code as a regular senior IC -- but those titles sit well
# above regular "senior" in practice (e.g. a Principal Data Scientist earning
# ~2x a regular senior in this data). Without this override they'd land in the
# same experience bucket as ordinary seniors and read as wild, unexplainable
# outliers there instead of the higher bucket they actually belong in.
_SENIOR_IC_TITLE_KEYWORDS = ('principal', 'staff')


def _map_job_title_to_category(job_title):
    title_lower = f" {job_title.lower()} "
    for category, keywords in _CATEGORY_TITLE_KEYWORDS:
        if any(kw in title_lower for kw in keywords):
            return category
    return 'Data Scientist'  # Most common title in this dataset when nothing else matches.


def _map_experience_level(job_title, kaggle_code):
    if kaggle_code == 'SE' and any(kw in job_title.lower() for kw in _SENIOR_IC_TITLE_KEYWORDS):
        return '11 - 25 Jahre'
    return _KAGGLE_EXPERIENCE_MAP.get(kaggle_code)


def build_real_anchor_rows(conn):
    """Turn the real historical German salaries in `global_salaries` (the
    Kaggle dataset pulled in 1_ingestion, otherwise unused by the ML pipeline)
    into training rows shaped like the synthetic ones. These are actual
    reported salaries rather than derived-from-multipliers figures, so
    2_train_model.py gives them extra weight to pull predictions toward
    reality instead of purely reconstructed report math.

    Only DE, EUR-denominated rows are used -- the one German-market USD row in
    the dataset is dropped rather than FX-converted, since a spot conversion
    would add currency-market noise for a single data point.
    """
    df_real = conn.execute(
        "SELECT job_title, experience_level, salary, company_size, work_year "
        "FROM global_salaries WHERE company_location = 'DE' AND salary_currency = 'EUR'"
    ).df()

    df_real['search_category'] = df_real['job_title'].apply(_map_job_title_to_category)
    df_real['experience_level'] = df_real.apply(
        lambda r: _map_experience_level(r['job_title'], r['experience_level']), axis=1,
    )
    df_real['company_size'] = df_real['company_size'].map(_KAGGLE_COMPANY_SIZE_MAP)
    df_real['leadership'] = np.where(
        df_real['job_title'].str.lower().str.contains('|'.join(_LEADERSHIP_TITLE_KEYWORDS)),
        'Mit Personalverantwortung', 'Ohne Personalverantwortung',
    )
    # Data science roles overwhelmingly require a degree; not knowable from
    # this dataset, so a single reasonable default is used for all rows.
    df_real['education'] = 'Mit Hochschulabschluss'
    # Kaggle's company_location is country-level only (no city), so these
    # anchors calibrate the national baseline rather than any specific city.
    df_real['clean_location'] = 'N/A'

    years_out = CURRENT_YEAR - df_real['work_year']
    df_real['final_salary_eur'] = (df_real['salary'] * (1 + ANNUAL_WAGE_GROWTH) ** years_out).round(2)

    return df_real[[
        'search_category', 'clean_location', 'experience_level',
        'education', 'leadership', 'company_size', 'final_salary_eur',
    ]]


def generate_training_data():
    print("Connecting to DuckDB to fetch transformed data and multipliers...")
    conn = duckdb.connect(DB_PATH)

    # 1. Fetch our clean geographic baselines
    df_jobs = conn.execute("SELECT search_category, clean_location, predicted_base_salary_eur FROM stg_german_jobs WHERE clean_location != 'N/A'").df()

    # 2. Fetch our extracted StepStone multipliers
    df_exp = conn.execute("SELECT erfahrungsstufe, multiplikator FROM experience_multipliers").df()
    df_cat = conn.execute("SELECT kategorie, auspraegung, multiplikator FROM categorical_multipliers").df()

    # Split categorical features into separate dataframes for easy mapping
    df_edu = df_cat[df_cat['kategorie'] == 'Bildung']
    df_lead = df_cat[df_cat['kategorie'] == 'Führung']
    df_comp = df_cat[df_cat['kategorie'] == 'Unternehmen']

    print(f"Loaded {len(df_jobs)} baseline jobs. Synthesizing HR database...")

    # 3. Simulate 10,000 historical job offers based on our live market distribution
    df_ml = df_jobs.sample(n=10000, replace=True, random_state=42).reset_index(drop=True)

    # 4. Randomly assign applicant traits based on real-world probabilities
    df_ml['experience_level'] = np.random.choice(df_exp['erfahrungsstufe'], size=len(df_ml))
    df_ml['education'] = np.random.choice(df_edu['auspraegung'], size=len(df_ml), p=[0.7, 0.3])
    df_ml['leadership'] = np.random.choice(df_lead['auspraegung'], size=len(df_ml), p=[0.2, 0.8])
    df_ml['company_size'] = np.random.choice(df_comp['auspraegung'], size=len(df_ml))

    # 5. Calculate the Target Variable (Final Salary) using our extracted math
    exp_map = dict(zip(df_exp['erfahrungsstufe'], df_exp['multiplikator']))
    edu_map = dict(zip(df_edu['auspraegung'], df_edu['multiplikator']))
    lead_map = dict(zip(df_lead['auspraegung'], df_lead['multiplikator']))
    comp_map = dict(zip(df_comp['auspraegung'], df_comp['multiplikator']))

    # Apply the exact math
    base_calc = (
        df_ml['predicted_base_salary_eur'] * df_ml['experience_level'].map(exp_map) * df_ml['education'].map(edu_map) * df_ml['leadership'].map(lead_map) * df_ml['company_size'].map(comp_map)
    )

    # THE FIX: INJECT REAL-WORLD NOISE
    # We add a random normal distribution centered at €0, with a standard deviation of €4,500.
    # This simulates negotiation, budget differences, and luck.
    np.random.seed(42) # Keep it reproducible
    noise = np.random.normal(0, 4500, len(df_ml))
    df_ml['final_salary_eur'] = (base_calc + noise).round(2)
    df_ml['is_real'] = False

    # 6. Fold in real, historical German salaries as ground-truth anchors.
    df_real = build_real_anchor_rows(conn)
    df_real['is_real'] = True
    print(f"Adding {len(df_real)} real historical German salaries as ground-truth anchors "
          f"(inflation-adjusted to {CURRENT_YEAR} terms).")

    df_ml = pd.concat(
        [df_ml.drop(columns=['predicted_base_salary_eur']), df_real],
        ignore_index=True,
    )

    # 7. Save this ML-ready dataset back into DuckDB
    conn.execute("DROP TABLE IF EXISTS ml_training_data")
    conn.execute("CREATE TABLE ml_training_data AS SELECT * FROM df_ml")

    print("\n--- ML Training Dataset Successfully Generated ---")
    print(f"Total rows: {len(df_ml)} ({len(df_real)} real, {len(df_ml) - len(df_real)} synthetic)")
    print("Variance injected: standard deviation of ~€4,500 applied to synthetic rows to simulate negotiation.")

    conn.close()

if __name__ == "__main__":
    generate_training_data()
