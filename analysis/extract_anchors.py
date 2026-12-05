"""One-time extraction of the real salary anchors into a committed CSV.

Source: the Kaggle dataset `ruchi798/data-science-job-salaries` (self-reported
survey salaries), pulled into data/career_strategist.duckdb by
1_ingestion/fetch_job_data.py. This script reads the local database (if
present) and writes analysis/data/real_salary_anchors.csv with the SAME
mapping logic 3_ml_pipeline/1_prepare_data.py uses (imported from that module
via importlib - no duplicated heuristics), so the committed CSV is exactly
what the training pipeline treats as ground truth.

The CSV is committed so every analysis number regenerates from committed
files alone; a fresh clone without data/ uses it as-is. Re-run this script
only after refreshing the Kaggle data.

Assumption carried by the numbers (labelled, not data): salaries are inflated
to CURRENT_YEAR terms at ANNUAL_WAGE_GROWTH per year (see 1_prepare_data.py).
"""
import importlib.util
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(REPO, "data", "career_strategist.duckdb")
OUT_PATH = os.path.join(REPO, "analysis", "data", "real_salary_anchors.csv")

# Same table and filter as 1_prepare_data.build_real_anchor_rows - identical
# query plus ONE extra column (employment_type, the raw Kaggle contract type
# FT/PT/CT/FL, carried for provenance: the Stepstone report prices full-time
# roles only, so the benchmark flags the part-time anchors instead of guessing
# from salary size). Identical row order; any divergence is caught by the
# row-wise assertion below.
_ANCHOR_QUERY = (
    "SELECT job_title, experience_level, salary, company_size, work_year, "
    "employment_type "
    "FROM global_salaries WHERE company_location = 'DE' AND salary_currency = 'EUR'"
)


def _load_prepare_data():
    path = os.path.join(REPO, "3_ml_pipeline", "1_prepare_data.py")
    spec = importlib.util.spec_from_file_location("prepare_data", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    import duckdb

    if not os.path.exists(DB_PATH):
        raise SystemExit(
            "No local database at data/career_strategist.duckdb. The committed "
            "analysis/data/real_salary_anchors.csv is already the extracted "
            "anchor set - only re-run this after refreshing the Kaggle data "
            "(python 1_ingestion/fetch_job_data.py).")

    prepare_data = _load_prepare_data()
    conn = duckdb.connect(DB_PATH, read_only=True)
    raw = conn.execute(_ANCHOR_QUERY).df()
    mapped = prepare_data.build_real_anchor_rows(conn)
    conn.close()

    if len(raw) != len(mapped):
        raise SystemExit("row count mismatch between raw query and mapping")

    # Row-order guard: the inflation math must hold row by row. If the two
    # queries ever return different orders, this fails loudly instead of
    # silently scrambling the CSV.
    expected = (raw["salary"] * (1 + prepare_data.ANNUAL_WAGE_GROWTH)
                ** (prepare_data.CURRENT_YEAR - raw["work_year"])).round(2)
    if not (expected.values == mapped["final_salary_eur"].values).all():
        raise SystemExit("row alignment check failed: raw and mapped rows do "
                         "not correspond - refusing to write a scrambled CSV")

    df = mapped.copy()
    df.insert(0, "job_title", raw["job_title"].values)
    df.insert(1, "work_year", raw["work_year"].values)
    df.insert(2, "salary_eur_reported", raw["salary"].values)
    df.insert(3, "experience_code_raw", raw["experience_level"].values)
    df.insert(4, "company_size_raw", raw["company_size"].values)
    df.insert(5, "employment_type", raw["employment_type"].values)
    df = df.rename(columns={"final_salary_eur": "salary_eur_2026"})
    df = df[["job_title", "work_year", "salary_eur_reported",
             "salary_eur_2026", "experience_code_raw", "company_size_raw",
             "employment_type", "search_category", "experience_level",
             "education", "leadership", "company_size", "clean_location"]]

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print("wrote %d real salary anchors to %s" % (len(df), OUT_PATH))
    print("inflation assumption: %.1f%%/year to %d (labelled, from 1_prepare_data)"
          % (100 * prepare_data.ANNUAL_WAGE_GROWTH, prepare_data.CURRENT_YEAR))


if __name__ == "__main__":
    main()
