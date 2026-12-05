"""The committed real anchors: provenance invariants and exact inflation math."""
import importlib.util
import os

import numpy as np
import pytest

import core

CATEGORIES = {"Data Scientist", "Data Analyst", "Data Engineer",
              "Machine Learning", "Business Intelligence"}
SIZES = {"1-50 Mitarbeitende", "51-500 Mitarbeitende",
         "501-5.000 Mitarbeitende", ">5.000 Mitarbeitende"}
BUCKETS = {"< 1 Jahr", "1 - 2 Jahre", "3 - 5 Jahre",
           "6 - 10 Jahre", "11 - 25 Jahre", "> 25 Jahre"}


def test_anchor_shape_and_provenance():
    df = core.load_anchors()
    assert len(df) == 27
    assert set(df["work_year"].unique()) <= {2020, 2021, 2022}
    assert set(df["search_category"].unique()) <= CATEGORIES
    assert set(df["company_size"].unique()) <= SIZES
    assert set(df["experience_level"].unique()) <= BUCKETS
    assert (df["education"] == "Mit Hochschulabschluss").all()
    assert (df["clean_location"] == "N/A").all()  # literal string, never NaN
    assert not df.isna().any().any()
    assert (df["salary_eur_reported"] > 0).all()
    assert (df["salary_eur_2026"] > 0).all()


def test_inflation_math_is_exact():
    df = core.load_anchors()
    expected = (df["salary_eur_reported"]
               * (1 + core.GROWTH) ** (core.CURRENT_YEAR - df["work_year"])).round(2)
    assert np.allclose(expected, df["salary_eur_2026"], atol=0.01)


def test_experience_mapping_rules():
    df = core.load_anchors()
    code_to_bucket = {"EN": "1 - 2 Jahre", "MI": "3 - 5 Jahre",
                      "SE": "6 - 10 Jahre", "EX": "11 - 25 Jahre"}
    for _, row in df.iterrows():
        title = row["job_title"].lower()
        senior_ic = any(kw in title for kw in core.SENIOR_IC_KEYWORDS)
        if row["experience_code_raw"] == "SE" and senior_ic:
            assert row["experience_level"] == "11 - 25 Jahre"
        else:
            assert row["experience_level"] == code_to_bucket[row["experience_code_raw"]]


def test_employment_type_provenance():
    # The Stepstone report prices full-time roles only; the raw Kaggle
    # employment_type flags the part-time anchors (no guessing from salary
    # size - the lower part-time row IS the lowest anchor of all).
    df = core.load_anchors()
    assert set(df["employment_type"].unique()) <= {"FT", "PT"}
    pt = df[df["employment_type"] == "PT"]
    assert len(pt) == 2
    assert set(zip(pt["job_title"], pt["work_year"],
                   pt["salary_eur_reported"])) == {
        ("ML Engineer", 2020, 14000), ("Data Engineer", 2022, 50000)}


def test_exact_duplicate_anchor_pair_is_known():
    # One salary sits on two identical rows, so leave-one-out alone would
    # let each twin's model see the other twin's salary; the benchmark also
    # scores the pair held out together (see run_analysis / duplicate_pair).
    df = core.load_anchors()
    groups = core.exact_duplicate_groups(df)
    assert len(groups) == 1
    assert len(groups[0]) == 2
    assert df.iloc[groups[0][0]]["salary_eur_reported"] == 76760
    assert df.iloc[groups[0][1]]["salary_eur_reported"] == 76760


def test_leadership_from_title_keywords():
    df = core.load_anchors()
    for _, row in df.iterrows():
        expect = "Mit Personalverantwortung" if core.has_leadership_keyword(
            row["job_title"]) else "Ohne Personalverantwortung"
        assert row["leadership"] == expect


def test_mapping_tables_match_the_pipeline_module():
    pytest.importorskip("duckdb")
    path = os.path.join(core.REPO, "3_ml_pipeline", "1_prepare_data.py")
    spec = importlib.util.spec_from_file_location("prepare_data", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert core.KAGGLE_EXPERIENCE_MAP == dict(module._KAGGLE_EXPERIENCE_MAP)
    assert core.SENIOR_IC_KEYWORDS == module._SENIOR_IC_TITLE_KEYWORDS
    assert core.LEADERSHIP_KEYWORDS == module._LEADERSHIP_TITLE_KEYWORDS
    assert core.GROWTH == module.ANNUAL_WAGE_GROWTH
    assert core.CURRENT_YEAR == module.CURRENT_YEAR
