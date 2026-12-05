"""The comparator formula: exact hand-checked math from the committed seeds."""
import pytest

import core


@pytest.fixture(scope="module")
def maps():
    return core.multiplier_maps(core.load_seeds())


def test_seed_values_pinned(maps):
    # Pins the committed seeds the whole benchmark stands on.
    assert maps["base"]["Data Scientist"] == 74500
    assert maps["exp"]["3 - 5 Jahre"] == pytest.approx(0.94)
    assert maps["edu"]["Mit Hochschulabschluss"] == pytest.approx(1.105)
    assert maps["lead"]["Ohne Personalverantwortung"] == pytest.approx(0.955)
    assert maps["size"]["51-500 Mitarbeitende"] == pytest.approx(0.974)
    assert maps["city"]["München"] == pytest.approx(1.201)


def test_formula_hand_math(maps):
    row = core.BASE_PROFILE
    expected = 74500 * 0.94 * 1.105 * 0.955 * 0.974
    assert core.formula_salary(row, maps) == pytest.approx(expected, rel=1e-9)


def test_floor_is_the_category_median(maps):
    assert core.floor_salary(core.BASE_PROFILE, maps) == 74500


def test_formula_geo_multiplier(maps):
    row = core.profile_with(clean_location="München")
    national = core.formula_salary(core.BASE_PROFILE, maps)
    munich = core.formula_salary(row, maps, geo=maps["city"]["München"])
    assert munich == pytest.approx(national * 1.201)


def test_formula_without_principal_override_uses_senior_bucket(maps):
    row = {"search_category": "Data Scientist",
           "experience_level": "11 - 25 Jahre",   # with the override
           "education": "Mit Hochschulabschluss",
           "leadership": "Ohne Personalverantwortung",
           "company_size": "51-500 Mitarbeitende",
           "experience_code_raw": "SE",          # raw Kaggle code
           "job_title": "Principal Data Scientist"}
    with_override = core.formula_salary(row, maps, use_override=True)
    without = core.formula_salary(row, maps, use_override=False)
    base = 74500
    assert with_override == pytest.approx(base * 1.165 * 1.105 * 0.955 * 0.974)
    assert without == pytest.approx(base * 1.056 * 1.105 * 0.955 * 0.974)


def test_seed_reconstruction_is_deterministic(maps):
    a = core.synthesize(500, 9, maps)
    b = core.synthesize(500, 9, maps)
    import pandas as pd
    pd.testing.assert_frame_equal(a, b)


def test_seed_reconstruction_targets_follow_the_formula(maps):
    # With the noise removed by construction: on average the synthetic target
    # equals the formula product (noise mean 0). Sanity via exact check on one
    # row recomputed from its own features.
    df = core.synthesize(100, 3, maps)
    row = df.iloc[0]
    expected = (maps["base"][row["search_category"]]
                * maps["city"][row["clean_location"]]
                * maps["exp"][row["experience_level"]]
                * maps["edu"][row["education"]]
                * maps["lead"][row["leadership"]]
                * maps["size"][row["company_size"]])
    # target = formula + noise; the noise is the only difference and it is
    # drawn from N(0, 4500) - assert the difference is noise-sized, not a
    # math bug (a wrong multiplier would show up as a huge gap).
    assert abs(row["final_salary_eur"] - expected) < 5 * core.NOISE_SD


def test_scaled_maps_touch_only_the_baselines(maps):
    # The baseline-sensitivity probe: scale the unsourced role baselines,
    # leave every other multiplier untouched, and never mutate the input.
    sm = core.scaled_maps(maps, 0.9)
    assert sm["base"]["Data Scientist"] == pytest.approx(74500 * 0.9)
    assert sm["exp"] == maps["exp"]
    assert sm["edu"] == maps["edu"]
    assert sm["lead"] == maps["lead"]
    assert sm["size"] == maps["size"]
    assert sm["city"] == maps["city"]
    assert maps["base"]["Data Scientist"] == 74500
