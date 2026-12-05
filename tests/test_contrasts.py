"""Interaction-feature parity with production + factor-contrast behavior."""
import importlib.util
import os

import pandas as pd
import pytest

import core


@pytest.fixture(scope="module")
def trained_world():
    maps = core.multiplier_maps(core.load_seeds())
    synthetic = core.synthesize(2000, 7, maps)
    model = core.train_model(synthetic, core.load_anchors(), use_interaction=True)
    return maps, model


def test_interaction_feature_mirrors_salary_predictor():
    path = os.path.join(core.REPO, "3_ml_pipeline", "salary_predictor.py")
    spec = importlib.util.spec_from_file_location("salary_predictor", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    df = pd.DataFrame([{"search_category": "Data Scientist",
                        "experience_level": "3 - 5 Jahre"}])
    assert core.add_interaction(df)["category_experience"].iloc[0] == \
        module.add_interaction_feature(df)["category_experience"].iloc[0]


def test_experience_contrasts_are_monotone(trained_world):
    maps, model = trained_world
    rows = {c["factor"]: c for c in core.factor_contrasts(model, maps)}
    junior = rows["Experience: 1-2 vs 3-5 years"]["model_eur"]
    senior = rows["Experience: 6-10 vs 3-5 years"]["model_eur"]
    principal = rows["Experience: 11-25 vs 3-5 years"]["model_eur"]
    assert junior < 0 < senior < principal


def test_no_city_contrast_and_category_positive(trained_world):
    # City contrasts are deliberately absent: "national" occurs only in the
    # real anchors (never in the synthetic rows), so a city-vs-national
    # model contrast mixes the synthetic city coefficient with a real-data
    # offset in the national level - not identifiable from real data.
    maps, model = trained_world
    factors = [c["factor"] for c in core.factor_contrasts(model, maps)]
    assert not any("Location" in f for f in factors)
    rows = {c["factor"]: c for c in core.factor_contrasts(model, maps)}
    assert rows["Category: ML vs Data Scientist"]["model_eur"] > 0
    assert rows["Leadership vs none"]["model_eur"] > 0


def test_senior_tail_is_not_an_interaction_artifact():
    # The additive model (no interaction) also reads the real principal
    # salaries into a large 11-25-year effect - Gauge's finding that the
    # edge is NOT "the interaction column".
    maps = core.multiplier_maps(core.load_seeds())
    synthetic = core.synthesize(2000, 7, maps)
    additive = core.train_model(synthetic, core.load_anchors(),
                                 use_interaction=False)
    rows = {c["factor"]: c for c in core.factor_contrasts(additive, maps,
                                                         use_interaction=False)}
    assert rows["Experience: 11-25 vs 3-5 years"]["model_eur"] > 20000


def test_no_degree_costs_money(trained_world):
    maps, model = trained_world
    rows = {c["factor"]: c for c in core.factor_contrasts(model, maps)}
    assert rows["No degree vs degree"]["model_eur"] < 0


def test_contrasts_agree_with_formula_direction(trained_world):
    # The model is trained mostly on formula-shaped data, so every contrast
    # must at least point the same way as the report's own math.
    maps, model = trained_world
    for c in core.factor_contrasts(model, maps):
        assert c["model_eur"] * c["formula_eur"] > 0, c["factor"]
