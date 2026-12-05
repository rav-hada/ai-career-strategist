"""The leave-one-out harness: closed-form rows, leakage guard, determinism."""
import numpy as np
import pandas as pd
import pytest

import core


@pytest.fixture(scope="module")
def maps():
    return core.multiplier_maps(core.load_seeds())


SMALL_SYNTH = 300


def test_floor_and_formula_are_closed_form(maps):
    anchors = core.load_anchors()
    preds = core.loo_predictions(anchors, None, "formula", maps)
    expected = np.array([core.formula_salary(anchors.iloc[i], maps)
                         for i in range(len(anchors))])
    assert np.allclose(preds, expected)


def test_closed_form_ignores_other_rows(maps):
    anchors = core.load_anchors()
    formula_a = core.loo_predictions(anchors, None, "formula", maps)
    perturbed = anchors.copy()
    perturbed.loc[perturbed.index[0], "salary_eur_2026"] = 1e9
    formula_b = core.loo_predictions(perturbed, None, "formula", maps)
    # only the perturbed row's own prediction is unchanged too (formula does
    # not read salaries at all); every prediction must be identical
    assert np.allclose(formula_a, formula_b)


def test_loo_never_lets_an_anchor_predict_itself(maps):
    anchors = core.load_anchors().copy()
    synthetic = core.synthesize(SMALL_SYNTH, 11, maps)
    sane = anchors.iloc[0].copy()
    absurd = anchors.copy()
    absurd.loc[absurd.index[0], "salary_eur_2026"] = 5_000_000.0
    pred_sane = core.loo_predictions(anchors, synthetic, "model_interaction", maps)[0]
    pred_absurd = core.loo_predictions(absurd, synthetic, "model_interaction", maps)[0]
    # If LOO leaked, the absurd salary would drag its own prediction toward
    # 5,000,000. It must stay in a sane band either way.
    formula_value = core.formula_salary(sane, maps)
    assert pred_absurd < formula_value * 3
    assert pred_absurd == pytest.approx(pred_sane, rel=0.05)


def test_loo_model_deterministic(maps):
    anchors = core.load_anchors()
    synthetic = core.synthesize(SMALL_SYNTH, 11, maps)
    a = core.loo_predictions(anchors, synthetic, "model_interaction", maps)
    b = core.loo_predictions(anchors, synthetic, "model_interaction", maps)
    assert np.array_equal(a, b)


def test_grouped_holdout_blocks_twin_leakage(maps):
    # One salary sits on two IDENTICAL anchor rows: standard leave-one-out
    # lets each twin's model see the other twin's salary. The grouped
    # holdout must block exactly that leakage.
    anchors = core.load_anchors()
    synthetic = core.synthesize(SMALL_SYNTH, 11, maps)
    groups = core.exact_duplicate_groups(anchors)
    assert len(groups) == 1 and len(groups[0]) == 2
    i, j = groups[0]
    absurd = anchors.copy()
    absurd.loc[absurd.index[i], "salary_eur_2026"] = 5_000_000.0
    std_normal = core.loo_predictions(anchors, synthetic, "model_interaction", maps)[j]
    std_absurd = core.loo_predictions(absurd, synthetic, "model_interaction", maps)[j]
    grp_normal = core.loo_predictions_grouped(
        anchors, synthetic, "model_interaction", maps, groups)[j]
    grp_absurd = core.loo_predictions_grouped(
        absurd, synthetic, "model_interaction", maps, groups)[j]
    assert abs(std_absurd - std_normal) > 5000.0   # the leak is real
    assert abs(grp_absurd - grp_normal) < 1.0      # and the group blocks it


def test_metrics_and_paired_hand_math():
    actual = np.array([100.0, 200.0])
    pred = np.array([90.0, 230.0])
    m = core.metrics(actual, pred)
    assert m["mae"] == pytest.approx(20.0)
    assert m["rmse"] == pytest.approx(np.sqrt((100 + 900) / 2))
    assert m["median_ae"] == pytest.approx(20.0)
    p = core.paired(np.array([10.0, 30.0]), np.array([20.0, 5.0]))
    assert p["mean_diff"] == pytest.approx(7.5)
    assert p["wins"] == 1 and p["losses"] == 1


def test_real_anchor_weights_pull_the_model():
    # One anchor with an inflated salary must move the model's prediction for
    # its own profile upward substantially MORE than a weight-1 row would.
    maps = core.multiplier_maps(core.load_seeds())
    synthetic = core.synthesize(500, 5, maps)
    profile = dict(core.BASE_PROFILE)
    anchor = pd.DataFrame([profile])
    anchor["salary_eur_2026"] = core.formula_salary(profile, maps) + 40000.0
    without = core.train_model(synthetic, anchor.iloc[0:0], use_interaction=True)
    with_anchor = core.train_model(synthetic, anchor, use_interaction=True)
    pred_without = core.predict_one(without, profile)
    pred_with = core.predict_one(with_anchor, profile)
    assert pred_with > pred_without + 5000.0
