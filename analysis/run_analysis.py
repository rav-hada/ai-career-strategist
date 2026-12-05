"""Run the benchmark: report + JSON + figures, byte-identical on rerun.

    python analysis/run_analysis.py [--date YYYY-MM-DD]

Everything regenerates from committed files (multiplier seeds + the committed
anchor CSV). Fixed seeds; the only non-determinism avoided is the app's live
job fetch, which this benchmark never touches.
"""
import argparse
import datetime as dt
import json
import os
import platform
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402

import core  # noqa: E402
import svg  # noqa: E402

REPO = core.REPO
DEFAULT_REPORTS = os.path.join(REPO, "reports")
DEFAULT_FIGURES = os.path.join(REPO, "reports", "figures")

VARIANTS = ["floor", "formula", "formula_no_override",
            "model_additive", "model_interaction"]
VARIANT_NAMES = {
    "floor": "Floor: the category's national median, nothing else",
    "formula": "The repo's comparator formula (seed ratios x role baselines)",
    "formula_no_override": "Comparator formula WITHOUT the Principal/Staff fix",
    "model_additive": "Repo model, additive (Ridge, no interaction)",
    "model_interaction": "Repo model with interaction (production design)",
}
BUCKETS = ["1 - 2 Jahre", "3 - 5 Jahre", "6 - 10 Jahre", "11 - 25 Jahre"]


def _eur(v):
    return "{:,.0f}".format(v)


def run():
    seeds = core.load_seeds()
    maps = core.multiplier_maps(seeds)
    anchors = core.load_anchors()
    synthetic = core.synthesize(core.N_SYNTHETIC, core.SEED, maps)
    y = anchors["salary_eur_2026"].to_numpy()

    preds = {v: core.loo_predictions(anchors, synthetic, v, maps) for v in VARIANTS}
    mets = {v: core.metrics(y, preds[v]) for v in VARIANTS}

    paired = {
        "model_vs_formula": core.paired(
            np.abs(preds["model_interaction"] - y), np.abs(preds["formula"] - y)),
        "model_additive_vs_formula": core.paired(
            np.abs(preds["model_additive"] - y), np.abs(preds["formula"] - y)),
        "formula_override_vs_raw": core.paired(
            np.abs(preds["formula"] - y), np.abs(preds["formula_no_override"] - y)),
        "interaction_vs_additive": core.paired(
            np.abs(preds["model_interaction"] - y),
            np.abs(preds["model_additive"] - y)),
    }

    # The Principal/Staff bucketing override also shapes the MODEL's
    # training rows. Remove it there (raw Kaggle experience buckets) and
    # score against the unchanged, with-fix comparator: the edge shrinks -
    # the override matters to the headline, not just to the comparator's
    # own errors.
    anchors_raw = anchors.copy()
    anchors_raw["experience_level"] = [
        core.experience_bucket_no_override(anchors.iloc[i])
        for i in range(len(anchors))]
    model_no_override = core.loo_predictions(anchors_raw, synthetic,
                                             "model_interaction", maps)
    paired["model_no_override_vs_formula"] = core.paired(
        np.abs(model_no_override - y), np.abs(preds["formula"] - y))

    bucket_mae = {}
    for variant in ("formula", "model_interaction"):
        per_bucket = []
        for bucket in BUCKETS:
            mask = (anchors["experience_level"] == bucket).to_numpy()
            per_bucket.append(float(np.abs(preds[variant][mask] - y[mask]).mean()))
        bucket_mae[variant] = per_bucket
    bucket_counts = [int((anchors["experience_level"] == bucket).sum())
                     for bucket in BUCKETS]

    # Full-time-only cut: the Stepstone report prices full-time roles only,
    # and the anchors' raw employment_type (now committed) flags the two
    # part-time rows instead of guessing from salary size. The cut is a full
    # re-run of leave-one-out on the 25 full-time anchors - the part-time
    # rows leave the training folds too.
    ft_mask = core.full_time_mask(anchors).to_numpy()
    ft_anchors = anchors[ft_mask].reset_index(drop=True)
    ft_y = ft_anchors["salary_eur_2026"].to_numpy()
    ft_formula = core.loo_predictions(ft_anchors, None, "formula", maps)
    ft_model = core.loo_predictions(ft_anchors, synthetic,
                                    "model_interaction", maps)
    full_time_only = {
        "n": int(ft_mask.sum()),
        "paired": core.paired(np.abs(ft_model - ft_y),
                              np.abs(ft_formula - ft_y)),
        "mae": {"formula": float(np.abs(ft_formula - ft_y).mean()),
                "model_interaction": float(np.abs(ft_model - ft_y).mean())},
        "median_ae": {"formula": float(np.median(np.abs(ft_formula - ft_y))),
                      "model_interaction": float(np.median(np.abs(ft_model - ft_y)))},
        "part_time_salary_2026": [float(v) for v in y[~ft_mask]],
    }

    # Exact-duplicate anchors: one salary sits on two identical rows, so
    # standard leave-one-out lets each twin's model see the other twin's
    # salary. Scored with the pair held out together.
    dup_groups = core.exact_duplicate_groups(anchors)
    grouped_preds = core.loo_predictions_grouped(
        anchors, synthetic, "model_interaction", maps, dup_groups)
    duplicate_pair = {
        "groups": [{"rows": len(g),
                    "salary_eur_2026":
                        float(anchors.iloc[g[0]]["salary_eur_2026"])}
                   for g in dup_groups],
        "model_vs_formula_grouped": core.paired(
            np.abs(grouped_preds - y), np.abs(preds["formula"] - y)),
    }

    # Baseline sensitivity: the comparator's five role baselines are
    # unsourced repo seeds, so prove the headline survives a baseline miss -
    # scale them (comparator AND synthetic training rows) and re-run the
    # full leave-one-out benchmark at each scale.
    baseline_sensitivity = {}
    for scale in (0.9, 1.1):
        smaps = core.scaled_maps(maps, scale)
        ssyn = core.synthesize(core.N_SYNTHETIC, core.SEED, smaps)
        sf = core.loo_predictions(anchors, None, "formula", smaps)
        sm = core.loo_predictions(anchors, ssyn, "model_interaction", smaps)
        baseline_sensitivity["%.1f" % scale] = {
            "formula_mae": float(np.abs(sf - y).mean()),
            "model_mae": float(np.abs(sm - y).mean()),
            "paired": core.paired(np.abs(sm - y), np.abs(sf - y)),
        }

    # Where the squared error actually lives (the honest-limits numbers).
    two_lowest = np.argsort(y)[:2]
    tail_mask = (anchors["experience_level"] == "11 - 25 Jahre").to_numpy()
    rmse_shares = {}
    for name in ("formula", "model_interaction"):
        s = (preds[name] - y) ** 2
        rmse_shares[name] = {
            "two_lowest_anchors": float(s[two_lowest].sum() / s.sum()),
            "bucket_11_25": float(s[tail_mask].sum() / s.sum()),
        }

    model_full = core.train_model(synthetic, anchors, use_interaction=True)
    model_add_full = core.train_model(synthetic, anchors, use_interaction=False)

    # Why no model city contrast is published: such a contrast tracks the
    # anchors' level, not the city. Committed evidence - the full model's
    # München-vs-national contrast under anchor-salary scaling.
    def _city_contrast(model):
        return (core.predict_one(model, core.profile_with(clean_location="München"))
                - core.predict_one(model, core.BASE_PROFILE))

    city_contrast_sensitivity = {
        "as_committed": float(_city_contrast(model_full)),
        "anchors_x_0_8": float(_city_contrast(core.train_model(
            synthetic, anchors.assign(
                salary_eur_2026=anchors["salary_eur_2026"] * 0.8)))),
        "anchors_x_1_2": float(_city_contrast(core.train_model(
            synthetic, anchors.assign(
                salary_eur_2026=anchors["salary_eur_2026"] * 1.2)))),
    }

    contrasts = core.factor_contrasts(model_full, maps)
    additive_by_factor = {c["factor"]: c["model_eur"]
                          for c in core.factor_contrasts(model_add_full, maps,
                                                         use_interaction=False)}
    for c in contrasts:
        c["model_additive_eur"] = float(additive_by_factor[c["factor"]])

    scenarios = []
    for label, overrides in [
        ("Data Scientist, 3-5 years, mid-size company, national",
         {}),
        ("ML lead, 11-25 years, >5,000-employee company",
         {"search_category": "Machine Learning",
          "experience_level": "11 - 25 Jahre",
          "leadership": "Mit Personalverantwortung",
          "company_size": ">5.000 Mitarbeitende"}),
    ]:
        row = core.profile_with(**overrides)
        geo = maps["city"].get(row["clean_location"], 1.0)
        scenarios.append({
            "label": label,
            "formula_eur": float(core.formula_salary(row, maps, geo=geo)),
            "model_eur": core.predict_one(model_full, row, use_interaction=True),
        })

    return {
        "n_anchors": int(len(anchors)),
        "n_synthetic": int(len(synthetic)),
        "actual": [float(v) for v in y],
        "predictions": {v: [float(p) for p in preds[v]] for v in VARIANTS},
        "metrics": mets,
        "paired": paired,
        "bucket_mae": {"buckets": BUCKETS, **bucket_mae},
        "bucket_counts": bucket_counts,
        "contrasts": contrasts,
        "scenarios": scenarios,
        "full_time_only": full_time_only,
        "duplicate_pair": duplicate_pair,
        "baseline_sensitivity": baseline_sensitivity,
        "rmse_shares": rmse_shares,
        "city_contrast_sensitivity": city_contrast_sensitivity,
        "comparator_baselines": {k: float(v) for k, v in maps["base"].items()},
        "anchors_median_2026": float(np.median(y)),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }


def build_report(p, date_str):
    L = []
    A = L.append
    A("# Salary benchmark - generated %s by analysis/run_analysis.py" % date_str)
    A("")
    A("**Question:** a candidate (or an HR team pricing a role) needs one")
    A("number: what should this profile earn in Germany? The repo's")
    A("comparator - the committed multiplier seeds: experience, education,")
    A("leadership, company-size and city ratios consistent with the Stepstone")
    A("2026 report's IT tables (pages 42-43), applied to five role baselines")
    A("that appear on no report page (unsourced repo seeds) - produces that")
    A("number. This repo layers a learned model on top. **Which one lands")
    A("closer to real salaries - and is the model worth running at all?**")
    A("")
    A("**Data (all committed, reproducible):** %d real, self-reported German"
      % p["n_anchors"])
    A("data salaries (Kaggle dataset ruchi798/data-science-job-salaries,")
    A("work years 2020-2022, DE + EUR only),")
    A("mapped with the pipeline's own rules, inflation-adjusted to %d at"
      % core.CURRENT_YEAR)
    A("%.1f%%/year - a LABELLED ASSUMPTION from 1_prepare_data.py, not data."
      % (100 * core.GROWTH))
    A("The comparator's ratios match the Stepstone IT tables; its role")
    A("baselines are this repo's own seeds (unsourced). The model's")
    A("training rows are SYNTHETIC - manufactured from the formula itself")
    A("(baseline x multipliers + EUR %s noise) - which is exactly why the"
      % _eur(core.NOISE_SD))
    A("evaluation below uses only the real anchors, leave-one-out.")
    A("")
    A("## Why the repo's published metrics cannot answer this")
    A("")
    A("2_train_model.py reports MAE and R-squared on a random 20% split of")
    A("the training data - but %s of those rows are manufactured FROM the"
      % _eur(p["n_synthetic"]))
    A("formula. Scoring the model on them is circular: it measures how well")
    A("the model re-learns the formula, not whether it tracks reality. The")
    A("only real data here is the %d anchors, so every model number below is"
      % p["n_anchors"])
    A("leave-one-out: the anchor being predicted never touches the model that")
    A("predicts it.")
    A("")
    A("## The answer (leave-one-out on the %d real anchors, EUR in 2026 terms)"
      % p["n_anchors"])
    A("")
    A("| Forecaster | MAE | RMSE | Median abs. error |")
    A("|---|---:|---:|---:|")
    for v in VARIANTS:
        m = p["metrics"][v]
        A("| %s | %s | %s | %s |"
          % (VARIANT_NAMES[v], _eur(m["mae"]), _eur(m["rmse"]), _eur(m["median_ae"])))
    A("")
    pm = p["paired"]["model_vs_formula"]
    z = abs(pm["mean_diff"]) / pm["se"] if pm["se"] else 0.0
    if pm["mean_diff"] < 0 and z >= 2:
        verdict = "a real edge for the model"
    elif pm["mean_diff"] < 0 and z >= 1:
        verdict = "directionally in the model's favor, not decisive at this sample size"
    elif pm["mean_diff"] > 0 and z >= 2:
        verdict = "a real deficit for the model"
    elif pm["mean_diff"] > 0 and z >= 1:
        verdict = "directionally against the model, not decisive at this sample size"
    else:
        verdict = "statistically indistinguishable"
    A("Model vs formula, paired on the same anchors: mean abs-error difference")
    A("%s ± %s EUR (model minus formula; %d wins, %d losses out of %d) - %s."
      % ("{:+,.0f}".format(pm["mean_diff"]), _eur(pm["se"]), pm["wins"],
         pm["losses"], p["n_anchors"], verdict))
    bm0 = p["bucket_mae"]
    tail_i = bm0["buckets"].index("11 - 25 Jahre")
    A("Read the shape, not just the mean: the model wins fewer rows but wins")
    A("them big - the edge is concentrated in the 11-25-year bucket (MAE")
    A("EUR %s vs the formula's EUR %s there), while the model's MEDIAN error"
      % (_eur(bm0["model_interaction"][tail_i]), _eur(bm0["formula"][tail_i])))
    A("is slightly worse (EUR %s vs %s): the advantage lives in the tail,"
      % (_eur(p["metrics"]["model_interaction"]["median_ae"]),
         _eur(p["metrics"]["formula"]["median_ae"])))
    A("not in the typical row.")
    dpg = p["duplicate_pair"]["model_vs_formula_grouped"]
    A("Two honesty notes on the same %d predictions. First: one salary (EUR"
      % p["n_anchors"])
    A("%s in 2026 terms) sits on two IDENTICAL anchor rows, so standard"
      % _eur(p["duplicate_pair"]["groups"][0]["salary_eur_2026"]))
    A("leave-one-out lets each twin's model see the other twin's salary;")
    A("holding the pair out together, the edge is %s ± %s instead of %s ± %s."
      % ("{:+,.0f}".format(dpg["mean_diff"]), _eur(dpg["se"]),
         "{:+,.0f}".format(pm["mean_diff"]), _eur(pm["se"])))
    ft = p["full_time_only"]
    A("Second: the Stepstone report prices full-time roles only, and two")
    A("anchors are part-time (Kaggle employment_type PT: EUR %s and %s in"
      % tuple(_eur(s) for s in ft["part_time_salary_2026"]))
    A("2026 terms - the lower of the two, EUR %s, is itself the lowest"
      % _eur(min(ft["part_time_salary_2026"])))
    A("anchor in the whole set, and the second-lowest anchor is full-time).")
    A("Re-running leave-one-out on the %d full-time anchors"
      % ft["n"])
    A("only (the part-time rows leave the training folds too), the edge is")
    A("%s ± %s (MAE EUR %s vs %s), with median errors EUR %s (model) vs %s"
      % ("{:+,.0f}".format(ft["paired"]["mean_diff"]),
         _eur(ft["paired"]["se"]),
         _eur(ft["mae"]["model_interaction"]), _eur(ft["mae"]["formula"]),
         _eur(ft["median_ae"]["model_interaction"]),
         _eur(ft["median_ae"]["formula"])))
    A("(comparator) - same direction, smaller size.")
    ia = p["paired"]["interaction_vs_additive"]
    pa = p["paired"]["model_additive_vs_formula"]
    A("Most of the edge is already there WITHOUT the interaction column:")
    A("the additive variant sits at %s ± %s EUR vs the comparator, and the"
      % ("{:+,.0f}".format(pa["mean_diff"]), _eur(pa["se"])))
    A("interaction adds only %s ± %s more - within noise. The interaction"
      % ("{:+,.0f}".format(ia["mean_diff"]), _eur(ia["se"])))
    A("column is NOT where the edge comes from.")
    po = p["paired"]["formula_override_vs_raw"]
    pn = p["paired"]["model_no_override_vs_formula"]
    A("Data-cleaning check: the Principal/Staff bucketing fix (3 anchor")
    A("rows) changes the comparator's own errors by %s ± %s EUR (negative ="
      % ("{:+,.0f}".format(po["mean_diff"]), _eur(po["se"])))
    A("fix helps); it is a cleaning decision with a measured effect, not a")
    A("cosmetic one - and it matters to the headline, not just to the")
    A("comparator: with the override removed from the model's training rows")
    A("(raw Kaggle experience buckets), the edge against the unchanged,")
    A("with-fix comparator drops to %s ± %s from %s ± %s."
      % ("{:+,.0f}".format(pn["mean_diff"]), _eur(pn["se"]),
         "{:+,.0f}".format(pm["mean_diff"]), _eur(pm["se"])))
    A("")
    A("![Leave-one-out scatter](figures/loo_scatter.svg)")
    A("")
    A("## Where the difference lives")
    A("")
    A("| Experience bucket | Formula MAE | Model MAE | Anchors |")
    A("|---|---:|---:|---:|")
    bm = p["bucket_mae"]
    for i, bucket in enumerate(bm["buckets"]):
        A("| %s | %s | %s | %d |"
          % (bucket, _eur(bm["formula"][i]), _eur(bm["model_interaction"][i]),
             p["bucket_counts"][i]))
    A("")
    A("![Errors by bucket](figures/bucket_mae.svg)")
    A("")
    A("## What each factor is worth (EUR, on the base profile)")
    A("")
    A("| Factor | Model says | Comparator formula implies |")
    A("|---|---:|---:|")
    for c in p["contrasts"]:
        A("| %s | %s | %s |"
          % (c["factor"], "{:+,.0f}".format(c["model_eur"]),
             "{:+,.0f}".format(c["formula_eur"])))
    A("")
    A("The model's factor sizes are prediction contrasts on a fixed profile")
    A("(Data Scientist, 3-5 years, degree, no leadership, 51-500 employees,")
    A("national), not raw coefficients - each number is the profile's salary")
    A("change when only that factor moves.")
    A("")
    cc = p["city_contrast_sensitivity"]
    A("No location row appears, on purpose: the anchors are country-level and")
    A("their national location never occurs in the synthetic rows, so a model")
    A("city-vs-national contrast is not identifiable from real data - it")
    A("tracks the anchors' level, not the city. Committed evidence: such a")
    A("contrast reads %s EUR as committed, %s with the anchors' salaries"
      % ("{:+,.0f}".format(cc["as_committed"]),
         "{:+,.0f}".format(cc["anchors_x_0_8"])))
    A("scaled to x0.8, %s at x1.2. Cities stay comparator math only; no"
      % "{:+,.0f}".format(cc["anchors_x_1_2"]))
    A("model claim is made about them.")
    A("")
    cf = {c["factor"]: c for c in p["contrasts"]}
    c1125 = cf["Experience: 11-25 vs 3-5 years"]
    A("The largest model-comparator disagreement is 11-25 years (%s vs %s"
      % ("{:+,.0f}".format(c1125["model_eur"]),
         "{:+,.0f}".format(c1125["formula_eur"])))
    A("EUR); they also disagree, smaller, on 1-2 years, the 1-50-employee")
    A("company, the ML category and leadership - each visible in the table")
    A("above. The oversized 11-25-year effect is the model reading the real")
    A("principal/director salaries: the additive model (no interaction)")
    A("already puts 11-25 years at %s EUR on the base profile, so it is"
      % "{:+,.0f}".format(c1125["model_additive_eur"]))
    A("not an interaction artifact.")
    A("")
    A("![Factor worth](figures/factor_worth.svg)")
    A("")
    A("## Scenarios a candidate can sanity-check")
    A("")
    A("| Profile | Comparator formula | Repo model |")
    A("|---|---:|---:|")
    for s in p["scenarios"]:
        A("| %s | EUR %s | EUR %s |" % (s["label"], _eur(s["formula_eur"]),
                                         _eur(s["model_eur"])))
    A("")
    A("Context: the anchors' median real salary (2026 terms) is EUR %s."
      % _eur(p["anchors_median_2026"]))
    A("")
    A("## Cost of being wrong")
    A("")
    A("Whoever sets the expectation with the worse forecaster absorbs the gap")
    A("as money: a candidate who anchors too low loses that difference every")
    A("year and compounds it through future raises; anchoring too high costs")
    A("offers. On this data the measured risk size is a median leave-one-out")
    A("error of EUR %s for the comparator formula and EUR %s for the model"
      % (_eur(p["metrics"]["formula"]["median_ae"]),
         _eur(p["metrics"]["model_interaction"]["median_ae"])))
    A("on a typical anchor. The negotiation framing is context, not data;")
    A("the LOO errors are the data.")
    A("")
    A("## Recommendation a hiring manager can judge")
    A("")
    A("1. Judge a salary model on real, held-out salaries - never on metrics")
    A("   computed against data manufactured from the model's own formula.")
    pm2 = p["paired"]["model_vs_formula"]
    z2 = abs(pm2["mean_diff"]) / pm2["se"] if pm2["se"] else 0.0
    if pm2["mean_diff"] < 0 and z2 >= 2:
        winner = ("On this evidence the model is the one to run: EUR {:,.0f} ± {:,.0f} lower "
                  "mean abs. error per anchor (≥ 2 SE).".format(-pm2["mean_diff"], pm2["se"]))
    elif pm2["mean_diff"] < 0 and z2 >= 1:
        winner = ("On this evidence the model is directionally better - EUR {:,.0f} ± {:,.0f} "
                  "per anchor (~{:.1f} SE) - but that is suggestive, not proof, on {} anchors; "
                  "run it, and treat the edge as unproven until more real data lands.".format(
                      -pm2["mean_diff"], pm2["se"], z2, p["n_anchors"]))
    elif pm2["mean_diff"] > 0 and z2 >= 1:
        winner = ("On this evidence the report's own formula is the one to run (the model is "
                  "EUR {:,.0f} ± {:,.0f} WORSE per anchor) - the learned model adds nothing "
                  "measurable here.".format(pm2["mean_diff"], pm2["se"]))
    else:
        winner = ("On this evidence it is a tie inside one standard error: run the simpler one "
                  "- the report's formula - and revisit when fresher real data exists.")
    A("2. %s" % winner)
    A("3. The %d anchors are few and self-reported; treat both forecasters as"
      % p["n_anchors"])
    A("   rough (median errors EUR %s for the comparator, %s for the model),"
      % (_eur(p["metrics"]["formula"]["median_ae"]),
         _eur(p["metrics"]["model_interaction"]["median_ae"])))
    A("   and re-run this benchmark with fresher real data before pricing")
    A("   anything that matters.")
    A("")
    A("## Candidate questions considered and rejected")
    A("")
    A("1. **Chosen:** which forecaster lands closer to real salaries (the")
    A("   number a candidate or HR team actually acts on), measured against")
    A("   the repo's comparator formula (seed ratios x unsourced role")
    A("   baselines), with the anchors as the only real check.")
    A("2. *Which skill should I learn next for the German market?* - needs")
    A("   live postings plus a personal resume, has no public ground truth to")
    A("   verify against, and live fetches are not byte-reproducible; stays an")
    A("   app feature, not a checkable benchmark. Rejected.")
    A("3. *Do the city multipliers match live-posting geography?* - postings")
    A("   carry no salaries, so there is nothing to match; city multipliers")
    A("   cannot be validated by any data in this repo. Rejected (and the")
    A("   model's city contrast is dropped for exactly this reason - see the")
    A("   factor section).")
    A("4. *What is a degree/leadership worth in EUR?* - a slice of the chosen")
    A("   question's factor table, not a decision on its own. Folded in.")
    A("")
    A("## Honest limits")
    A("")
    A("- %d self-reported survey anchors (2020-2022, one country) is a small,"
      % p["n_anchors"])
    A("  noisy sample: every paired difference carries a standard error, and")
    A("  ties are ties.")
    A("- The anchors carry no city (Kaggle is country-level) and 'national'")
    A("  never occurs in the synthetic rows, so NOTHING here validates the")
    A("  city or state multipliers; the model's city contrasts are not")
    A("  identifiable from real data, and no model claim is made about cities")
    A("  (the factor section commits the anchor-scaling evidence).")
    A("- Education is defaulted to degree for all anchors (not knowable from")
    A("  the dataset); leadership and company size come from title/size")
    A("  keyword mapping - labelled heuristics, not ground truth.")
    A("- The inflation adjustment (3.5%/year to 2026) is an assumption; a")
    A("  different rate moves every anchor and therefore every result.")
    cb = p["comparator_baselines"]
    A("- The comparator's five role baselines (EUR %s / %s / %s / %s / %s)"
      % tuple(_eur(cb[k]) for k in ("Data Scientist", "Data Analyst",
                                    "Data Engineer", "Machine Learning",
                                    "Business Intelligence")))
    A("  appear on no page of the local Stepstone PDF and have no extraction")
    A("  script - they are this repo's own seeds, which is why the comparator")
    A("  is labelled 'the repo's comparator formula', not 'what report")
    A("  readers run'. Scaling them x0.9 and x1.1 and re-running the whole")
    A("  benchmark, the model still leads on mean error (edge %s ± %s and"
      % ("{:+,.0f}".format(p["baseline_sensitivity"]["0.9"]["paired"]["mean_diff"]),
         _eur(p["baseline_sensitivity"]["0.9"]["paired"]["se"])))
    A("  %s ± %s EUR) - the direction survives a baseline miss."
      % ("{:+,.0f}".format(p["baseline_sensitivity"]["1.1"]["paired"]["mean_diff"]),
         _eur(p["baseline_sensitivity"]["1.1"]["paired"]["se"])))
    A("- The benchmark's synthetic training rows are reconstructed from the")
    A("  committed seeds (uniform category/city draws) instead of the")
    A("  production pipeline's live-posting distribution - the live fetch is")
    A("  ephemeral and could not reproduce byte-identically; the model design")
    A("  (features, interaction, Ridge alpha, real-data weight) is otherwise")
    A("  production-faithful, and the committed production pkl is not used")
    A("  here because retraining is required per fold.")
    fts = p["full_time_only"]["part_time_salary_2026"]
    A("- Two anchors are part-time (Kaggle employment_type PT: EUR %s and"
      % _eur(fts[0]))
    A("  %s in 2026 terms - the lower of the two, EUR %s, is itself the"
      % (_eur(fts[1]), _eur(min(fts))))
    A("  lowest anchor in the whole set, and the second-lowest anchor is")
    A("  full-time). They are kept - dropping inconvenient rows is how")
    A("  benchmarks lie - and the full-time-only comparison is in the answer")
    A("  section. For scale on squared error: the two lowest-salary anchors")
    A("  carry %s%% of the comparator's and %s%% of the model's squared"
      % ("{:.0f}".format(100 * p["rmse_shares"]["formula"]["two_lowest_anchors"]),
         "{:.0f}".format(100 * p["rmse_shares"]["model_interaction"]["two_lowest_anchors"])))
    A("  error, and the 11-25-year bucket carries %s%% of the comparator's -"
      % "{:.0f}".format(100 * p["rmse_shares"]["formula"]["bucket_11_25"]))
    A("  the squared-error story is tail-driven, not part-time-driven.")
    A("")
    A("## Rerun")
    A("")
    A("```bash")
    A("python analysis/run_analysis.py    # regenerates this report byte-identically")
    A("python -m pytest                   # the test suite")
    A("python analysis/verify_report.py  # fails if any committed number drifts")
    A("```")
    A("")
    return "\n".join(L)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the salary benchmark")
    parser.add_argument("--date", default=dt.date.today().isoformat())
    parser.add_argument("--reports-dir", default=DEFAULT_REPORTS)
    parser.add_argument("--figures-dir", default=DEFAULT_FIGURES)
    args = parser.parse_args(argv)

    payload = run()

    os.makedirs(args.reports_dir, exist_ok=True)
    report_path = os.path.join(args.reports_dir,
                               "salary_benchmark_%s.md" % args.date)
    json_path = os.path.join(args.reports_dir, "salary_benchmark_results.json")

    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write("\n")
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write(build_report(payload, args.date))
        fh.write("\n")

    svg.scatter_svg(
        {"formula": list(zip(payload["actual"],
                             payload["predictions"]["formula"])),
         "model": list(zip(payload["actual"],
                           payload["predictions"]["model_interaction"]))},
        os.path.join(args.figures_dir, "loo_scatter.svg"),
        "Real vs predicted salaries",
        "the %d real anchors (leave-one-out)" % payload["n_anchors"],
        {"formula": "EUR " + _eur(payload["metrics"]["formula"]["mae"]),
         "model": "EUR " + _eur(payload["metrics"]["model_interaction"]["mae"])},
    )
    svg.factor_pairs_svg(
        payload["contrasts"],
        os.path.join(args.figures_dir, "factor_worth.svg"),
        "What each factor is worth (EUR)",
        "prediction contrast on the fixed base profile",
    )
    svg.bucket_mae_svg(
        payload["bucket_mae"]["buckets"],
        {"formula": payload["bucket_mae"]["formula"],
         "model": payload["bucket_mae"]["model_interaction"]},
        os.path.join(args.figures_dir, "bucket_mae.svg"),
        "Where the errors live, by experience",
        "mean absolute leave-one-out error (EUR)",
    )

    print("report:  %s" % report_path)
    print("numbers: %s" % json_path)
    for v in VARIANTS:
        print("%-20s LOO MAE EUR %s" % (v, _eur(payload["metrics"][v]["mae"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
