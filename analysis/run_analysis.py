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
    "formula": "The report's own formula (baseline x multipliers)",
    "formula_no_override": "Formula WITHOUT the Principal/Staff bucketing fix",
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
    }

    bucket_mae = {}
    for variant in ("formula", "model_interaction"):
        per_bucket = []
        for bucket in BUCKETS:
            mask = (anchors["experience_level"] == bucket).to_numpy()
            per_bucket.append(float(np.abs(preds[variant][mask] - y[mask]).mean()))
        bucket_mae[variant] = per_bucket
    bucket_counts = [int((anchors["experience_level"] == bucket).sum())
                     for bucket in BUCKETS]

    model_full = core.train_model(synthetic, anchors, use_interaction=True)
    contrasts = core.factor_contrasts(model_full, maps)
    scenarios = []
    for label, overrides in [
        ("Data Scientist, 3-5 years, mid-size company, national",
         {}),
        ("Same, but Munich", {"clean_location": "München"}),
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
    A("number: what should this profile earn in Germany? The salary report's")
    A("own multiplier math produces that number, and it is what readers of the")
    A("report actually use. This repo layers a learned model on top. **Which")
    A("one lands closer to real salaries - and is the model worth running")
    A("at all?**")
    A("")
    A("**Data (all committed, reproducible):** %d real, self-reported German"
      % p["n_anchors"])
    A("data salaries (Kaggle survey, work years 2020-2022, DE + EUR only),")
    A("mapped with the pipeline's own rules, inflation-adjusted to %d at"
      % core.CURRENT_YEAR)
    A("%.1f%%/year - a LABELLED ASSUMPTION from 1_prepare_data.py, not data."
      % (100 * core.GROWTH))
    A("The multiplier seeds are Stepstone-report-derived. The model's")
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
    pa = p["paired"]["model_additive_vs_formula"]
    A("The additive variant (no interaction) sits at %s ± %s EUR vs the"
      % ("{:+,.0f}".format(pa["mean_diff"]), _eur(pa["se"])))
    A("formula - the interaction column is where any model edge has to come")
    A("from, since the additive model can only reproduce the formula's shape.")
    po = p["paired"]["formula_override_vs_raw"]
    A("Data-cleaning check: the Principal/Staff bucketing fix changes the")
    A("formula's own errors by %s ± %s EUR (negative = fix helps); it is a"
      % ("{:+,.0f}".format(po["mean_diff"]), _eur(po["se"])))
    A("cleaning decision with a measured effect, not a cosmetic one.")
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
    A("| Factor | Model says | Report formula implies |")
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
    A("![Factor worth](figures/factor_worth.svg)")
    A("")
    A("## Scenarios a candidate can sanity-check")
    A("")
    A("| Profile | Report formula | Repo model |")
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
    A("error of EUR %s for the report formula and EUR %s for the model"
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
    A("   rough (median errors near EUR %s), and re-run this benchmark with"
      % _eur(min(p["metrics"]["formula"]["median_ae"],
                 p["metrics"]["model_interaction"]["median_ae"])))
    A("   fresher real data before pricing anything that matters.")
    A("")
    A("## Candidate questions considered and rejected")
    A("")
    A("1. **Chosen:** which forecaster lands closer to real salaries (the")
    A("   number a candidate or HR team actually acts on), measured against")
    A("   the report's own formula - what report readers run - with the")
    A("   anchors as the only real check.")
    A("2. *Which skill should I learn next for the German market?* - needs")
    A("   live postings plus a personal resume, has no public ground truth to")
    A("   verify against, and live fetches are not byte-reproducible; stays an")
    A("   app feature, not a checkable benchmark. Rejected.")
    A("3. *Do the city multipliers match live-posting geography?* - postings")
    A("   carry no salaries, so there is nothing to match; city multipliers")
    A("   cannot be validated by any data in this repo. Rejected (and stated")
    A("   as a limit).")
    A("4. *What is a degree/leadership worth in EUR?* - a slice of the chosen")
    A("   question's factor table, not a decision on its own. Folded in.")
    A("")
    A("## Honest limits")
    A("")
    A("- %d self-reported survey anchors (2020-2022, one country) is a small,"
      % p["n_anchors"])
    A("  noisy sample: every paired difference carries a standard error, and")
    A("  ties are ties.")
    A("- The anchors carry no city (Kaggle is country-level), so NOTHING here")
    A("  validates the city or state multipliers - the Munich contrast is the")
    A("  report's number echoed by the model, not an independently checked")
    A("  fact.")
    A("- Education is defaulted to degree for all anchors (not knowable from")
    A("  the dataset); leadership and company size come from title/size")
    A("  keyword mapping - labelled heuristics, not ground truth.")
    A("- The inflation adjustment (3.5%/year to 2026) is an assumption; a")
    A("  different rate moves every anchor and therefore every result.")
    A("- The benchmark's synthetic training rows are reconstructed from the")
    A("  committed seeds (uniform category/city draws) instead of the")
    A("  production pipeline's live-posting distribution - the live fetch is")
    A("  ephemeral and could not reproduce byte-identically; the model design")
    A("  (features, interaction, Ridge alpha, real-data weight) is otherwise")
    A("  production-faithful, and the committed production pkl is not used")
    A("  here because retraining is required per fold.")
    A("- Two anchors look like part-time or intern-ish pay (EUR %s and %s in"
      % (("{:,.0f}".format(min(p["actual"]))),
         ("{:,.0f}".format(sorted(p["actual"])[1])))
      )
    A("  2026 terms); they are kept - dropping inconvenient rows is how")
    A("  benchmarks lie - but they dominate the RMSE of every forecaster.")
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
        "Real salaries vs what each forecaster predicted",
        "Leave-one-out on the %d real anchors - each predicted by a model that never saw it"
        % payload["n_anchors"],
        {"formula": "EUR " + _eur(payload["metrics"]["formula"]["mae"]),
         "model": "EUR " + _eur(payload["metrics"]["model_interaction"]["mae"])},
    )
    svg.factor_pairs_svg(
        payload["contrasts"],
        os.path.join(args.figures_dir, "factor_worth.svg"),
        "What each factor is worth, model vs the report's own math",
        "EUR change on the fixed base profile when only that factor moves",
    )
    svg.bucket_mae_svg(
        payload["bucket_mae"]["buckets"],
        {"formula": payload["bucket_mae"]["formula"],
         "model": payload["bucket_mae"]["model_interaction"]},
        os.path.join(args.figures_dir, "bucket_mae.svg"),
        "Where the errors live, by experience",
        "Mean absolute leave-one-out error per experience bucket (EUR)",
    )

    print("report:  %s" % report_path)
    print("numbers: %s" % json_path)
    for v in VARIANTS:
        print("%-20s LOO MAE EUR %s" % (v, _eur(payload["metrics"][v]["mae"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
