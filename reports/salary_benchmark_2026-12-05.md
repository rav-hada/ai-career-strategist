# Salary benchmark - generated 2026-12-05 by analysis/run_analysis.py

**Question:** a candidate (or an HR team pricing a role) needs one
number: what should this profile earn in Germany? The salary report's
own multiplier math produces that number, and it is what readers of the
report actually use. This repo layers a learned model on top. **Which
one lands closer to real salaries - and is the model worth running
at all?**

**Data (all committed, reproducible):** 27 real, self-reported German
data salaries (Kaggle survey, work years 2020-2022, DE + EUR only),
mapped with the pipeline's own rules, inflation-adjusted to 2026 at
3.5%/year - a LABELLED ASSUMPTION from 1_prepare_data.py, not data.
The multiplier seeds are Stepstone-report-derived. The model's
training rows are SYNTHETIC - manufactured from the formula itself
(baseline x multipliers + EUR 4,500 noise) - which is exactly why the
evaluation below uses only the real anchors, leave-one-out.

## Why the repo's published metrics cannot answer this

2_train_model.py reports MAE and R-squared on a random 20% split of
the training data - but 10,000 of those rows are manufactured FROM the
formula. Scoring the model on them is circular: it measures how well
the model re-learns the formula, not whether it tracks reality. The
only real data here is the 27 anchors, so every model number below is
leave-one-out: the anchor being predicted never touches the model that
predicts it.

## The answer (leave-one-out on the 27 real anchors, EUR in 2026 terms)

| Forecaster | MAE | RMSE | Median abs. error |
|---|---:|---:|---:|
| Floor: the category's national median, nothing else | 28,712 | 41,212 | 13,802 |
| The report's own formula (baseline x multipliers) | 19,932 | 27,642 | 10,742 |
| Formula WITHOUT the Principal/Staff bucketing fix | 21,026 | 30,204 | 10,742 |
| Repo model, additive (Ridge, no interaction) | 16,247 | 22,133 | 10,960 |
| Repo model with interaction (production design) | 15,427 | 19,290 | 12,921 |

Model vs formula, paired on the same anchors: mean abs-error difference
-4,505 ± 2,303 EUR (model minus formula; 12 wins, 15 losses out of 27) - directionally in the model's favor, not decisive at this sample size.
Read the shape, not just the mean: the model wins fewer rows but wins
them big - the edge is concentrated in the 11-25-year bucket (MAE
EUR 22,230 vs the formula's EUR 48,344 there), while the model's MEDIAN error
is slightly worse (EUR 12,921 vs 10,742): the advantage lives in the tail,
not in the typical row.
The additive variant (no interaction) sits at -3,685 ± 1,968 EUR vs the
formula - the interaction column is where any model edge has to come
from, since the additive model can only reproduce the formula's shape.
Data-cleaning check: the Principal/Staff bucketing fix changes the
formula's own errors by -1,094 ± 607 EUR (negative = fix helps); it is a
cleaning decision with a measured effect, not a cosmetic one.

![Leave-one-out scatter](figures/loo_scatter.svg)

## Where the difference lives

| Experience bucket | Formula MAE | Model MAE | Anchors |
|---|---:|---:|---:|
| 1 - 2 Jahre | 14,562 | 13,307 | 10 |
| 3 - 5 Jahre | 15,805 | 16,333 | 8 |
| 6 - 10 Jahre | 6,095 | 10,408 | 4 |
| 11 - 25 Jahre | 48,344 | 22,230 | 5 |

![Errors by bucket](figures/bucket_mae.svg)

## What each factor is worth (EUR, on the base profile)

| Factor | Model says | Report formula implies |
|---|---:|---:|
| Location: München vs national | +12,935 | +14,468 |
| Experience: 1-2 vs 3-5 years | -4,118 | -7,428 |
| Experience: 6-10 vs 3-5 years | +8,920 | +8,883 |
| Experience: 11-25 vs 3-5 years | +48,018 | +17,229 |
| No degree vs degree | -10,596 | -9,250 |
| Leadership vs none | +17,580 | +12,964 |
| Company 1-50 vs 51-500 | -12,630 | -6,947 |
| Company >5,000 vs 51-500 | +11,050 | +13,007 |
| Category: ML vs Data Scientist | +7,166 | +3,382 |

The model's factor sizes are prediction contrasts on a fixed profile
(Data Scientist, 3-5 years, degree, no leadership, 51-500 employees,
national), not raw coefficients - each number is the profile's salary
change when only that factor moves.

![Factor worth](figures/factor_worth.svg)

## Scenarios a candidate can sanity-check

| Profile | Report formula | Repo model |
|---|---:|---:|
| Data Scientist, 3-5 years, mid-size company, national | EUR 71,979 | EUR 75,921 |
| Same, but Munich | EUR 86,447 | EUR 88,857 |
| ML lead, 11-25 years, >5,000-employee company | EUR 130,138 | EUR 127,598 |

Context: the anchors' median real salary (2026 terms) is EUR 77,200.

## Cost of being wrong

Whoever sets the expectation with the worse forecaster absorbs the gap
as money: a candidate who anchors too low loses that difference every
year and compounds it through future raises; anchoring too high costs
offers. On this data the measured risk size is a median leave-one-out
error of EUR 10,742 for the report formula and EUR 12,921 for the model
on a typical anchor. The negotiation framing is context, not data;
the LOO errors are the data.

## Recommendation a hiring manager can judge

1. Judge a salary model on real, held-out salaries - never on metrics
   computed against data manufactured from the model's own formula.
2. On this evidence the model is directionally better - EUR 4,505 ± 2,303 per anchor (~2.0 SE) - but that is suggestive, not proof, on 27 anchors; run it, and treat the edge as unproven until more real data lands.
3. The 27 anchors are few and self-reported; treat both forecasters as
   rough (median errors near EUR 10,742), and re-run this benchmark with
   fresher real data before pricing anything that matters.

## Candidate questions considered and rejected

1. **Chosen:** which forecaster lands closer to real salaries (the
   number a candidate or HR team actually acts on), measured against
   the report's own formula - what report readers run - with the
   anchors as the only real check.
2. *Which skill should I learn next for the German market?* - needs
   live postings plus a personal resume, has no public ground truth to
   verify against, and live fetches are not byte-reproducible; stays an
   app feature, not a checkable benchmark. Rejected.
3. *Do the city multipliers match live-posting geography?* - postings
   carry no salaries, so there is nothing to match; city multipliers
   cannot be validated by any data in this repo. Rejected (and stated
   as a limit).
4. *What is a degree/leadership worth in EUR?* - a slice of the chosen
   question's factor table, not a decision on its own. Folded in.

## Honest limits

- 27 self-reported survey anchors (2020-2022, one country) is a small,
  noisy sample: every paired difference carries a standard error, and
  ties are ties.
- The anchors carry no city (Kaggle is country-level), so NOTHING here
  validates the city or state multipliers - the Munich contrast is the
  report's number echoed by the model, not an independently checked
  fact.
- Education is defaulted to degree for all anchors (not knowable from
  the dataset); leadership and company size come from title/size
  keyword mapping - labelled heuristics, not ground truth.
- The inflation adjustment (3.5%/year to 2026) is an assumption; a
  different rate moves every anchor and therefore every result.
- The benchmark's synthetic training rows are reconstructed from the
  committed seeds (uniform category/city draws) instead of the
  production pipeline's live-posting distribution - the live fetch is
  ephemeral and could not reproduce byte-identically; the model design
  (features, interaction, Ridge alpha, real-data weight) is otherwise
  production-faithful, and the committed production pkl is not used
  here because retraining is required per fold.
- Two anchors look like part-time or intern-ish pay (EUR 17,210 and 24,941 in
  2026 terms); they are kept - dropping inconvenient rows is how
  benchmarks lie - but they dominate the RMSE of every forecaster.

## Rerun

```bash
python analysis/run_analysis.py    # regenerates this report byte-identically
python -m pytest                   # the test suite
python analysis/verify_report.py  # fails if any committed number drifts
```

