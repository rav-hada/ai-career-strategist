# Salary benchmark - generated 2026-12-05 by analysis/run_analysis.py

**Question:** a candidate (or an HR team pricing a role) needs one
number: what should this profile earn in Germany? The repo's
comparator - the committed multiplier seeds: experience, education,
leadership, company-size and city ratios consistent with the Stepstone
2026 report's IT tables (pages 42-43), applied to five role baselines
that appear on no report page (unsourced repo seeds) - produces that
number. This repo layers a learned model on top. **Which one lands
closer to real salaries - and is the model worth running at all?**

**Data (all committed, reproducible):** 27 real, self-reported German
data salaries (Kaggle dataset ruchi798/data-science-job-salaries,
work years 2020-2022, DE + EUR only),
mapped with the pipeline's own rules, inflation-adjusted to 2026 at
3.5%/year - a LABELLED ASSUMPTION from 1_prepare_data.py, not data.
The comparator's ratios match the Stepstone IT tables; its role
baselines are this repo's own seeds (unsourced). The model's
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
| The repo's comparator formula (seed ratios x role baselines) | 19,932 | 27,642 | 10,742 |
| Comparator formula WITHOUT the Principal/Staff fix | 21,026 | 30,204 | 10,742 |
| Repo model, additive (Ridge, no interaction) | 16,247 | 22,133 | 10,960 |
| Repo model with interaction (production design) | 15,427 | 19,290 | 12,921 |

Model vs formula, paired on the same anchors: mean abs-error difference
-4,505 ± 2,303 EUR (model minus formula; 12 wins, 15 losses out of 27) - directionally in the model's favor, not decisive at this sample size.
Read the shape, not just the mean: the model wins fewer rows but wins
them big - the edge is concentrated in the 11-25-year bucket (MAE
EUR 22,230 vs the formula's EUR 48,344 there), while the model's MEDIAN error
is slightly worse (EUR 12,921 vs 10,742): the advantage lives in the tail,
not in the typical row.
Two honesty notes on the same 27 predictions. First: one salary (EUR
91,167 in 2026 terms) sits on two IDENTICAL anchor rows, so standard
leave-one-out lets each twin's model see the other twin's salary;
holding the pair out together, the edge is -4,281 ± 2,328 instead of -4,505 ± 2,303.
Second: the Stepstone report prices full-time roles only, and two
anchors are part-time (Kaggle employment_type PT: EUR 17,210 and 57,376 in
2026 terms - the lower of the two, EUR 17,210, is itself the lowest
anchor in the whole set, and the second-lowest anchor is full-time).
Re-running leave-one-out on the 25 full-time anchors
only (the part-time rows leave the training folds too), the edge is
-3,051 ± 2,576 (MAE EUR 16,030 vs 19,081), with median errors EUR 12,741 (model) vs 9,287
(comparator) - same direction, smaller size.
Most of the edge is already there WITHOUT the interaction column:
the additive variant sits at -3,685 ± 1,968 EUR vs the comparator, and the
interaction adds only -820 ± 1,075 more - within noise. The interaction
column is NOT where the edge comes from.
Data-cleaning check: the Principal/Staff bucketing fix (3 anchor
rows) changes the comparator's own errors by -1,094 ± 607 EUR (negative =
fix helps); it is a cleaning decision with a measured effect, not a
cosmetic one - and it matters to the headline, not just to the
comparator: with the override removed from the model's training rows
(raw Kaggle experience buckets), the edge against the unchanged,
with-fix comparator drops to -3,667 ± 2,294 from -4,505 ± 2,303.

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

| Factor | Model says | Comparator formula implies |
|---|---:|---:|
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

No location row appears, on purpose: the anchors are country-level and
their national location never occurs in the synthetic rows, so a model
city-vs-national contrast is not identifiable from real data - it
tracks the anchors' level, not the city. Committed evidence: such a
contrast reads +12,935 EUR as committed, +28,890 with the anchors' salaries
scaled to x0.8, -3,019 at x1.2. Cities stay comparator math only; no
model claim is made about them.

The largest model-comparator disagreement is 11-25 years (+48,018 vs +17,229
EUR); they also disagree, smaller, on 1-2 years, the 1-50-employee
company, the ML category and leadership - each visible in the table
above. The oversized 11-25-year effect is the model reading the real
principal/director salaries: the additive model (no interaction)
already puts 11-25 years at +29,959 EUR on the base profile, so it is
not an interaction artifact.

![Factor worth](figures/factor_worth.svg)

## Scenarios a candidate can sanity-check

| Profile | Comparator formula | Repo model |
|---|---:|---:|
| Data Scientist, 3-5 years, mid-size company, national | EUR 71,979 | EUR 75,921 |
| ML lead, 11-25 years, >5,000-employee company | EUR 130,138 | EUR 127,598 |

Context: the anchors' median real salary (2026 terms) is EUR 77,200.

## Cost of being wrong

Whoever sets the expectation with the worse forecaster absorbs the gap
as money: a candidate who anchors too low loses that difference every
year and compounds it through future raises; anchoring too high costs
offers. On this data the measured risk size is a median leave-one-out
error of EUR 10,742 for the comparator formula and EUR 12,921 for the model
on a typical anchor. The negotiation framing is context, not data;
the LOO errors are the data.

## Recommendation a hiring manager can judge

1. Judge a salary model on real, held-out salaries - never on metrics
   computed against data manufactured from the model's own formula.
2. On this evidence the model is directionally better - EUR 4,505 ± 2,303 per anchor (~2.0 SE) - but that is suggestive, not proof, on 27 anchors; run it, and treat the edge as unproven until more real data lands.
3. The 27 anchors are few and self-reported; treat both forecasters as
   rough (median errors EUR 10,742 for the comparator, 12,921 for the model),
   and re-run this benchmark with fresher real data before pricing
   anything that matters.

## Candidate questions considered and rejected

1. **Chosen:** which forecaster lands closer to real salaries (the
   number a candidate or HR team actually acts on), measured against
   the repo's comparator formula (seed ratios x unsourced role
   baselines), with the anchors as the only real check.
2. *Which skill should I learn next for the German market?* - needs
   live postings plus a personal resume, has no public ground truth to
   verify against, and live fetches are not byte-reproducible; stays an
   app feature, not a checkable benchmark. Rejected.
3. *Do the city multipliers match live-posting geography?* - postings
   carry no salaries, so there is nothing to match; city multipliers
   cannot be validated by any data in this repo. Rejected (and the
   model's city contrast is dropped for exactly this reason - see the
   factor section).
4. *What is a degree/leadership worth in EUR?* - a slice of the chosen
   question's factor table, not a decision on its own. Folded in.

## Honest limits

- 27 self-reported survey anchors (2020-2022, one country) is a small,
  noisy sample: every paired difference carries a standard error, and
  ties are ties.
- The anchors carry no city (Kaggle is country-level) and 'national'
  never occurs in the synthetic rows, so NOTHING here validates the
  city or state multipliers; the model's city contrasts are not
  identifiable from real data, and no model claim is made about cities
  (the factor section commits the anchor-scaling evidence).
- Education is defaulted to degree for all anchors (not knowable from
  the dataset); leadership and company size come from title/size
  keyword mapping - labelled heuristics, not ground truth.
- The inflation adjustment (3.5%/year to 2026) is an assumption; a
  different rate moves every anchor and therefore every result.
- The comparator's five role baselines (EUR 74,500 / 62,000 / 71,000 / 78,000 / 65,000)
  appear on no page of the local Stepstone PDF and have no extraction
  script - they are this repo's own seeds, which is why the comparator
  is labelled 'the repo's comparator formula', not 'what report
  readers run'. Scaling them x0.9 and x1.1 and re-running the whole
  benchmark, the model still leads on mean error (edge -6,878 ± 3,227 and
  -3,733 ± 1,939 EUR) - the direction survives a baseline miss.
- The benchmark's synthetic training rows are reconstructed from the
  committed seeds (uniform category/city draws) instead of the
  production pipeline's live-posting distribution - the live fetch is
  ephemeral and could not reproduce byte-identically; the model design
  (features, interaction, Ridge alpha, real-data weight) is otherwise
  production-faithful, and the committed production pkl is not used
  here because retraining is required per fold.
- Two anchors are part-time (Kaggle employment_type PT: EUR 17,210 and
  57,376 in 2026 terms - the lower of the two, EUR 17,210, is itself the
  lowest anchor in the whole set, and the second-lowest anchor is
  full-time). They are kept - dropping inconvenient rows is how
  benchmarks lie - and the full-time-only comparison is in the answer
  section. For scale on squared error: the two lowest-salary anchors
  carry 18% of the comparator's and 20% of the model's squared
  error, and the 11-25-year bucket carries 65% of the comparator's -
  the squared-error story is tail-driven, not part-time-driven.

## Rerun

```bash
python analysis/run_analysis.py    # regenerates this report byte-identically
python -m pytest                   # the test suite
python analysis/verify_report.py  # fails if any committed number drifts
```

