# AI Career Strategist: What Should This Profile Earn in Germany — and Does the Model Beat the Salary Report's Own Math?

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![dbt](https://img.shields.io/badge/dbt-Core-orange)
![DuckDB](https://img.shields.io/badge/DuckDB-warehouse-yellow)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B)
![Tests](https://img.shields.io/badge/tests-pytest-brightgreen)

## ❓ The question this repo answers

A candidate — or an HR team pricing a role — needs one number: what should
this profile earn in Germany? The Stepstone salary report's own multiplier
math produces that number, and it is what readers of the report actually
run (category baseline × city × experience × education × leadership ×
company size). This repo layers a learned, explainable model on top.

> **Which forecaster lands closer to real salaries — and is the learned
> model worth running at all?**

## 📊 The answer (measured the only way it can be: on real, held-out salaries)

The repo's training data is 10,000 SYNTHETIC rows manufactured from the
report's formula itself (plus EUR 4,500 noise) with 27 real, self-reported
German survey salaries (Kaggle, 2020-2022, inflation-adjusted to 2026 at
3.5%/year — a labelled assumption) as ground-truth anchors. That makes the
model's published MAE/R² circular — it is scored against data built from its
own formula. The honest test is **leave-one-out on the 27 real anchors**:
each anchor is predicted by a model that never saw it.

| Forecaster | LOO MAE (EUR) | LOO median abs. error |
|---|---:|---:|
| Floor: the category's national median, nothing else | 28,712 | 13,802 |
| **The report's own formula** (what report readers run) | **19,932** | **10,742** |
| Formula WITHOUT the Principal/Staff bucketing fix | 21,026 | 10,742 |
| Repo model, additive (Ridge, no interaction) | 16,247 | 10,960 |
| **Repo model with interaction (production design)** | **15,427** | 12,921 |

Paired on the same anchors, the model-minus-formula mean absolute-error
difference is **-4,505 ± 2,303 EUR** (12 wins, 15 losses out of 27) —
**directionally in the model's favor, not decisive at this sample size**.
Read the shape, not just the mean: the model wins fewer rows but wins them
big — the edge is concentrated in the 11-25-year bucket (MAE EUR 22,230 vs
the formula's 48,344 there), while its MEDIAN error is slightly worse
(12,921 vs 10,742). The advantage lives in the tail — the principal/
director rows — not the typical row.

Where the difference lives, by experience bucket:

| Experience bucket | Formula MAE | Model MAE | Real anchors |
|---|---:|---:|---:|
| 1 - 2 years | 14,562 | 13,307 | 10 |
| 3 - 5 years | 15,805 | 16,333 | 8 |
| 6 - 10 years | 6,095 | 10,408 | 4 |
| 11 - 25 years | 48,344 | 22,230 | 5 |

![Errors by bucket](reports/figures/bucket_mae.svg)

Two bonus findings, both measured: the additive variant sits at
-3,685 ± 1,968 EUR vs the formula (the interaction column is where the edge
comes from), and the repo's Principal/Staff bucketing fix changes the
formula's own errors by -1,094 ± 607 EUR (negative = the fix helps) — a
data-cleaning decision with a measured effect, not a cosmetic one.

Full checkable analysis with figures:
[`reports/salary_benchmark_2026-12-05.md`](reports/salary_benchmark_2026-12-05.md).

![Leave-one-out scatter](reports/figures/loo_scatter.svg)

## 💶 What each factor is worth (EUR, on the base profile)

Prediction contrasts on a fixed profile (Data Scientist, 3-5 years, degree,
no leadership, 51-500 employees, national) — each number is the salary change
when only that factor moves:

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

The oversized 11-25-year effect is the model reading the real principal/
director salaries through its interaction column — visible, inspectable, and
the one place the model and the report's math genuinely disagree.

![Factor worth](reports/figures/factor_worth.svg)

## 🧮 Scenarios a candidate can sanity-check

| Profile | Report formula | Repo model |
|---|---:|---:|
| Data Scientist, 3-5 years, mid-size company, national | EUR 71,979 | EUR 75,921 |
| Same, but Munich | EUR 86,447 | EUR 88,857 |
| ML lead, 11-25 years, >5,000-employee company | EUR 130,138 | EUR 127,598 |

Context: the anchors' median real salary (2026 terms) is EUR 77,200.

## ⚖️ Cost of being wrong, and the recommendation

Whoever sets the expectation with the worse forecaster absorbs the gap as
money: anchoring too low loses it every year and compounds through future
raises; anchoring too high costs offers. The measured risk size is a median
leave-one-out error of EUR 10,742 (formula) and EUR 12,921 (model) on a
typical anchor.

1. Judge a salary model on real, held-out salaries — never on metrics
   computed against data manufactured from the model's own formula.
2. On this evidence the model is directionally better — EUR 4,505 ± 2,303
   per anchor — but that is suggestive, not proof, on 27 anchors; run it,
   and treat the edge as unproven until more real data lands.
3. The 27 anchors are few and self-reported; treat both forecasters as rough
   (median errors near EUR 10,742), and re-run this benchmark with fresher
   real data before pricing anything that matters.

**Honest limits (the full list is in the report):** the anchors carry no
city, so nothing here validates the city or state multipliers — the Munich
contrast is the report's number echoed by the model. Education is defaulted
to degree; leadership/size come from keyword mapping. The 3.5%/year
inflation adjustment is an assumption. Two anchors look like part-time pay
(EUR 17,210 and 24,941 in 2026 terms) and are kept — dropping inconvenient
rows is how benchmarks lie — but they dominate every forecaster's RMSE.

## 🏗️ The app behind the benchmark

A local-first career tool for the German data-job market. Upload your resume
and it compares you against real job postings, tells you how well you fit
each one and what salary to expect, and lets you chat with a free, local AI
coach about closing the gap — no resume text, job data, or chat messages
ever sent to a paid API.

![Pipeline diagram](docs/architecture_diagram.svg)

1. **Collect** — a public Kaggle salary dataset + live postings from the
   Bundesagentur für Arbeit job search, into a local DuckDB warehouse.
2. **Standardize** — dbt cleans messy locations and applies the report's
   multiplier math (city → state → national fallbacks), with data-quality
   tests that fail the pipeline on bad data.
3. **Learn** — an explainable Ridge model (one euro-amount per fact about
   you, plus a role×experience interaction), real salaries weighted heavily.
4. **Read your resume** — skills and years of experience extracted locally;
   German postings translated by a local model.
5. **Show your results** — a Streamlit app: fit-ranked job list, personalized
   salary, have/missing skills, and a local-AI coach.

## 🚀 How to run

### The app pipeline

Prerequisites: Python 3.11+, [Ollama](https://ollama.com) with a chat model
pulled, Kaggle API credentials, and (optionally) the Stepstone report PDF.

```bash
pip install -r requirements.txt

python 1_ingestion/fetch_job_data.py
python 1_ingestion/extract_city_multipliers.py
python 1_ingestion/extract_state_multipliers.py
python 1_ingestion/extract_experience_multipliers.py
python 1_ingestion/extract_categorical_multipliers.py
cd 2_dbt_transformations && dbt seed && dbt run && cd ..
python 3_ml_pipeline/1_prepare_data.py
python 3_ml_pipeline/2_train_model.py
streamlit run 5_frontend/app.py
```

### The benchmark (no network, no Kaggle, no Ollama needed)

```bash
pip install -r requirements-dev.txt   # or requirements.txt covers it too
python analysis/run_analysis.py      # -> reports/, byte-identical on rerun
python -m pytest                    # the test suite
python analysis/verify_report.py    # fails if any committed number drifts
```

Everything the benchmark needs is committed: the multiplier seeds and the
27 real anchors (`analysis/data/real_salary_anchors.csv`, extracted once
from the local database by `analysis/extract_anchors.py` with the pipeline's
own mapping rules).

## 📂 Project structure

```text
├── 1_ingestion/               # Kaggle salaries + Arbeitsagentur postings; PDF multiplier extraction
├── 2_dbt_transformations/     # dbt on DuckDB: staging model, quality tests, multiplier seeds
├── 3_ml_pipeline/             # synthetic training data, Ridge model, explanation chart
├── 4_rag_engine/              # resume↔job matching, local translation, local-AI gap coach
├── 5_frontend/                # Streamlit app
├── analysis/                  # the benchmark: anchors CSV, formula vs model LOO, verify gate
│   ├── core.py                # formula comparator, seed-reconstructed model, LOO harness
│   ├── run_analysis.py        # -> reports/salary_benchmark_<date>.md + JSON + figures
│   ├── verify_report.py       # no-drift gate for report/JSON/README numbers
│   └── data/real_salary_anchors.csv   # the 27 real anchors (committed, provenance-labelled)
├── tests/                     # pytest suite
└── reports/                   # generated benchmark + figures (committed)
```

## ⚖️ Engineering decisions and limits

**Strengths**
- **Truth discipline**: the circularity of scoring a model against its own
  formula is named and replaced with a real-data LOO benchmark; synthetic
  data, inflation assumptions and keyword heuristics are labelled
  everywhere; inconvenient outlier anchors are kept and shown.
- **Explainability by design**: Ridge with one-hot features and an explicit
  interaction column — every prediction decomposes into named euro amounts
  (the factor table above), and training/inference share one feature
  builder so they cannot drift apart.
- **Reproducibility**: the benchmark runs from committed files only, with
  fixed seeds — byte-identical reruns, enforced by `verify_report.py` and
  the test suite; figures are self-contained SVGs.
- **Local-first privacy**: resumes, postings and caches live in gitignored
  local files; the DuckDB warehouse never leaves the machine.

**Known limits**
- 27 self-reported survey anchors (one country, 2020-2022) is a small,
  noisy sample: paired differences carry standard errors and ties are ties.
- City and state multipliers are validated by NO real data in this repo
  (anchors are country-level); the Munich numbers inherit the report.
- The benchmark's synthetic rows are reconstructed from the committed
  seeds (uniform category/city draws) instead of the production pipeline's
  live-posting distribution — live fetches are ephemeral and could not
  reproduce byte-identically; everything else about the model design is
  production-faithful, and the committed production pkl is unused because
  LOO requires retraining per fold.
- The app's live-posting fetches and PDF extraction depend on external
  services; the benchmark deliberately does not.

---

Checkable report: [`reports/salary_benchmark_2026-12-05.md`](reports/salary_benchmark_2026-12-05.md) ·
all numbers: [`reports/salary_benchmark_results.json`](reports/salary_benchmark_results.json) ·
regenerate: `python analysis/run_analysis.py`
