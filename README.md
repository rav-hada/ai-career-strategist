# AI Career Strategist

A local-first career tool for the German data-science job market. Upload your
resume and it compares you against real job postings, tells you how well you
fit each one and what salary to expect, and lets you chat with a free, local
AI coach about closing the gap — all without sending your data to any paid
cloud service.

## The five-step pipeline

![Pipeline diagram](docs/architecture_diagram.svg)

1. **Collect the data** — pull in real salary figures and live job postings.
2. **Clean and standardize** — turn messy, inconsistent text into one fair, comparable number per job.
3. **Learn salary patterns** — teach a small model how experience, education, leadership and company size move pay up or down.
4. **Read your resume** — extract your skills and years of experience from your PDF.
5. **Show your results** — rank every job by fit, show a personalized salary, and open a chat with a local AI coach.

Everything after the very first data download runs entirely on your own computer —
no resume text, job data, or chat messages are ever sent to a paid API.

## Setup

Prerequisites:
- Python 3.11+ and a virtual environment (`python -m venv venv && source venv/bin/activate`)
- [Ollama](https://ollama.com) installed and running locally, with at least one chat model pulled (e.g. `ollama pull mistral-nemo` or `ollama pull llama3`)
- A [Kaggle](https://www.kaggle.com) account with API credentials configured (`~/.kaggle/kaggle.json`) — needed once, for `1_ingestion/fetch_job_data.py` to download the salary dataset
- Your own resume as a PDF, and (optionally) the Stepstone Gehaltsreport PDF this project's multiplier extraction scripts expect at `data/Stepstone_Gehaltsreport_2026.pdf`

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the pipeline once, in order, to populate `data/` from scratch:

```bash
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

Drop your resume in via the app's upload screen — it writes to `data/my_resume.pdf` itself, no manual copy needed.

## Folder-by-folder breakdown

### `1_ingestion/` — bringing in raw data

- **`fetch_job_data.py`** — Downloads a public dataset of ~600 real-world data-science
  salaries from Kaggle, and separately calls the German Federal Employment Agency's
  (Bundesagentur für Arbeit) public job search to pull live postings for roles like
  Data Scientist, Data Analyst and Data Engineer. Both are saved into the project's
  local database.
- **`extract_pdf_test.py`** — A throwaway diagnostic script used while building this
  project, to check whether a given page of the salary report PDF could be read as
  text or as a table. Not part of the normal running pipeline.
- **`extract_city_multipliers.py`** — Reads a German salary report PDF and works out
  how much more (or less) people earn in major cities like Munich or Berlin compared
  to the national average, expressing it as a simple ratio (e.g. Munich pays 1.2x
  the national median).
- **`extract_state_multipliers.py`** — Same idea as above, but for German states
  (Bundesländer) instead of individual cities — useful as a fallback when a job's
  city isn't one of the ones directly covered.
- **`extract_experience_multipliers.py`** — Reads the same report to work out how
  much more experienced workers earn, in bands like "1-2 years" or "11-25 years",
  again as a ratio to the national median.
- **`extract_categorical_multipliers.py`** — Extracts three more pay factors from the
  report: having a university degree or not, having people-management responsibility
  or not, and working at a small vs. large company.

### `2_dbt_transformations/` — turning raw data into one clean, trustworthy number

- **`models/stg_german_jobs.sql`** — The core transformation. Takes the messy,
  inconsistently-worded location field from live job postings (e.g. "München",
  "Munich, Bavaria", "Bayern") and normalizes it, then looks up the right
  city/state pay multiplier and multiplies it by the national baseline salary for
  that job category. If a city isn't recognized directly, it falls back to that
  city's state, then to the national average — so every job always ends up with a
  usable predicted salary instead of a blank.
- **`models/schema.yml`** — Automated data-quality checks (not code you run
  directly) that guarantee, for example, that every job has a title and that the
  predicted salary is never missing. If a future data source breaks these
  assumptions, these checks catch it early instead of silently producing bad
  numbers.
- **`seeds/*.csv`** — The actual multiplier numbers computed in step 1, loaded into
  the database as reference tables (e.g. "Munich = 1.2", "3-5 years experience =
  1.1").
- **`verify_model.py`** — A quick manual sanity-check script a developer runs after
  changes, to eyeball ten example jobs and confirm the location cleanup and salary
  math look right before trusting the results.

### `3_ml_pipeline/` — teaching a model how pay works

**Why a linear model, deliberately, not a "smarter" black box:** every other
option here (gradient boosting, a neural network, etc.) can fit the training
data more tightly, but none of them let you point at a prediction and say
exactly why it's that number. A linear model can: the predicted salary is
always *base amount, plus or minus a fixed euro number per fact about you*,
and every one of those euro numbers is plotted in
`3_ml_pipeline/linear_coefficients.png` by `3_explain_model.py`. That
explainability was a deliberate tradeoff, not an oversight — see below for how
an "interaction term" adds flexibility without giving it up.

- **`1_prepare_data.py`** — Real job postings only tell you the *baseline* salary
  for a role/location, not how a specific person's experience, education,
  leadership experience or target company size would shift that number. This
  script manufactures 10,000 realistic example "job offers" by randomly combining
  those personal factors with the real baselines and the multipliers from step 2,
  plus a touch of random noise (to mimic real-world negotiation and luck) — giving
  the model enough varied examples to learn from. It also pulls in ~27 real,
  publicly reported German data-science salaries (the Kaggle dataset from
  `1_ingestion`, previously collected but never actually used) as ground-truth
  anchors alongside the manufactured examples, adjusted for inflation to
  today's terms, so the model has some real-world data pulling it toward
  reality rather than being built purely from reconstructed report math. It
  also corrects a title-based quirk in that real data: Kaggle labels
  "Principal"/"Staff"-level titles as merely "senior," which was lumping
  ~€150k+ principal salaries in with regular ~€80-95k senior salaries — titles
  like that are now bucketed into the more senior experience tier they
  actually belong to.
- **`2_train_model.py`** — Trains a transparent statistical model (Ridge
  regression, a well-behaved form of linear regression) on those ~10,000
  examples, so it learns roughly how many euros each factor (a given city,
  years of experience, a degree, etc.) is worth. It also builds one
  **interaction feature** — role category combined with experience level
  (e.g. "Data Scientist × 11-25 years") — as its own extra factor, so the
  model can learn that seniority pays off differently in different roles
  instead of assuming every role's experience curve looks the same. This
  stays just as explainable as before: it's one more labeled bar in the same
  euro-impact chart, not a hidden interaction inside a black box. The ~27
  real salaries are weighted more heavily than the manufactured ones during
  training, so a handful of genuine data points meaningfully influence the
  result instead of being statistically drowned out. The trained model is
  saved to disk so it doesn't need retraining every time someone uses the app.
- **`3_explain_model.py`** — Produces a bar chart showing, in plain euro terms,
  which factors push predicted salary up the most and which push it down,
  including the category x experience interaction factor above — useful for
  understanding *why* the model predicts what it does, not just trusting
  it blindly.
- **`salary_predictor.py`** — The bridge between the trained model and the app,
  and the one place the category x experience interaction feature is actually
  built (both training and live predictions call the same function, so they
  can never quietly disagree on what a "feature" means). Loads the saved
  model, makes reasonable guesses at a person's education and leadership
  status from their resume text (which the user can then correct in the
  app), and turns any profile (experience, education, leadership, company
  size, location) into a single predicted salary number the app can display.

### `4_rag_engine/` — matching your resume to real jobs

- **`matching_core.py`** — The shared "brain" used by everything else in this
  folder and by the app. It knows how to: read your resume PDF and pull out
  technical skills and years of experience, read a job posting and figure out
  what skills it requires vs. merely prefers, and score how good a match a resume
  is for a job using three factors — how similar the overall wording is
  (semantic similarity), how many required skills you actually have, and whether
  your experience meets the role's stated requirement.
- **`translation.py`** — Many job postings are in German. This translates them to
  English so the matching logic and the AI coach can work with them, using a free
  local translation model that runs entirely on your computer (falling back to an
  online translator only if that local model isn't available). Every translation
  is cached so the same text is never translated twice.
- **`1_build_vector_db.py`** — A command-line tool (no app needed) that reads your
  resume, compares it against every job posting using an AI technique called
  semantic search (which understands meaning, not just keyword overlap), and
  prints your top 5 best-fitting jobs with a skills-you-have / skills-you're-missing
  breakdown.
- **`2_ollama_gap_analysis.py`** — Same matching as above, but then hands the
  results to a locally-running AI model (via Ollama) acting as a career coach,
  either for one specific job ("how do I close this gap for this job?") or a
  "macro" view across your top 20 matches ("what's the one skill worth learning
  that helps the most across all these jobs?"). Runs as an interactive chat in
  the terminal.

### `5_frontend/` — the actual app you use

- **`app.py`** — The Streamlit web app. Lets you upload a resume PDF, runs the
  full matching pipeline from `4_rag_engine`, and shows you a filterable,
  sortable list of job matches with fit scores, salary comparisons and a
  have/missing skills breakdown. A second tab lets you chat with a local AI
  "Executive Coach" about any specific job or your overall strategy, using
  whichever local Ollama model you pick from a dropdown of what's actually
  installed on your machine.

## Where your data lives

Everything is stored locally in one file: `data/career_strategist.duckdb` (a
lightweight, file-based database — nothing to install or run as a separate
service). Your resume, the job listings, and translation/analysis caches are all
in the `data/` folder on your own disk, and are gitignored — they never leave
your machine, including to this repo.

## License

MIT — see [LICENSE](LICENSE).
