"""Benchmark core: the report's own formula vs the repo's model, on real data.

Everything here regenerates from COMMITTED files only:
- the multiplier seeds in 2_dbt_transformations/seeds/ (extracted from the
  Stepstone Gehaltsreport by 1_ingestion), and
- analysis/data/real_salary_anchors.csv (the 27 real, self-reported German
  salaries from the Kaggle dataset, mapped exactly like the pipeline does).

Two honest facts shape this benchmark:
1. The pipeline's synthetic training rows are MANUFACTURED from the
   comparator formula (baseline x multipliers + noise), so any in-sample or
   synthetic-test accuracy for the model is circular. The only real check is
   the anchors.
2. The anchors carry no city (Kaggle is country-level), and their national
   location ("N/A") never occurs in the synthetic rows - so no model
   city-vs-national contrast is identifiable from real data: such a
   contrast mixes the synthetic city coefficient with a real-data offset in
   the national level. The contrast list below carries no location row; the
   benchmark commits the anchor-scaling evidence and makes no model claim
   about cities.

The model variant mirrors production faithfully: same features, same one-hot
+ Ridge(alpha=1.0) design, same real-data weight (150), same interaction
column. The one documented divergence: production synthesizes training rows
from the live-posting location distribution (ephemeral), this benchmark from
the committed city seeds (uniform) - the pipeline could not reproduce
byte-identically otherwise.
"""
import os

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS_DIR = os.path.join(REPO, "2_dbt_transformations", "seeds")
ANCHORS_CSV = os.path.join(REPO, "analysis", "data", "real_salary_anchors.csv")

SEED = 42
N_SYNTHETIC = 10000
NOISE_SD = 4500.0          # same as 1_prepare_data.py
REAL_WEIGHT = 150          # same as 2_train_model.py
RIDGE_ALPHA = 1.0          # same as 2_train_model.py
CURRENT_YEAR = 2026        # same as 1_prepare_data.py
GROWTH = 0.035             # same as 1_prepare_data.py (assumption, labelled)

EDU_PROBS = [0.7, 0.3]     # same as 1_prepare_data.py
LEAD_PROBS = [0.2, 0.8]    # same as 1_prepare_data.py

FEATURES = ["search_category", "clean_location", "experience_level",
            "education", "leadership", "company_size"]
INTERACTION = "category_experience"

# 1_prepare_data.py's Kaggle experience mapping (duplicated here so the
# analysis runs without the ingestion stack; a test asserts the two stay
# identical whenever the pipeline module is importable).
KAGGLE_EXPERIENCE_MAP = {"EN": "1 - 2 Jahre", "MI": "3 - 5 Jahre",
                         "SE": "6 - 10 Jahre", "EX": "11 - 25 Jahre"}
SENIOR_IC_KEYWORDS = ("principal", "staff")
LEADERSHIP_KEYWORDS = ("director", "head", "lead", "principal", "manager", "chief")

EXPERIENCE_ORDER = ["< 1 Jahr", "1 - 2 Jahre", "3 - 5 Jahre",
                    "6 - 10 Jahre", "11 - 25 Jahre", "> 25 Jahre"]


def load_seeds():
    return {
        "baselines": pd.read_csv(os.path.join(SEEDS_DIR, "german_salary_baselines.csv")),
        "experience": pd.read_csv(os.path.join(SEEDS_DIR, "experience_multipliers.csv")),
        "categorical": pd.read_csv(os.path.join(SEEDS_DIR, "categorical_multipliers.csv")),
        "cities": pd.read_csv(os.path.join(SEEDS_DIR, "city_multipliers.csv")),
    }


def multiplier_maps(seeds):
    cat = seeds["categorical"]
    return {
        "base": dict(zip(seeds["baselines"]["search_category"],
                         seeds["baselines"]["median_base_salary_eur"])),
        "exp": dict(zip(seeds["experience"]["erfahrungsstufe"],
                        seeds["experience"]["multiplikator"])),
        "edu": dict(zip(cat.loc[cat["kategorie"] == "Bildung", "auspraegung"],
                        cat.loc[cat["kategorie"] == "Bildung", "multiplikator"])),
        "lead": dict(zip(cat.loc[cat["kategorie"] == "Führung", "auspraegung"],
                         cat.loc[cat["kategorie"] == "Führung", "multiplikator"])),
        "size": dict(zip(cat.loc[cat["kategorie"] == "Unternehmen", "auspraegung"],
                         cat.loc[cat["kategorie"] == "Unternehmen", "multiplikator"])),
        "city": dict(zip(seeds["cities"]["stadt"], seeds["cities"]["multiplikator"])),
    }


def load_anchors():
    # keep_default_na=False: the anchors' clean_location is the literal
    # string "N/A" (national, no city) - pandas would otherwise turn it into
    # a missing value and break the one-hot encoder.
    return pd.read_csv(ANCHORS_CSV, keep_default_na=False)


def experience_bucket_no_override(row):
    """Experience bucket WITHOUT the Principal/Staff override (the ablation)."""
    return KAGGLE_EXPERIENCE_MAP.get(row["experience_code_raw"])


def has_leadership_keyword(title):
    t = " %s " % str(title).lower()
    return any(kw in t for kw in LEADERSHIP_KEYWORDS)


def formula_salary(row, maps, geo=1.0, use_override=True):
    """The salary report's own math: baseline x geo x exp x edu x lead x size."""
    if use_override:
        bucket = row["experience_level"]
    else:
        bucket = experience_bucket_no_override(row)
    base = maps["base"][row["search_category"]]
    return (base * geo * maps["exp"][bucket] * maps["edu"][row["education"]]
            * maps["lead"][row["leadership"]] * maps["size"][row["company_size"]])


def floor_salary(row, maps):
    """The floor: the category's national median baseline, nothing else."""
    return maps["base"][row["search_category"]]


def synthesize(n, seed, maps):
    """Seed-reconstructed synthetic training rows (formula + noise), mirroring
    1_prepare_data.py's probabilities. Documented divergence from production:
    categories and cities draw uniformly from the committed seeds instead of
    the live-posting distribution."""
    rng = np.random.default_rng(seed)
    categories = sorted(maps["base"].keys())
    cities = sorted(maps["city"].keys())
    df = pd.DataFrame({
        "search_category": rng.choice(categories, size=n),
        "clean_location": rng.choice(cities, size=n),
        "experience_level": rng.choice(EXPERIENCE_ORDER, size=n),
        "education": rng.choice(["Mit Hochschulabschluss", "Ohne Hochschulabschluss"],
                                size=n, p=EDU_PROBS),
        "leadership": rng.choice(["Mit Personalverantwortung", "Ohne Personalverantwortung"],
                                 size=n, p=LEAD_PROBS),
        "company_size": rng.choice(sorted(maps["size"].keys()), size=n),
    })
    geo = df["clean_location"].map(maps["city"]).astype(float)
    target = (
        df["search_category"].map(maps["base"]).astype(float) * geo
        * df["experience_level"].map(maps["exp"]).astype(float)
        * df["education"].map(maps["edu"]).astype(float)
        * df["leadership"].map(maps["lead"]).astype(float)
        * df["company_size"].map(maps["size"]).astype(float)
        + rng.normal(0.0, NOISE_SD, size=n)
    )
    df["final_salary_eur"] = target.round(2)
    return df


def add_interaction(df):
    """Mirror of salary_predictor.add_interaction_feature (same separator)."""
    df = df.copy()
    df[INTERACTION] = df["search_category"] + " × " + df["experience_level"]
    return df


def _feature_columns(use_interaction):
    return FEATURES + [INTERACTION] if use_interaction else FEATURES


def train_model(synthetic, anchors, use_interaction=True):
    """Production-faithful Ridge: one-hot + Ridge(1.0), real rows weighted."""
    X = pd.concat([synthetic[FEATURES], anchors[FEATURES]], ignore_index=True)
    if use_interaction:
        X = add_interaction(X)
    y = pd.concat([synthetic["final_salary_eur"], anchors["salary_eur_2026"]],
                  ignore_index=True)
    weights = np.concatenate([np.ones(len(synthetic)),
                              np.full(len(anchors), REAL_WEIGHT)])
    preprocessor = ColumnTransformer(transformers=[
        ("cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
         _feature_columns(use_interaction))])
    pipeline = Pipeline(steps=[("preprocessor", preprocessor),
                               ("model", Ridge(alpha=RIDGE_ALPHA, random_state=SEED))])
    pipeline.fit(X, y, model__sample_weight=weights)
    return pipeline


def predict_one(model, row, use_interaction=True):
    X = pd.DataFrame([row])[FEATURES]
    if use_interaction:
        X = add_interaction(X)
    return float(model.predict(X)[0])


def loo_predictions(anchors, synthetic, variant, maps):
    """Leave-one-out predictions on the anchors for one variant.

    floor / formula / formula_no_override are closed-form. The two model
    variants retrain per fold WITHOUT the held-out anchor, so the held-out
    real salary never influences its own prediction.
    """
    n = len(anchors)
    if variant == "floor":
        return np.array([floor_salary(anchors.iloc[i], maps) for i in range(n)])
    if variant == "formula":
        return np.array([formula_salary(anchors.iloc[i], maps) for i in range(n)])
    if variant == "formula_no_override":
        return np.array([formula_salary(anchors.iloc[i], maps, use_override=False)
                         for i in range(n)])
    use_interaction = variant == "model_interaction"
    preds = []
    for i in range(n):
        model = train_model(synthetic, anchors.drop(anchors.index[i]), use_interaction)
        preds.append(predict_one(model, anchors.iloc[i], use_interaction))
    return np.array(preds)


def loo_predictions_grouped(anchors, synthetic, variant, maps, groups):
    """Leave-one-out predictions with exact-duplicate groups held out
    TOGETHER: every group member is predicted by a model that saw no member
    of its group, so the 'never saw it' claim holds for an anchor's full
    twin set. Non-grouped rows keep their standard LOO predictions.
    Closed-form variants never read other rows and pass through."""
    preds = np.array(loo_predictions(anchors, synthetic, variant, maps),
                     dtype=float)
    if variant not in ("model_additive", "model_interaction"):
        return preds
    use_interaction = variant == "model_interaction"
    for group in groups:
        model = train_model(synthetic,
                            anchors.drop(anchors.index[group]),
                            use_interaction)
        for i in group:
            preds[i] = predict_one(model, anchors.iloc[i], use_interaction)
    return preds


def scaled_maps(maps, factor):
    """The comparator world with every role baseline scaled by `factor` -
    the sensitivity probe for the baselines being unsourced repo seeds."""
    out = dict(maps)
    out["base"] = {k: v * factor for k, v in maps["base"].items()}
    return out


def full_time_mask(anchors):
    """True for full-time anchors (raw Kaggle employment_type; the Stepstone
    report prices full-time roles only, so the benchmark flags rather than
    guesses part-time rows from their salary size)."""
    return anchors["employment_type"] == "FT"


def exact_duplicate_groups(anchors):
    """Row-index lists of EXACT duplicate anchors - the same salary on an
    otherwise identical profile (every raw and mapped column equal). Standard
    leave-one-out lets each twin's model see the other twin's salary, so the
    benchmark also scores these groups held out together."""
    cols = list(anchors.columns)
    dup = anchors.duplicated(subset=cols, keep=False)
    groups = []
    for _, g in anchors[dup].groupby(cols, sort=False):
        groups.append(list(g.index))
    return groups


def metrics(actual, pred):
    err = np.asarray(pred) - np.asarray(actual)
    return {
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "median_ae": float(np.median(np.abs(err))),
    }


def paired(err_a, err_b):
    """a minus b: mean difference of absolute errors, SE, wins/losses."""
    diff = np.asarray(err_a) - np.asarray(err_b)
    return {
        "mean_diff": float(diff.mean()),
        "se": float(diff.std(ddof=1) / np.sqrt(len(diff))),
        "wins": int((diff < 0).sum()),   # a closer than b
        "losses": int((diff > 0).sum()),
    }


BASE_PROFILE = {
    "search_category": "Data Scientist",
    "clean_location": "N/A",
    "experience_level": "3 - 5 Jahre",
    "education": "Mit Hochschulabschluss",
    "leadership": "Ohne Personalverantwortung",
    "company_size": "51-500 Mitarbeitende",
}


def profile_with(**overrides):
    row = dict(BASE_PROFILE)
    row.update(overrides)
    return row


def factor_contrasts(model, maps, use_interaction=True):
    """What each factor is worth in EUR, as model prediction contrasts on a
    fixed profile - plus the comparator formula's own implied deltas.

    Deliberately NO location contrast: "N/A" (national) occurs only in the
    27 real anchors, never in the synthetic rows, so a city-vs-national
    model contrast is not identifiable from real data - it mixes the
    synthetic city coefficient with a real-data offset in the national
    level (run_analysis commits the anchor-scaling evidence: such a
    contrast swings with the anchors' level, not with the city). Cities
    stay comparator math only.
    """
    contrasts = [
        ("Experience: 1-2 vs 3-5 years", {"experience_level": "1 - 2 Jahre"}),
        ("Experience: 6-10 vs 3-5 years", {"experience_level": "6 - 10 Jahre"}),
        ("Experience: 11-25 vs 3-5 years", {"experience_level": "11 - 25 Jahre"}),
        ("No degree vs degree", {"education": "Ohne Hochschulabschluss"}),
        ("Leadership vs none", {"leadership": "Mit Personalverantwortung"}),
        ("Company 1-50 vs 51-500", {"company_size": "1-50 Mitarbeitende"}),
        ("Company >5,000 vs 51-500", {"company_size": ">5.000 Mitarbeitende"}),
        ("Category: ML vs Data Scientist", {"search_category": "Machine Learning"}),
    ]
    base_pred = predict_one(model, BASE_PROFILE, use_interaction)
    base_formula = formula_salary(BASE_PROFILE, maps)
    rows = []
    for label, overrides in contrasts:
        row = profile_with(**overrides)
        model_delta = predict_one(model, row, use_interaction) - base_pred
        formula_delta = formula_salary(row, maps) - base_formula
        rows.append({"factor": label,
                     "model_eur": float(model_delta),
                     "formula_eur": float(formula_delta)})
    return rows
