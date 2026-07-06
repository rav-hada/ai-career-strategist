import os
import duckdb
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score

from salary_predictor import CATEGORICAL_FEATURES, add_interaction_feature

# Setze absolute Pfade
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(SCRIPT_DIR, "..", "data", "career_strategist.duckdb")
MODEL_PATH = os.path.join(SCRIPT_DIR, "gehalts_modell_linear.pkl")

# 1_prepare_data.py mixes ~27 real historical German salaries in among 10,000
# synthetic rows. Left at equal weight they'd be statistically invisible to
# Ridge, so real rows count REAL_DATA_WEIGHT times more during fitting --
# tuned so real data contributes roughly a third of total fit influence
# (150 * 27 ≈ 30% of 150*27 + 1*10000) without letting 27 points dominate.
REAL_DATA_WEIGHT = 150

def train_model():
    print("1. Verbinde mit DuckDB und lade Trainingsdaten...")
    conn = duckdb.connect(DB_PATH)
    df = conn.execute("SELECT * FROM ml_training_data").df()
    conn.close()

    y = df['final_salary_eur']
    X = df[['search_category', 'clean_location', 'experience_level', 'education', 'leadership', 'company_size']]
    # Adds the search_category x experience_level interaction column (see
    # add_interaction_feature's docstring in salary_predictor.py) -- this is
    # the ONE place that column gets created for training; predict_salary()
    # calls the same function so inference always matches.
    X = add_interaction_feature(X)
    weights = df['is_real'].map({True: REAL_DATA_WEIGHT, False: 1}) if 'is_real' in df else pd.Series(1, index=df.index)

    X_train, X_test, y_train, y_test, w_train, w_test, is_real_train, is_real_test = train_test_split(
        X, y, weights, df.get('is_real', pd.Series(False, index=df.index)),
        test_size=0.2, random_state=42,
    )

    # Standard one-hot encoding turns every category (including the new
    # interaction column) into its own Yes/No column, so each one gets its
    # own directly-readable coefficient below -- no hidden cross-terms.
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), CATEGORICAL_FEATURES)
        ])

    # Ridge (L2-regularized linear regression), not a black-box model like
    # gradient boosting: every prediction is base salary +/- a fixed euro
    # amount per feature, all of which 3_explain_model.py can plot and a
    # person can sanity-check by hand. The interaction column above adds
    # flexibility (category-specific experience effects) without giving up
    # that transparency -- it's still just one more coefficient. Regularization
    # (alpha) matters more now than before: the interaction column roughly
    # doubles the number of one-hot features, several of which (e.g. a
    # specific category x experience combo with few real rows) are sparse,
    # and Ridge's penalty keeps those from swinging wildly on thin data.
    linear_model = Ridge(alpha=1.0, random_state=42)

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', linear_model)
    ])

    print("2. Starte Modelltraining (Lineare Regression)...")
    pipeline.fit(X_train, y_train, model__sample_weight=w_train)

    print("3. Evaluiere Modellgenauigkeit...")
    predictions = pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print(f"-> Mean Absolute Error (MAE): {mae:.2f} €")
    print(f"-> R-Squared (R2 Score):      {r2:.4f}")

    if is_real_test.sum() > 0:
        real_mae = mean_absolute_error(y_test[is_real_test], predictions[is_real_test.values])
        print(f"-> MAE on real (non-synthetic) test rows: {real_mae:.2f} € ({is_real_test.sum()} rows)")

    joblib.dump(pipeline, MODEL_PATH)
    print(f"-> Modell erfolgreich gespeichert unter: {MODEL_PATH}")

if __name__ == "__main__":
    train_model()