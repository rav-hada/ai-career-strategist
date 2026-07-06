import os
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# Set paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "gehalts_modell_linear.pkl")

def explain_model():
    print("1. Lade das trainierte Lineare Modell...")
    
    # Load our trained Pipeline
    pipeline = joblib.load(MODEL_PATH)
    preprocessor = pipeline.named_steps['preprocessor']
    model = pipeline.named_steps['model']

    print("2. Extrahiere die Gehalts-Gewichte (Koeffizienten)...")
    # LESEHILFE: Bereinige die Namen, damit das Diagramm leicht verständlich ist
    raw_names = preprocessor.get_feature_names_out()
    clean_names = []
    for name in raw_names:
        clean = name.replace('cat__', '')
        clean = clean.replace('clean_location_', 'Standort: ')
        clean = clean.replace('search_category_', 'Kategorie: ')
        clean = clean.replace('experience_level_', 'Erfahrung: ')
        clean = clean.replace('education_', 'Bildung: ')
        clean = clean.replace('leadership_', 'Führung: ')
        clean = clean.replace('company_size_', 'Unternehmen: ')
        # The category x experience interaction column (see
        # add_interaction_feature in salary_predictor.py) -- its coefficient
        # is the EXTRA adjustment for that specific combination, on top of
        # the plain "Kategorie:" and "Erfahrung:" bars already in this chart.
        clean = clean.replace('category_experience_', 'Kombination: ')
        clean_names.append(clean)

    # Extract exactly how many Euros each feature is worth!
    coefficients = model.coef_

    # Create a clean Pandas DataFrame mapping the name to the Euro impact
    df_importance = pd.DataFrame({
        'Eigenschaft': clean_names,
        'Gehalts_Einfluss_EUR': coefficients
    })

    # Sort it by impact
    df_importance = df_importance.sort_values(by='Gehalts_Einfluss_EUR', ascending=True)

    # --- THE VISUALIZATION FIX ---
    # To prevent the Y-Axis from turning into an unreadable barcode of cities, 
    # we filter the data to only plot the Top 15 positive and Top 15 negative drivers.
    top_negative = df_importance.head(15)
    top_positive = df_importance.tail(15)
    
    # Combine them and drop any potential duplicates
    df_filtered = pd.concat([top_negative, top_positive]).drop_duplicates().sort_values(by='Gehalts_Einfluss_EUR')

    print("3. Generiere ein simples, transparentes Balkendiagramm (Top 30 Faktoren)...")
    plt.figure(figsize=(12, 10))

    # Color positive values green, negative values red
    colors = ['#ff9999' if x < 0 else '#99ff99' for x in df_filtered['Gehalts_Einfluss_EUR']]

    # Plot a standard horizontal bar chart using the FILTERED data
    plt.barh(df_filtered['Eigenschaft'], df_filtered['Gehalts_Einfluss_EUR'], color=colors)

    # Add a center line for 0 Euros
    plt.axvline(x=0, color='grey', linestyle='--', linewidth=1)
    
    # Add labels
    plt.xlabel('Einfluss auf das Basisgehalt (in €)', fontsize=12)
    plt.title('Die Top 30 Gehalts-Treiber in Deutschland (Lineare Regression)', fontsize=14)
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    
    # --- NEW FIX: DISABLE SCIENTIFIC NOTATION ---
    # This prevents the X-axis from turning numbers like 15000 into 1.5e4
    plt.ticklabel_format(style='plain', axis='x')

    # This specifically forces Matplotlib to give the Y-Axis text enough room to breathe
    plt.tight_layout()

    # Save and show
    plot_path = os.path.join(SCRIPT_DIR, "linear_coefficients.png")
    plt.savefig(plot_path, bbox_inches='tight', dpi=300)
    print(f"-> Diagramm erfolgreich gespeichert unter: {plot_path}")
    
    plt.show()

if __name__ == "__main__":
    explain_model()