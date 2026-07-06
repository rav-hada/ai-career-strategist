import pdfplumber
import os
import re

# Definiere den absoluten Pfad zur PDF-Datei
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_PATH = os.path.join(SCRIPT_DIR, "..", "data", "Stepstone_Gehaltsreport_2026.pdf")

def berechne_bundesland_multiplikatoren():
    print("Lese PDF-Datei (Seite 42)...")
    
    with pdfplumber.open(PDF_PATH) as pdf:
        page = pdf.pages[41] # Index 41 entspricht Seite 42
        text = page.extract_text()

    # 1. Nationales IT-Median-Gehalt finden (Basis für unsere Berechnung)
    # Sucht per Regex nach "66.750 €\nBruttomediangehalt"
    base_match = re.search(r'([\d\.]+)\s*€\nBruttomediangehalt', text)
    if not base_match:
        print("Fehler: Nationales Basisgehalt nicht gefunden.")
        return

    # Umwandlung des Strings (z.B. "66.750") in eine Dezimalzahl (66750.0)
    base_salary = float(base_match.group(1).replace('.', ''))
    print(f"\nNationales IT-Median-Gehalt gefunden: {base_salary} €\n")

    # 2. Bundesländer und Gehälter entwirren
    lines = text.split('\n')
    
    # Alle 16 offiziellen deutschen Bundesländer als Referenz
    bundeslaender = [
        "Baden-Württemberg", "Bayern", "Berlin", "Brandenburg", "Bremen", 
        "Hamburg", "Hessen", "Mecklenburg-Vorpommern", "Niedersachsen", 
        "Nordrhein-Westfalen", "Rheinland-Pfalz", "Saarland", "Sachsen", 
        "Sachsen-Anhalt", "Schleswig-Holstein", "Thüringen"
    ]

    print(f"{'Bundesland':<25} | {'Median (€)':<12} | {'Multiplikator'}")
    print("-" * 55)

    for i, line in enumerate(lines):
        # Prüfen, ob die aktuelle Zeile Bundesländer enthält
        if any(bl in line for bl in bundeslaender):
            # Die nächste Zeile enthält die zugehörigen Gehälter
            gehalts_zeile = lines[i+1]
            
            # Alle Euro-Beträge in der Zeile finden (z.B. '62.500', '57.500')
            gehaelter = re.findall(r'([\d\.]+)\s*€', gehalts_zeile)
            
            # Findet die Bundesländer in der Zeile und sortiert sie nach ihrer Position (links nach rechts)
            gefundene_orte = sorted([bl for bl in bundeslaender if bl in line], key=lambda x: line.find(x))
            
            # Bundesländer und Gehälter verknüpfen (Zippen)
            for ort, gehalt_str in zip(gefundene_orte, gehaelter):
                gehalt = float(gehalt_str.replace('.', ''))
                
                # Multiplikator berechnen: Regionales Gehalt / Nationales Gehalt
                multiplikator = round(gehalt / base_salary, 3)
                
                print(f"{ort:<25} | {gehalt:<12} | {multiplikator}")

if __name__ == "__main__":
    berechne_bundesland_multiplikatoren()