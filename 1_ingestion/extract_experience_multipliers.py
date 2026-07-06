import pdfplumber
import os
import re

# Definiere den absoluten Pfad zur PDF-Datei
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_PATH = os.path.join(SCRIPT_DIR, "..", "data", "Stepstone_Gehaltsreport_2026.pdf")

def berechne_erfahrungs_multiplikatoren():
    print("Lese PDF-Datei (Seite 42) für Berufserfahrung...")
    
    with pdfplumber.open(PDF_PATH) as pdf:
        page = pdf.pages[41]
        text = page.extract_text()

    # 1. Nationales IT-Median-Gehalt finden
    base_match = re.search(r'([\d\.]+)\s*€\nBruttomediangehalt', text)
    if not base_match:
        print("Fehler: Nationales Basisgehalt nicht gefunden.")
        return
    base_salary = float(base_match.group(1).replace('.', ''))
    
    # 2. Die Standard-Erfahrungsstufen aus dem Report
    erfahrungs_stufen = [
        "< 1 Jahr", 
        "1 - 2 Jahre", 
        "3 - 5 Jahre", 
        "6 - 10 Jahre", 
        "11 - 25 Jahre", 
        "> 25 Jahre"
    ]
    
    lines = text.split('\n')
    
    print(f"\n{'Berufserfahrung':<15} | {'Median (€)':<12} | {'Multiplikator'}")
    print("-" * 50)
    
    for i, line in enumerate(lines):
        # Wir suchen das Schlüsselwort "Berufserfahrung"
        if "Berufserfahrung" in line:
            # Die nächste Zeile enthält die zugehörigen Gehälter
            gehalts_zeile = lines[i+1]
            gehaelter = re.findall(r'([\d\.]+)\s*€', gehalts_zeile)
            
            # Überprüfen, ob wir genau 6 Gehälter für die 6 Stufen gefunden haben
            if len(gehaelter) == len(erfahrungs_stufen):
                for stufe, gehalt_str in zip(erfahrungs_stufen, gehaelter):
                    gehalt = float(gehalt_str.replace('.', ''))
                    multiplikator = round(gehalt / base_salary, 3)
                    print(f"{stufe:<15} | {gehalt:<12} | {multiplikator}")
            else:
                print("Warnung: Anzahl der Gehälter stimmt nicht mit den Erfahrungsstufen überein.")
            break

if __name__ == "__main__":
    berechne_erfahrungs_multiplikatoren()