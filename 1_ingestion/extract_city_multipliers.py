import pdfplumber
import os
import re

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_PATH = os.path.join(SCRIPT_DIR, "..", "data", "Stepstone_Gehaltsreport_2026.pdf")

def berechne_stadt_multiplikatoren():
    print("Lese PDF-Datei (Seiten 7-10) für Städte-Daten (Proxy-Multiplikatoren)...\n")
    
    staedte_suche = [
        "München", "Stuttgart", "Frankfurt", "Hamburg", "Köln", 
        "Düsseldorf", "Berlin", "Bremen", "Hannover", "Nürnberg", 
        "Leipzig", "Dresden", "Bonn", "Münster", "Karlsruhe", 
        "Wiesbaden", "Mainz", "Kiel", "Erfurt", "Magdeburg", "Schwerin", "Potsdam", "Saarbrücken",
        "Essen", "Dortmund", "Bochum", "Wuppertal", "Bielefeld" # Zusätzliche große Städte
    ]
    
    allgemeines_basis_gehalt = None
    stadt_gehaelter = {}

    with pdfplumber.open(PDF_PATH) as pdf:
        # 1. Basisgehalt von Seite 4 holen
        page_4_text = pdf.pages[3].extract_text()
        if page_4_text:
            base_match = re.search(r'([\d\.]+)\s*€[\s\n]*Bruttomediangehalt', page_4_text)
            if base_match:
                allgemeines_basis_gehalt = float(base_match.group(1).replace('.', ''))
                print(f"-> Allgemeines Nationales Median-Gehalt gefunden: {allgemeines_basis_gehalt} € (auf Seite 4)\n")

        # 2. Seiten 7 bis 10 mit layout=True durchsuchen, um Spalten zu erhalten
        for page_num in range(7, 11): 
            # layout=True behält die visuellen Leerzeichen bei!
            text = pdf.pages[page_num - 1].extract_text(layout=True)
            if not text:
                continue
                
            lines = text.split('\n')
            for i, line in enumerate(lines):
                # Prüfen, ob eine der gesuchten Städte in dieser Zeile steht
                gefundene_staedte_in_zeile = [stadt for stadt in staedte_suche if stadt in line]
                
                if gefundene_staedte_in_zeile:
                    # Sortiere die Städte danach, wo sie in der Zeile auftauchen (links nach rechts)
                    gefundene_staedte_in_zeile = sorted(gefundene_staedte_in_zeile, key=lambda x: line.find(x))
                    
                    # Suche in der aktuellen und den nächsten 2 Zeilen nach Gehältern
                    such_zeilen = line + " " + (lines[i+1] if i+1 < len(lines) else "") + " " + (lines[i+2] if i+2 < len(lines) else "")
                    gehaelter = re.findall(r'([\d\.]+)\s*€', such_zeilen)
                    
                    # Städte und Gehälter verknüpfen
                    for idx, stadt in enumerate(gefundene_staedte_in_zeile):
                        if idx < len(gehaelter) and stadt not in stadt_gehaelter:
                            gehalt_wert = float(gehaelter[idx].replace('.', ''))
                            # Plausibilitätsprüfung
                            if 30000 <= gehalt_wert <= 80000:
                                stadt_gehaelter[stadt] = gehalt_wert

    if not allgemeines_basis_gehalt:
        allgemeines_basis_gehalt = 53900.0 # Harter Fallback auf unseren verifizierten Wert

    print(f"{'Stadt (Proxy)':<25} | {'Median (€)':<12} | {'Multiplikator'}")
    print("-" * 55)
    
    sortierte_staedte = sorted(stadt_gehaelter.items(), key=lambda x: x[1], reverse=True)
    
    for stadt, gehalt in sortierte_staedte:
        multiplikator = round(gehalt / allgemeines_basis_gehalt, 3)
        print(f"{stadt:<25} | {gehalt:<12} | {multiplikator}")

if __name__ == "__main__":
    berechne_stadt_multiplikatoren()