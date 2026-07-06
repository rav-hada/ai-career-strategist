import pdfplumber
import os
import re

# Definiere den absoluten Pfad zur PDF-Datei
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_PATH = os.path.join(SCRIPT_DIR, "..", "data", "Stepstone_Gehaltsreport_2026.pdf")

def berechne_kategorische_multiplikatoren():
    print("Lese PDF-Datei (Seite 43) für kategorische Daten...\n")
    
    # Das nationale IT-Median-Gehalt aus Seite 42 als Basis
    base_salary = 66750.0
    
    with pdfplumber.open(PDF_PATH) as pdf:
        page = pdf.pages[42] # Index 42 entspricht Seite 43
        text = page.extract_text()
        
    lines = text.split('\n')
    
    print(f"{'Kategorie':<30} | {'Median (€)':<12} | {'Multiplikator'}")
    print("-" * 65)
    
    for i, line in enumerate(lines):
        # 1. Bildungshintergrund (Hochschulabschluss)
        if line.strip() == "Bildungshintergrund":
            gehalts_zeile = lines[i+1]
            gehaelter = re.findall(r'([\d\.]+)\s*€', gehalts_zeile)
            if len(gehaelter) >= 2:
                m_hoch = float(gehaelter[0].replace('.', ''))
                o_hoch = float(gehaelter[1].replace('.', ''))
                print(f"{'Mit Hochschulabschluss':<30} | {m_hoch:<12} | {round(m_hoch/base_salary, 3)}")
                print(f"{'Ohne Hochschulabschluss':<30} | {o_hoch:<12} | {round(o_hoch/base_salary, 3)}")
                print("-" * 65)

        # 2. Personalverantwortung (Leadership)
        elif line.strip() == "Personalverantwortung":
            gehalts_zeile = lines[i+1]
            gehaelter = re.findall(r'([\d\.]+)\s*€', gehalts_zeile)
            if len(gehaelter) >= 2:
                m_pers = float(gehaelter[0].replace('.', ''))
                o_pers = float(gehaelter[1].replace('.', ''))
                print(f"{'Mit Personalverantwortung':<30} | {m_pers:<12} | {round(m_pers/base_salary, 3)}")
                print(f"{'Ohne Personalverantwortung':<30} | {o_pers:<12} | {round(o_pers/base_salary, 3)}")
                print("-" * 65)
                
        # 3. Unternehmensgröße (Startups / KMUs)
        elif "1-50 Mitarbeitende" in line:
            gehalts_zeile = lines[i+1]
            gehaelter = re.findall(r'([\d\.]+)\s*€', gehalts_zeile)
            if len(gehaelter) >= 2:
                g_1_50 = float(gehaelter[0].replace('.', ''))
                g_51_500 = float(gehaelter[1].replace('.', ''))
                print(f"{'1-50 Mitarbeitende':<30} | {g_1_50:<12} | {round(g_1_50/base_salary, 3)}")
                print(f"{'51-500 Mitarbeitende':<30} | {g_51_500:<12} | {round(g_51_500/base_salary, 3)}")

        # 4. Unternehmensgröße (Konzern / Enterprise)
        elif "501-5.000 Mitarbeitende" in line:
            gehalts_zeile = lines[i+1]
            gehaelter = re.findall(r'([\d\.]+)\s*€', gehalts_zeile)
            if len(gehaelter) >= 2:
                g_501 = float(gehaelter[0].replace('.', ''))
                g_5000 = float(gehaelter[1].replace('.', ''))
                print(f"{'501-5.000 Mitarbeitende':<30} | {g_501:<12} | {round(g_501/base_salary, 3)}")
                print(f"{'>5.000 Mitarbeitende':<30} | {g_5000:<12} | {round(g_5000/base_salary, 3)}")
                print("-" * 65)

if __name__ == "__main__":
    berechne_kategorische_multiplikatoren()