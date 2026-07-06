import pdfplumber
import os

# Make the path absolute based on where THIS script is located
# This perfectly resolves to ai_career_strategist/data/Stepstone_Gehaltsreport_2026.pdf
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_PATH = os.path.join(SCRIPT_DIR, "..", "data", "Stepstone_Gehaltsreport_2026.pdf")

TARGET_PAGES = [42, 43] 

def test_pdf_extraction():
    print(f"Attempting to open absolute path:\n{PDF_PATH}\n")
    
    if not os.path.exists(PDF_PATH):
        print("Error: PDF still not found. Please double-check that the file is named EXACTLY 'Stepstone_Gehaltsreport_2026.pdf' and is inside the 'data' folder.")
        return

    with pdfplumber.open(PDF_PATH) as pdf:
        for page_num in TARGET_PAGES:
            print(f"\n{'='*20} SCANNING PAGE {page_num} {'='*20}")
            page = pdf.pages[page_num - 1]
            
            # 1. Try extracting raw text
            raw_text = page.extract_text()
            print("\n--- RAW TEXT EXTRACTED ---")
            if raw_text:
                print(raw_text[:800] + "\n\n[...TEXT TRUNCATED FOR DISPLAY...]") 
            else:
                print("No text found. The page might be an image.")
            
            # 2. Try extracting strict tables
            tables = page.extract_tables()
            print(f"\n--- TABLES EXTRACTED: Found {len(tables)} strict table(s) ---")
            
            if tables:
                for i, row in enumerate(tables[0][:5]): 
                    print(f"Row {i}: {row}")

if __name__ == "__main__":
    test_pdf_extraction()