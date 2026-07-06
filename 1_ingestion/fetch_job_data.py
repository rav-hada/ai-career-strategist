import os
import kagglehub
import pandas as pd
import duckdb
import requests
import time
import re
import html
import json

# Setze absolute Pfade
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(SCRIPT_DIR, "..", "data", "career_strategist.duckdb")

def fetch_and_store_kaggle_salaries():
    print("Initiating connection to Kaggle...")
    path = kagglehub.dataset_download("ruchi798/data-science-job-salaries")
    csv_path = os.path.join(path, "ds_salaries.csv")
    
    df = pd.read_csv(csv_path)
    
    conn = duckdb.connect(DB_PATH)
    conn.execute("DROP TABLE IF EXISTS global_salaries")
    conn.execute("CREATE TABLE global_salaries AS SELECT * FROM df")
    print(f"Loaded {len(df)} salary records into memory.")
    print(f"SUCCESS: {len(df)} rows committed to DuckDB at {DB_PATH}")
    conn.close()

# --- HELPER FUNCTIONS FOR ROBUST API PARSING ---

def find_description(obj):
    """
    Recursively search a nested JSON object for anything resembling a job description.
    This protects us if the API changes its key names tomorrow.
    """
    if isinstance(obj, dict):
        for key, value in obj.items():
            k = key.lower()
            if (
                "beschreibung" in k
                or "description" in k
                or "stellenbeschreibung" in k
                or "jobdescription" in k
                or "content" == k
            ) and isinstance(value, str) and len(value) > 150:
                return value
            
            result = find_description(value)
            if result:
                return result

    elif isinstance(obj, list):
        for item in obj:
            result = find_description(item)
            if result:
                return result

    return None

def clean_html(text):
    """Strips out HTML tags and normalizes whitespace."""
    if not text:
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_job_description_from_html(html_text):
    """Extract the job description text from a public job detail HTML page."""
    if not html_text:
        return None

    match = re.search(
        r'<jb-steadetail-beschreibung[^>]*>(.*?)</jb-steadetail-beschreibung>',
        html_text,
        re.DOTALL | re.IGNORECASE,
    )
    if match:
        return clean_html(match.group(1))

    match = re.search(
        r'<section[^>]*id=["\']detail-beschreibung-container["\'][^>]*>(.*?)</section>',
        html_text,
        re.DOTALL | re.IGNORECASE,
    )
    if match:
        return clean_html(match.group(1))

    return None

# -----------------------------------------------

def fetch_bundesagentur_jobs():
    print("\nInitiating connection to Bundesagentur für Arbeit API...")
    
    # We use a Session to persist cookies across requests, making us look much more like a real browser
    session = requests.Session()
    
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "X-API-Key": "jobboerse-jobsuche",
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "de-DE,de;q=0.9,en-US;q=0.8,en;q=0.7",
        "Referer": "https://www.arbeitsagentur.de/",
        "Origin": "https://www.arbeitsagentur.de",
        "Connection": "keep-alive"
    }
    session.headers.update(headers)
    
    # Ping the main page first to grab any CSRF or session cookies assigned by the firewall
    try:
        session.get("https://www.arbeitsagentur.de/jobboerse/")
    except:
        pass
    
    job_titles = ["Data Scientist", "Data Analyst", "Data Engineer", "Machine Learning", "Business Intelligence"]
    all_jobs = []
    
    for title in job_titles:
        print(f"\n  -> Fetching search list for: {title}...")
        url = f"https://rest.arbeitsagentur.de/jobboerse/jobsuche-service/pc/v4/jobs?was={title}&wo=Deutschland&page=1&size=15"
        
        try:
            response = session.get(url)
            response.raise_for_status()
            data = response.json()
            
            jobs_array = data.get('stellenangebote', [])
            print(f"     Found {len(jobs_array)} jobs. Fetching deep descriptions...")
            
            for job in jobs_array:
                hash_id = job.get('hashId') or job.get('refnr') or job.get('id')
                
                full_description = job.get('stellenbeschreibung') or job.get('beschreibung') or ""
                full_description = str(full_description).strip()
                
                job_title_short = job.get('titel', 'N/A')[:30]
                
                if not full_description and hash_id:
                    # We revert to the /jobs/ endpoint because /jobposting/ requires a strict OAuth token
                    detail_url = f"https://rest.arbeitsagentur.de/jobboerse/jobsuche-service/pc/v4/jobs/{hash_id}"
                    
                    try:
                        time.sleep(0.3)
                        detail_res = session.get(detail_url)
                        
                        if detail_res.ok:
                            detail_json = detail_res.json()
                            full_description = find_description(detail_json)
                            
                            if full_description:
                                full_description = clean_html(full_description)
                                print(f"       [+] API Deep fetched: {job_title_short}... ({len(full_description)} chars)")
                        
                        # FALLBACK: Public job detail HTML page
                        if not full_description:
                            html_url = f"https://www.arbeitsagentur.de/jobsuche/jobdetail/{hash_id}"
                            html_headers = headers.copy()
                            html_headers["Accept"] = "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8"
                            
                            html_res = session.get(html_url, headers=html_headers)
                            
                            if html_res.ok:
                                full_description = extract_job_description_from_html(html_res.text)
                                if full_description:
                                    print(f"       [+] Public HTML extracted: {job_title_short}... ({len(full_description)} chars)")
                                else:
                                    print(f"       [-] Public HTML loaded but description not found for: {job_title_short}")
                            else:
                                print(f"       [-] Public HTML request failed for: {job_title_short} (Status: {html_res.status_code})")
                            
                            if not full_description:
                                print(f"       [-] All extraction methods exhausted for: {job_title_short} (API Status: {detail_res.status_code})")

                    except Exception as e:
                        full_description = ""
                        print(f"       [-] Error during deep fetch for {job_title_short}: {e}")
                        
                elif not hash_id:
                    print(f"       [-] No hashId or refnr found to deep fetch: {job_title_short}")
                elif full_description:
                    full_description = clean_html(full_description)
                    print(f"       [+] Search API provided description directly: {job_title_short}... ({len(full_description)} chars)")
                
                if not full_description:
                    full_description = "Keine Beschreibung verfügbar"

                job_url = job.get('externeUrl') or (
                    f"https://www.arbeitsagentur.de/jobsuche/jobdetail/{hash_id}" if hash_id else "N/A"
                )

                all_jobs.append({
                    "search_category": title,
                    "job_title": job.get('titel', 'N/A'),
                    "employer": job.get('arbeitgeber', 'N/A'),
                    "location": job.get('arbeitsort', {}).get('ort', 'N/A'),
                    "published_date": job.get('veroeffentlichungsdatum', 'N/A'),
                    "job_url": job_url,
                    "stellenbeschreibung": full_description
                })
        except Exception as e:
            print(f"Error fetching {title}: {e}")
            
    if all_jobs:
        df = pd.DataFrame(all_jobs)
        conn = duckdb.connect(DB_PATH)
        conn.execute("DROP TABLE IF EXISTS german_live_jobs")
        conn.execute("CREATE TABLE german_live_jobs AS SELECT * FROM df")
        print(f"\nSuccessfully aggregated {len(df)} total job postings with full descriptions.")
        print(f"SUCCESS: {len(df)} broader German job records committed to DuckDB at {DB_PATH}")
        
        # --- VERIFICATION PRINT ---
        print("\n" + "="*70)
        print(" 🔍 DATA VERIFICATION: CHECKING DEEP FETCH ")
        print("="*70)
        verify_query = """
            SELECT job_title, stellenbeschreibung 
            FROM german_live_jobs 
            WHERE stellenbeschreibung != 'Keine Beschreibung verfügbar' 
            LIMIT 2
        """
        verify_df = conn.execute(verify_query).df()
        
        if not verify_df.empty:
            for idx, row in verify_df.iterrows():
                print(f"JOB {idx+1}: {row['job_title']}")
                print(f"DESCRIPTION PREVIEW:\n{row['stellenbeschreibung'][:250]}...\n")
        else:
            print("WARNING: Still no deep descriptions found! Check for debug_*.json files in 1_ingestion/")
        print("="*70 + "\n")
        
        conn.close()

if __name__ == "__main__":
    fetch_and_store_kaggle_salaries()
    fetch_bundesagentur_jobs()