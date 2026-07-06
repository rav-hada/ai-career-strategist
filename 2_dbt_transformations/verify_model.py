import duckdb
import pandas as pd

# Connect to our local database
DB_PATH = "../data/career_strategist.duckdb"
conn = duckdb.connect(DB_PATH)

print("Querying the transformed stg_german_jobs model...\n")

# We want to see how the raw data was cleaned and mathematically enriched
query = """
    SELECT 
        job_title, 
        raw_location, 
        clean_location, 
        national_base_salary,
        geographic_multiplier,
        predicted_base_salary_eur
    FROM stg_german_jobs 
    WHERE clean_location != 'N/A'
    LIMIT 10
"""

# Fetch the results as a Pandas DataFrame for clean printing
df_results = conn.execute(query).df()

# Print the results
print(df_results.to_string(index=False))

conn.close()