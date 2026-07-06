-- CTE 1: Grab the raw live jobs ingested by our Python API script
WITH raw_jobs AS (
    SELECT * FROM german_live_jobs 
),

-- CTE 2: Reference our official BA baseline salaries
baselines AS (
    SELECT * FROM {{ ref('german_salary_baselines') }}
),

-- CTE 3 & 4: Reference our geographic multipliers
cities AS (
    SELECT stadt AS region_name, multiplikator FROM {{ ref('city_multipliers') }}
),

states AS (
    SELECT bundesland AS region_name, multiplikator FROM {{ ref('state_multipliers') }}
),

-- CTE 5: Our new mapping dictionary to catch missing cities
city_state_map AS (
    SELECT city, state FROM {{ ref('city_to_state_mapping') }}
),

-- THE TRANSFORMATION LAYER: Cleaning the messy API data
cleaned_jobs AS (
    SELECT
        search_category,
        job_title,
        employer,
        location AS raw_location,
        
        -- STRING NORMALIZATION
        CASE
            WHEN location ILIKE '%Munich%' OR location ILIKE '%München%' THEN 'München'
            WHEN location ILIKE '%Berlin%' THEN 'Berlin'
            WHEN location ILIKE '%Hamburg%' THEN 'Hamburg'
            WHEN location ILIKE '%Frankfurt%' THEN 'Frankfurt'
            WHEN location ILIKE '%Cologne%' OR location ILIKE '%Köln%' THEN 'Köln'
            WHEN location ILIKE '%Bavaria%' OR location ILIKE '%Bayern%' THEN 'Bayern'
            ELSE trim(split_part(location, ',', 1)) 
        END AS clean_location,
        
        published_date
    FROM raw_jobs
)

-- THE ENRICHMENT LAYER: Applying the fallback logic
SELECT
    c.search_category,
    c.job_title,
    c.employer,
    c.raw_location,
    c.clean_location,
    
    b.median_base_salary_eur AS national_base_salary,
    
    -- INTELLIGENT FALLBACK LOGIC:
    -- 1. Exact city multiplier (e.g., München = 1.201)
    -- 2. Direct state multiplier (e.g., location was literally "Bayern" = 1.041)
    -- 3. Mapped state multiplier (e.g., location is "Ingolstadt" -> mapped to Bayern = 1.041)
    -- 4. National average fallback = 1.000
    COALESCE(
        city.multiplikator, 
        state_direct.multiplikator, 
        state_mapped.multiplikator, 
        1.000
    ) AS geographic_multiplier,
    
    -- CALCULATE THE TARGET VARIABLE
    (b.median_base_salary_eur * COALESCE(city.multiplikator, state_direct.multiplikator, state_mapped.multiplikator, 1.000)) AS predicted_base_salary_eur

FROM cleaned_jobs c
LEFT JOIN baselines b 
    ON c.search_category = b.search_category
LEFT JOIN cities city 
    ON c.clean_location = city.region_name
LEFT JOIN states state_direct 
    ON c.clean_location = state_direct.region_name
LEFT JOIN city_state_map csm 
    ON c.clean_location = csm.city
LEFT JOIN states state_mapped 
    ON csm.state = state_mapped.region_name