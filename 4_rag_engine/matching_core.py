"""
Shared resume <-> job matching core.

This module is the single source of truth for skill extraction, job
requirement parsing, gap scoring, and resume/job-postings loading. It used to
be duplicated (with drifting behavior) across `1_build_vector_db.py`,
`2_ollama_gap_analysis.py`, and `5_frontend/app.py`. All three now import
from here so a fix or improvement in one place reaches every entry point.

Scoring model (3 factors):
  - Semantic similarity (50%): dual ChromaDB query (full resume + skills-only)
  - Skill match (35%): % of required skills present in the resume
  - Experience fit (15%): resume years vs. job's minimum years, with a +/-20%
    tolerance band so near-misses aren't scored as zero.
"""
import os
import re
from datetime import datetime

import duckdb  # type: ignore
import fitz  # type: ignore # PyMuPDF
from chromadb.utils import embedding_functions  # type: ignore

from translation import translate_to_english, build_translator  # noqa: F401 (re-exported)

# ============================================================================
# PATHS
# ============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(SCRIPT_DIR, "..", "data", "career_strategist.duckdb")
RESUME_PATH = os.path.join(SCRIPT_DIR, "..", "data", "my_resume.pdf")

# ============================================================================
# SKILL DATABASE
# ============================================================================
PROGRAMMING_LANGUAGES = {
    'python', 'java', 'javascript', 'typescript', 'c++', 'c#', 'go', 'rust', 'r', 'scala',
    'kotlin', 'swift', 'php', 'ruby', 'perl', 'matlab', 'julia', 'sql', 'bash', 'shell'
}

DATA_TOOLS = {
    'pandas', 'numpy', 'scipy', 'scikit-learn', 'sklearn', 'tensorflow', 'keras', 'pytorch',
    'spark', 'hadoop', 'hive', 'presto', 'dbt', 'airflow', 'luigi', 'prefect', 'dagster',
    'duckdb', 'snowflake', 'redshift', 'bigquery', 'elasticsearch', 'solr', 'splunk',
    'tableau', 'power bi', 'looker', 'metabase', 'grafana', 'kibana', 'plotly', 'ggplot'
}

ML_FRAMEWORKS = {
    'machine learning', 'deep learning', 'nlp', 'computer vision', 'reinforcement learning',
    'ensemble methods', 'random forest', 'gradient boosting', 'xgboost', 'lightgbm',
    'neural networks', 'transformers', 'bert', 'gpt', 'llm', 'rag', 'recommendation systems'
}

CLOUD_PLATFORMS = {
    'aws', 'azure', 'gcp', 'google cloud', 's3', 'ec2', 'lambda', 'sagemaker',
    'docker', 'kubernetes', 'k8s', 'terraform', 'cloudformation', 'gke', 'aks'
}

DATABASES = {
    'mysql', 'postgresql', 'mongodb', 'cassandra', 'dynamodb', 'cosmosdb', 'oracle',
    'mariadb', 'sqlite', 'neo4j', 'redis', 'memcached', 'influxdb', 'timescaledb'
}

SOFT_SKILLS = {
    'communication', 'leadership', 'teamwork', 'collaboration', 'problem-solving',
    'analytical', 'critical thinking', 'project management', 'agile', 'scrum'
}

ALL_SKILLS = PROGRAMMING_LANGUAGES | DATA_TOOLS | ML_FRAMEWORKS | CLOUD_PLATFORMS | DATABASES | SOFT_SKILLS

SKILL_TRANSLATIONS = {
    'python': 'Python', 'java': 'Java', 'javascript': 'JavaScript', 'typescript': 'TypeScript',
    'sql': 'SQL (Databases)', 'c++': 'C++', 'c#': 'C#', 'go': 'Go (Golang)', 'rust': 'Rust',
    'r': 'R (Statistics)', 'scala': 'Scala', 'kotlin': 'Kotlin', 'swift': 'Swift', 'php': 'PHP',
    'ruby': 'Ruby', 'perl': 'Perl', 'matlab': 'MATLAB', 'julia': 'Julia', 'bash': 'Bash/Shell',
    'shell': 'Shell', 'pandas': 'Pandas (Data Analysis)', 'numpy': 'NumPy (Numerical Computing)',
    'scipy': 'SciPy', 'scikit-learn': 'Scikit-Learn (Machine Learning)', 'sklearn': 'Scikit-Learn',
    'tensorflow': 'TensorFlow (Deep Learning)', 'keras': 'Keras', 'pytorch': 'PyTorch (Deep Learning)',
    'spark': 'Apache Spark (Big Data)', 'hadoop': 'Hadoop (Big Data)', 'hive': 'Hive (SQL on Hadoop)',
    'presto': 'Presto (Distributed SQL)', 'dbt': 'dbt (Data Build Tool)',
    'airflow': 'Apache Airflow (Orchestration)', 'luigi': 'Luigi (Orchestration)',
    'prefect': 'Prefect (Workflow)', 'dagster': 'Dagster (Orchestration)',
    'duckdb': 'DuckDB (Analytics)', 'snowflake': 'Snowflake (Cloud Data Warehouse)',
    'redshift': 'AWS Redshift (Data Warehouse)', 'bigquery': 'Google BigQuery (Data Warehouse)',
    'elasticsearch': 'Elasticsearch (Search)', 'solr': 'Apache Solr (Search)',
    'splunk': 'Splunk (Monitoring)', 'tableau': 'Tableau (Visualization)',
    'power bi': 'Power BI (Visualization)', 'looker': 'Looker (BI)', 'metabase': 'Metabase (BI)',
    'grafana': 'Grafana (Monitoring)', 'kibana': 'Kibana (Visualization)',
    'plotly': 'Plotly (Visualization)', 'ggplot': 'ggplot (R Visualization)',
    'machine learning': 'Machine Learning', 'deep learning': 'Deep Learning',
    'nlp': 'NLP (Natural Language Processing)', 'computer vision': 'Computer Vision',
    'reinforcement learning': 'Reinforcement Learning', 'ensemble methods': 'Ensemble Methods',
    'random forest': 'Random Forest', 'gradient boosting': 'Gradient Boosting',
    'xgboost': 'XGBoost', 'lightgbm': 'LightGBM', 'neural networks': 'Neural Networks',
    'transformers': 'Transformers (NLP)', 'bert': 'BERT (NLP)', 'gpt': 'GPT (Language Models)',
    'llm': 'LLM (Large Language Models)', 'rag': 'RAG (Retrieval-Augmented Generation)',
    'recommendation systems': 'Recommendation Systems', 'aws': 'AWS (Amazon Web Services)',
    'azure': 'Microsoft Azure', 'gcp': 'Google Cloud Platform', 'google cloud': 'Google Cloud',
    's3': 'AWS S3 (Cloud Storage)', 'ec2': 'AWS EC2 (Compute)', 'lambda': 'AWS Lambda (Serverless)',
    'sagemaker': 'AWS SageMaker (ML)', 'docker': 'Docker (Containerization)',
    'kubernetes': 'Kubernetes (Container Orchestration)', 'k8s': 'Kubernetes',
    'terraform': 'Terraform (Infrastructure as Code)', 'cloudformation': 'CloudFormation (IaC)',
    'gke': 'Google Kubernetes Engine', 'aks': 'Azure Kubernetes Service', 'mysql': 'MySQL',
    'postgresql': 'PostgreSQL', 'mongodb': 'MongoDB', 'cassandra': 'Apache Cassandra',
    'dynamodb': 'AWS DynamoDB', 'cosmosdb': 'Azure Cosmos DB', 'oracle': 'Oracle Database',
    'mariadb': 'MariaDB', 'sqlite': 'SQLite', 'neo4j': 'Neo4j (Graph DB)', 'redis': 'Redis (Cache)',
    'memcached': 'Memcached (Cache)', 'influxdb': 'InfluxDB (Time Series)',
    'timescaledb': 'TimescaleDB (Time Series)', 'communication': 'Communication Skills',
    'leadership': 'Leadership', 'teamwork': 'Teamwork', 'collaboration': 'Collaboration',
    'problem-solving': 'Problem Solving', 'analytical': 'Analytical Skills',
    'critical thinking': 'Critical Thinking', 'project management': 'Project Management',
    'agile': 'Agile', 'scrum': 'Scrum',
}


def translate_skill(skill):
    """Translate a raw skill identifier to a human-readable English label."""
    return SKILL_TRANSLATIONS.get(skill.lower(), skill.title())


# Word-boundary-aware skill matching. The original implementation used plain
# substring containment (`if skill in text_lower`), which meant single-letter
# entries like 'r' (the R language) matched almost any English text -- e.g.
# "years", "for", "server" all contain the letter "r". Precompiling one regex
# per skill keeps this fast even across hundreds of job descriptions.
def _compile_skill_patterns():
    patterns = {}
    for skill in ALL_SKILLS:
        escaped = re.escape(skill)
        patterns[skill] = re.compile(r'(?<![a-zA-Z0-9])' + escaped + r'(?![a-zA-Z0-9])')
    return patterns


_SKILL_PATTERNS = _compile_skill_patterns()


def _skill_present(skill, text_lower):
    return _SKILL_PATTERNS[skill].search(text_lower) is not None


# ============================================================================
# EMBEDDING MODEL (local, offline after first download)
# ============================================================================
def get_huggingface_auth_token():
    """Read an optional HF token from the environment for higher download
    rate limits. Not required -- the embedding model is public and free."""
    return (
        os.environ.get('HF_TOKEN')
        or os.environ.get('HUGGINGFACE_TOKEN')
        or os.environ.get('HUGGINGFACE_HUB_TOKEN')
    )


def build_sentence_transformer_embedding_function(
    model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
    device: str = "cpu",
):
    """Create a Chroma SentenceTransformer embedding function, preferring the
    local HF cache (fully offline) before falling back to a one-time download."""
    token = get_huggingface_auth_token()
    cache_folder = os.path.expanduser(os.environ.get('HF_HOME', '~/.cache/huggingface'))

    kwargs = {'cache_folder': cache_folder, 'local_files_only': True}
    if token:
        kwargs['token'] = token
        kwargs['use_auth_token'] = token

    try:
        return embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=model_name, device=device, normalize_embeddings=False, **kwargs,
        )
    except Exception:
        if token:
            return embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name=model_name, device=device, normalize_embeddings=False,
                token=token, use_auth_token=token,
            )
        print(
            "WARNING: No local embedding model cache found; downloading "
            "paraphrase-multilingual-MiniLM-L12-v2 once (~120MB). "
            "Subsequent runs will be fully offline."
        )
        return embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=model_name, device=device, normalize_embeddings=False,
        )


# ============================================================================
# RESUME PARSING
# ============================================================================
def extract_resume_text(pdf_path):
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"Resume not found at: {pdf_path}")
    text = ""
    with fitz.open(pdf_path) as doc:
        for page in doc:
            text += page.get_text()
    return text


def extract_skills_from_text(text):
    """Extract technical_skills / frameworks / years_experience / certifications
    / languages from resume or job description text."""
    text_lower = text.lower()

    extracted = {
        'technical_skills': set(),
        'frameworks': set(),
        'years_experience': {},
        'certifications': set(),
        'languages': set(),
    }

    for skill in ALL_SKILLS:
        if _skill_present(skill, text_lower):
            if skill in PROGRAMMING_LANGUAGES:
                extracted['technical_skills'].add(skill)
            elif skill in DATA_TOOLS or skill in ML_FRAMEWORKS:
                extracted['frameworks'].add(skill)

    exp_pattern = r'(\d+)\s*\+?\s*years?\s+(?:of\s+)?([a-zA-Z\s]+?)(?:experience|expertise|development|programming)?(?:[,\.]|$)'
    for match in re.finditer(exp_pattern, text_lower):
        years = int(match.group(1))
        skill = match.group(2).strip()
        if skill:
            extracted['years_experience'][skill] = years

    cert_patterns = [
        r'(aws|amazon)\s+(certified|cert\.?)',
        r'(gcp|google cloud)\s+(certified|cert\.?)',
        r'(kubernetes|k8s)\s+(certified|cert\.?)',
        r'(aws solutions architect|gcp professional)',
        r'(pmp|cissp|cka|ckad)',
    ]
    for pattern in cert_patterns:
        if re.search(pattern, text_lower):
            extracted['certifications'].add(pattern.replace(r'\s+', ' ').split('|')[0])

    lang_pattern = r'(?:fluent\s+in|speaks?|languages?|polyglot)\s*[:\s]*([\w\s,/]+?)(?:\.|,|$)'
    for match in re.finditer(lang_pattern, text_lower):
        for lang in re.split(r'[,/]', match.group(1)):
            lang = lang.strip()
            if lang and len(lang) > 2:
                extracted['languages'].add(lang)

    return extracted


def extract_role_durations(text):
    """Extract individual role durations (in years) from resume work history,
    e.g. 'Jan 2019 - Mar 2021' -> 2.17."""
    text = text.replace('–', '-')
    date_range_pattern = r'((?:[A-Za-z]{3,9}\s+\d{4})|\b\d{4}\b)\s*[-—to]{1,3}\s*(Present|present|(?:[A-Za-z]{3,9}\s+\d{4})|\b\d{4}\b)'
    matches = re.findall(date_range_pattern, text)
    durations = []

    month_map = {
        'jan': 1, 'feb': 2, 'mar': 3, 'apr': 4, 'may': 5, 'jun': 6,
        'jul': 7, 'aug': 8, 'sep': 9, 'sept': 9, 'oct': 10, 'nov': 11, 'dec': 12,
    }

    def parse_token(tok):
        tok = tok.strip()
        m = re.match(r'([A-Za-z]{3,9})\s+(\d{4})', tok)
        if m:
            mon = m.group(1)[:3].lower()
            year = int(m.group(2))
            return datetime(year, month_map.get(mon, 1), 1)
        m2 = re.match(r'^(\d{4})$', tok)
        if m2:
            return datetime(int(m2.group(1)), 1, 1)
        return None

    now = datetime.now()
    for a, b in matches:
        start = parse_token(a)
        end = now if isinstance(b, str) and b.lower() in ('present', 'now') else parse_token(b)
        if start and end and end > start:
            durations.append((end - start).days / 365.25)

    return durations


def extract_overall_years(text):
    """Extract a declared overall experience figure, e.g. '8 years of experience'."""
    text_lower = text.lower()
    patterns = [
        r'(\d+)\s*\+?\s*years?\s+of\s+(?:professional\s+)?experience',
        r'total experience[:\s]*(\d+)\s*years',
    ]
    for pat in patterns:
        m = re.search(pat, text_lower)
        if m:
            try:
                return int(m.group(1))
            except Exception:
                continue
    return 0


def compute_resume_experience(resume_text, resume_skills=None):
    """Estimate total years of experience as the max of: longest role
    duration, declared overall experience, and highest skill-specific claim.
    Biasing toward the maximum avoids incorrectly filtering out qualified
    candidates (job matching below applies a tolerance band anyway)."""
    if resume_skills is None:
        resume_skills = extract_skills_from_text(resume_text)

    role_durations = extract_role_durations(resume_text)
    max_role_years = max(role_durations) if role_durations else 0
    overall_declared = extract_overall_years(resume_text)

    skill_years = 0
    if resume_skills.get('years_experience'):
        try:
            skill_years = max(int(v) for v in resume_skills['years_experience'].values())
        except Exception:
            skill_years = 0

    return round(max(max_role_years, overall_declared, skill_years), 1)


# ============================================================================
# JOB REQUIREMENTS & GAP SCORING
# ============================================================================
def parse_job_requirements(job_description):
    """Parse a (translated) job description into required / nice-to-have
    skills plus a minimum-years requirement."""
    desc_lower = job_description.lower()

    requirements = {
        'required_skills': set(),
        'nice_to_have': set(),
        'required_years': {},
        'minimum_years': 0,
    }

    required_section = re.search(
        r'(?:must have|required|essential|prerequisites?)(.*?)(?:nice to have|preferred|$)',
        desc_lower, re.DOTALL | re.IGNORECASE,
    )
    if required_section:
        section_text = required_section.group(1)
        for skill in ALL_SKILLS:
            if _skill_present(skill, section_text):
                requirements['required_skills'].add(skill)
    else:
        for skill in ALL_SKILLS:
            if _skill_present(skill, desc_lower):
                requirements['required_skills'].add(skill)

    nice_section = re.search(
        r'(?:nice to have|preferred|beneficial|advantageous)(.*?)(?:\.|$)',
        desc_lower, re.DOTALL | re.IGNORECASE,
    )
    if nice_section:
        section_text = nice_section.group(1)
        for skill in ALL_SKILLS:
            if _skill_present(skill, section_text):
                requirements['nice_to_have'].add(skill)

    years_match = re.search(r'(\d+)\s*\+?\s*years?\s+(?:of\s+)?(?:experience|expertise)', desc_lower)
    if years_match:
        requirements['minimum_years'] = int(years_match.group(1))

    return requirements


def calculate_skill_gap(resume_skills, job_requirements, resume_years=0.0, tolerance=0.20):
    """Composite score: 85% skill match + 15% experience fit (with tolerance
    band). Semantic similarity is blended in separately at ranking time,
    since it's only known once ChromaDB has scored all jobs together."""
    matched_required = resume_skills['technical_skills'] & job_requirements['required_skills']
    matched_frameworks = resume_skills['frameworks'] & job_requirements['nice_to_have']
    missing_required = job_requirements['required_skills'] - resume_skills['technical_skills']
    missing_frameworks = job_requirements['nice_to_have'] - resume_skills['frameworks']

    total_required = len(job_requirements['required_skills']) if job_requirements['required_skills'] else 1
    matched_count = len(matched_required)
    skill_match_score = (matched_count / total_required) * 100 if total_required > 0 else 0

    req_years = job_requirements.get('minimum_years', 0)
    experience_score = 100.0
    if req_years and resume_years:
        lower_bound = req_years * (1 - tolerance)
        if resume_years >= req_years:
            experience_score = 100.0
        elif resume_years >= lower_bound:
            pct = (resume_years - lower_bound) / (req_years - lower_bound + 1e-6)
            experience_score = 80.0 + pct * 19.0
        else:
            experience_score = max(0.0, (resume_years / req_years) * 70.0)

    overall_score = 0.85 * skill_match_score + 0.15 * experience_score

    return {
        'matched_required': matched_required,
        'matched_nice': matched_frameworks,
        'missing_required': missing_required,
        'missing_nice': missing_frameworks,
        'skill_match_score': round(skill_match_score, 1),
        'experience_score': round(experience_score, 1),
        'overall_score': round(overall_score, 1),
    }


def blended_overall_score(semantic_pct, skill_match_score, experience_score):
    """The single shared formula for the final displayed match %.
    50% semantic similarity + 35% skill match + 15% experience fit.
    Used consistently by the CLI and the Streamlit app so the two never
    disagree on what a given job's score means."""
    return round(0.50 * semantic_pct + 0.35 * skill_match_score + 0.15 * experience_score, 1)


def safe_float(val):
    """ChromaDB metadata sometimes round-trips numbers as single-item lists;
    this normalizes either shape to a plain float."""
    if isinstance(val, (list, tuple)):
        return float(val[0])
    return float(val)


# ============================================================================
# JOB POSTINGS
# ============================================================================
def fetch_job_postings():
    """Load enriched job postings (dbt-computed salary + live description)."""
    conn = duckdb.connect(DB_PATH, read_only=True)
    query = """
        SELECT
            s.search_category,
            s.job_title,
            s.employer,
            s.clean_location,
            s.predicted_base_salary_eur,
            r.job_url,
            r.stellenbeschreibung AS job_description
        FROM stg_german_jobs s
        LEFT JOIN german_live_jobs r
            ON s.job_title = r.job_title AND s.employer = r.employer
        WHERE s.clean_location != 'N/A' AND r.stellenbeschreibung IS NOT NULL
    """
    df_jobs = conn.execute(query).df()
    conn.close()
    return df_jobs


def jobs_content_fingerprint(df_jobs):
    """A stable hash of the current job dataset. Used to detect whether the
    persisted vector index needs to be rebuilt (i.e. the underlying job data
    changed) or can be reused as-is."""
    import hashlib
    import pandas as pd

    if isinstance(df_jobs, list):
        df_jobs = pd.DataFrame(df_jobs)
    key_cols = [c for c in ['job_title', 'employer', 'clean_location', 'predicted_base_salary_eur'] if c in df_jobs.columns]
    fingerprint_source = df_jobs[key_cols].astype(str).sum(axis=1).sum() if key_cols else str(len(df_jobs))
    return hashlib.sha256((fingerprint_source + str(len(df_jobs))).encode('utf-8')).hexdigest()[:16]
