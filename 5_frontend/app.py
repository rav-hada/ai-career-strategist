import hashlib
import json
import os
import sys

import chromadb  # type: ignore
import requests
import streamlit as st  # type: ignore

# ==========================================
# WIRE UP THE SHARED PIPELINE MODULES
# ==========================================
# Previously this app dynamically exec'd 4_rag_engine/2_ollama_gap_analysis.py
# as a fake module named "rag_engine" via importlib, which (a) duplicated a
# second copy of the skill/scoring logic that quietly drifted from the richer
# version in 1_build_vector_db.py, and (b) turned any import error into an
# opaque string that crashed later with a confusing AttributeError. Both
# problems are fixed by importing the shared modules directly.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "data")
RESUME_PATH = os.path.join(DATA_DIR, "my_resume.pdf")
CHROMA_DIR = os.path.join(DATA_DIR, "chroma_store")
ANALYSIS_CACHE_PATH = os.path.join(DATA_DIR, "analysis_cache.json")

for rel_dir in ("..", "4_rag_engine"), ("..", "3_ml_pipeline"):
    path = os.path.join(SCRIPT_DIR, *rel_dir)
    if path not in sys.path:
        sys.path.insert(0, path)

try:
    import matching_core as mc
    import salary_predictor as sp
except Exception as e:
    st.set_page_config(page_title="Career Strategist", layout="wide")
    st.error(
        "Failed to load the core matching engine. This usually means a "
        "dependency is missing in the project's venv.\n\n"
        f"Error: `{e}`"
    )
    st.stop()

st.set_page_config(
    page_title="Career Strategist",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Design layer: soft depth and hover-only motion. Deliberately avoids
# backdrop-filter blur (compositing glitches when many translucent cards
# stack on screen) and any animation tied to page/element mount (Streamlit
# reruns the whole script on every interaction, so a mount-triggered
# animation replays constantly instead of playing once).
st.markdown("""
    <style>
    html, body {
        font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Roboto, sans-serif;
        -webkit-font-smoothing: antialiased;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #FFFFFF;
        border: 1px solid rgba(0,0,0,0.08);
        border-radius: 14px;
        box-shadow: 0 1px 2px rgba(0,0,0,0.03);
        transition: box-shadow 0.2s ease;
    }
    div[data-testid="stVerticalBlockBorderWrapper"]:hover {
        box-shadow: 0 4px 16px rgba(0,0,0,0.06);
    }
    .stButton button, .stLinkButton a, .stDownloadButton button {
        border-radius: 10px;
        transition: box-shadow 0.2s ease;
    }
    .stButton button:hover, .stLinkButton a:hover {
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(0,0,0,0.035);
        padding: 4px;
        border-radius: 12px;
        width: fit-content;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 9px;
        padding: 6px 18px;
    }
    .stTabs [aria-selected="true"] {
        background: #FFFFFF;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
    }
    .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }
    [data-testid="stMetricValue"] { font-weight: 600; letter-spacing: -0.02em; }
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after { transition: none !important; }
    }
    </style>
""", unsafe_allow_html=True)


# ==========================================
# CACHED, EXPENSIVE-ONCE RESOURCES
# ==========================================
@st.cache_resource(show_spinner=False)
def get_embedding_function():
    return mc.build_sentence_transformer_embedding_function()


@st.cache_resource(show_spinner=False)
def get_chroma_client():
    os.makedirs(CHROMA_DIR, exist_ok=True)
    return chromadb.PersistentClient(path=CHROMA_DIR)


def get_or_build_job_collection(df_jobs, fingerprint):
    """Job embeddings don't depend on the resume being analyzed -- only the
    resume-vs-job comparison does. Persisting the collection on disk, keyed
    by a hash of the job dataset, means every analysis after the first for a
    given dataset skips embedding entirely and goes straight to the (fast)
    query step, instead of re-embedding every job description from scratch
    on every single resume upload."""
    client = get_chroma_client()
    emb_fn = get_embedding_function()
    collection_name = f"jobs_{fingerprint}"

    try:
        collection = client.get_collection(name=collection_name, embedding_function=emb_fn)
        if collection.count() > 0:
            return collection
    except Exception:
        pass

    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    collection = client.create_collection(
        name=collection_name, embedding_function=emb_fn, metadata={"hnsw:space": "cosine"}
    )

    documents, metadatas, ids = [], [], []
    for idx, row in df_jobs.iterrows():
        documents.append(
            f"Jobtitel: {row['job_title']}. Arbeitgeber: {row['employer']}. "
            f"Standort: {row['clean_location']}. Beschreibung: {row['job_description']}"
        )
        metadatas.append({
            "job_title": str(row['job_title']),
            "employer": str(row['employer']),
            "location": str(row['clean_location']),
            "search_category": str(row.get('search_category', '') or ''),
            "salary": float(row['predicted_base_salary_eur']),
            "job_url": str(row.get('job_url', '#') or '#'),
            "description": str(row['job_description']),
        })
        ids.append(f"job_{idx}")

    collection.add(documents=documents, metadatas=metadatas, ids=ids)
    return collection


def load_analysis_cache():
    if os.path.exists(ANALYSIS_CACHE_PATH):
        try:
            with open(ANALYSIS_CACHE_PATH) as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_analysis_cache(cache):
    try:
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(ANALYSIS_CACHE_PATH, "w") as f:
            json.dump(cache, f)
    except Exception:
        pass


# Preference order for the chat model, best-suited-for-coaching first.
# mistral-nemo (12B) gives the best reasoning/instruction-following quality
# for the Executive Coach persona and fits comfortably in 18GB of unified
# memory; llama3 and phi3 are lighter fallbacks if it isn't pulled.
CHAT_MODEL_PREFERENCE = ["mistral-nemo", "llama3", "phi3"]


def get_available_ollama_models():
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=2)
        r.raise_for_status()
        names = [m['name'] for m in r.json().get('models', [])]
        # Coding-specialized models aren't suited to career-coaching chat
        # (and some are large enough to be impractical locally), so they're
        # left off this list even though they're valid Ollama pulls.
        return [n for n in names if "code" not in n.lower()]
    except Exception:
        return []


def chat_with_ollama(messages_payload, model):
    if not model:
        return (
            "Ollama isn't reachable, so there's no local model to chat with. "
            "Start it with `ollama serve` and make sure a model is pulled "
            "(e.g. `ollama pull llama3`), then refresh this page."
        )
    try:
        response = requests.post(
            "http://localhost:11434/api/chat",
            json={"model": model, "messages": messages_payload, "stream": False},
            timeout=180,
        )
        response.raise_for_status()
        return response.json().get("message", {}).get("content", "No response generated.")
    except requests.exceptions.ConnectionError:
        return "Could not connect to Ollama at localhost:11434. Is it running?"
    except Exception as e:
        return f"Error talking to the local LLM: {e}"


def run_analysis(file_bytes):
    """Runs the full analysis and writes results into session_state.
    Returns True if the caller should st.rerun() to display them, False
    if analysis couldn't proceed (an st.error was already shown)."""
    resume_hash = hashlib.sha256(bytes(file_bytes)).hexdigest()[:16]

    os.makedirs(DATA_DIR, exist_ok=True)
    with open(RESUME_PATH, "wb") as f:
        f.write(file_bytes)

    with st.spinner("Loading job postings..."):
        df_jobs = mc.fetch_job_postings()

    if df_jobs is None or len(df_jobs) == 0:
        st.error(
            "No job postings found in career_strategist.duckdb. Run the "
            "1_ingestion and 2_dbt_transformations pipeline steps first to "
            "populate the database, then try again."
        )
        return False

    fingerprint = mc.jobs_content_fingerprint(df_jobs)
    cache_key = f"{resume_hash}_{fingerprint}"

    cache = load_analysis_cache()
    if cache_key in cache:
        # Same resume, same job dataset -> skip straight to display.
        entry = cache[cache_key]
        st.session_state.resume_profile = entry["resume_profile"]
        st.session_state.top_matches = entry["top_matches"]
        st.session_state.analyzed = True
        return True

    with st.spinner("Reading your resume..."):
        resume_text = mc.extract_resume_text(RESUME_PATH)
        resume_skills = mc.extract_skills_from_text(resume_text)
        resume_years = mc.compute_resume_experience(resume_text, resume_skills)

    with st.spinner("Loading job embeddings (first analysis of this dataset only)..."):
        collection = get_or_build_job_collection(df_jobs, fingerprint)
        all_meta = collection.get(include=["metadatas"])
        id_to_meta = dict(zip(all_meta["ids"], all_meta["metadatas"]))

    with st.spinner("Scoring skill & experience fit for every job..."):
        job_reqs_by_id = {
            jid: mc.parse_job_requirements(mc.translate_to_english(meta["description"]))
            for jid, meta in id_to_meta.items()
        }

    with st.spinner("Computing semantic alignment..."):
        skills_summary = "Skills: " + ", ".join(
            sorted(resume_skills["technical_skills"] | resume_skills["frameworks"])
        )
        n_results = len(id_to_meta)
        res_full = collection.query(query_texts=[resume_text], n_results=n_results)
        res_skills = collection.query(query_texts=[skills_summary], n_results=n_results)

        sim_map = {}
        for res in (res_full, res_skills):
            for idx, jid in enumerate(res["ids"][0]):
                sim_map.setdefault(jid, []).append(1 - res["distances"][0][idx])

        final_matches = []
        for jid, sims in sim_map.items():
            meta = id_to_meta[jid]
            gap = mc.calculate_skill_gap(resume_skills, job_reqs_by_id[jid], resume_years=resume_years)
            semantic_pct = (sum(sims) / len(sims)) * 100
            overall = mc.blended_overall_score(semantic_pct, gap["skill_match_score"], gap["experience_score"])

            final_matches.append({
                "jid": jid,
                "job_title": meta["job_title"],
                "employer": meta["employer"],
                "location": meta["location"],
                "search_category": meta.get("search_category", ""),
                "job_url": meta.get("job_url", "#"),
                "salary": meta["salary"],
                "description": meta["description"],
                "translated_description": mc.translate_to_english(meta["description"]),
                "semantic_score": round(semantic_pct, 1),
                "skill_score": gap["skill_match_score"],
                "experience_score": gap["experience_score"],
                "overall_score": overall,
                "matched_skills": [mc.translate_skill(s) for s in sorted(gap["matched_required"])],
                "missing_skills": [mc.translate_skill(s) for s in sorted(gap["missing_required"])],
                "missing_nice": [mc.translate_skill(s) for s in sorted(gap["missing_nice"])],
            })

        final_matches.sort(key=lambda m: m["overall_score"], reverse=True)

    resume_profile = {
        "text": resume_text,
        "skills": {
            "technical_skills": sorted(resume_skills["technical_skills"]),
            "frameworks": sorted(resume_skills["frameworks"]),
        },
        "years": resume_years,
    }

    cache[cache_key] = {"resume_profile": resume_profile, "top_matches": final_matches}
    save_analysis_cache(cache)

    st.session_state.resume_profile = resume_profile
    st.session_state.top_matches = final_matches
    st.session_state.analyzed = True
    return True


# ==========================================
# UI COMPONENTS
@st.dialog("How this works", width="large")
def show_how_it_works():
    st.markdown("**The flow**")
    st.markdown(
        "1. Upload your resume — we read your skills and years of experience.\n"
        "2. We compare you to real German data-science job postings and give each one a fit score.\n"
        "3. Adjust the sidebar to see your personalized salary for any profile.\n"
        "4. Open a job's details or chat with a local AI coach about closing the gap."
    )
    st.divider()

    st.markdown("**Reading the fit score**")
    st.markdown(
        "Fit score blends three separate comparisons, so it's normal for it to "
        "differ from any single one of them:"
    )
    st.markdown(
        "- **Description match (50%)** — how closely your resume's wording matches the job description.\n"
        "- **Skills match (35%)** — the share of the job's required skills you actually have.\n"
        "- **Experience match (15%)** — whether your experience meets the role's stated requirement."
    )
    st.caption(
        "Example: 8 of 10 required skills (80%), a 90% description match, and full "
        "experience match (100%) gives 0.50×90 + 0.35×80 + 0.15×100 = 88% fit score."
    )
    st.divider()

    st.markdown("**Market salary vs. your predicted salary**")
    st.markdown(
        "German job listings almost never state a salary, so *market salary* isn't "
        "pulled from the ad — it's this role's national median pay adjusted for the "
        "job's city. *Your predicted salary* refines that further for **your** "
        "specific profile, using the sliders in the sidebar. Changing those sliders "
        "only updates salary estimates — it never changes your fit score, which is "
        "based solely on your resume."
    )
    st.caption(
        "Both figures are estimates, calibrated in part against ~27 real, publicly "
        "reported German data-science salaries — not a guarantee of what any specific "
        "employer will offer."
    )
    st.divider()

    st.markdown("**Choosing an AI coach model**")
    st.markdown(
        "Bigger local models (like `mistral-nemo`) think more carefully and give "
        "richer, more specific coaching, but take a few seconds longer to reply. "
        "Smaller models (like `phi3`) reply almost instantly with simpler, shorter "
        "advice. Pick based on whether you want depth or speed."
    )


# ==========================================
def render_upload_screen():
    st.title("Data science career strategist")
    st.caption("See how you match up against real German data-science jobs, and what you could be earning.")

    step_cols = st.columns(3)
    steps = [
        ("1. Upload your resume", "We read your skills and experience."),
        ("2. See your matches", "Every job gets a fit score and a personalized salary."),
        ("3. Close the gap", "Chat with a local AI coach about what to do next."),
    ]
    for col, (title, subtitle) in zip(step_cols, steps):
        with col:
            st.markdown(f"**{title}**")
            st.caption(subtitle)

    st.write("")
    _, center, _ = st.columns([1, 2, 1])
    with center:
        uploaded_file = st.file_uploader("Upload PDF resume", type=["pdf"], label_visibility="collapsed")
        if st.button("How this works", icon=":material/help:", use_container_width=True):
            show_how_it_works()
        if uploaded_file and st.button("Analyze my resume", type="primary", use_container_width=True):
            # st.rerun() raises an internal exception Streamlit uses to stop
            # the script -- it must NOT be caught by the except blocks below,
            # so it's called here, outside the try, based on a plain bool.
            try:
                should_rerun = run_analysis(uploaded_file.getbuffer())
            except FileNotFoundError as e:
                st.error(f"Could not find a required file: {e}")
                should_rerun = False
            except Exception as e:
                st.error(f"Analysis failed: {e}")
                should_rerun = False

            if should_rerun:
                st.rerun()


def render_sidebar():
    """Renders the sidebar and returns the personalization inputs it collects
    (years/education/leadership/company size and the chosen Ollama model)."""
    profile = st.session_state.resume_profile
    resume_years = profile["years"]

    with st.sidebar:
        st.subheader("Your profile")
        st.caption(f"{resume_years} years of experience (estimated)")
        skills = profile["skills"].get("technical_skills", [])
        if skills:
            with st.container(horizontal=True):
                for skill in skills[:12]:
                    st.badge(skill, color="gray")
            if len(skills) > 12:
                st.caption(f"+{len(skills) - 12} more")

        st.divider()
        st.subheader("Salary assumptions")
        st.caption("Changes the salary estimates on each job card. Your fit score comes from your resume and won't move.")
        default_education = sp.infer_education(profile["text"])
        default_leadership = sp.infer_leadership(profile["text"])

        sidebar_years = st.slider(
            "Years of experience", 0, 30, value=int(round(resume_years)),
            help="Higher experience generally raises the predicted salary. Estimated from your resume, editable here.",
        )
        sidebar_education = st.selectbox(
            "Education", sp.EDUCATION_LEVELS,
            index=sp.EDUCATION_LEVELS.index(default_education),
            help="Having a university degree typically increases the predicted salary.",
        )
        sidebar_leadership = st.selectbox(
            "Leadership experience", sp.LEADERSHIP_LEVELS,
            index=sp.LEADERSHIP_LEVELS.index(default_leadership),
            help="People-management experience typically increases the predicted salary.",
        )
        sidebar_company_size = st.selectbox(
            "Target company size", sp.COMPANY_SIZES, index=1,
            help="Larger companies tend to pay more than small startups for the same role.",
        )

        st.divider()
        st.subheader("AI coach")
        available_models = get_available_ollama_models()
        if available_models:
            preferred = next(
                (m for pref in CHAT_MODEL_PREFERENCE for m in available_models if pref in m.lower()),
                available_models[0],
            )
            selected_model = st.selectbox(
                "Local model", available_models, index=available_models.index(preferred),
                help="Bigger models give deeper, more specific coaching but reply slower. Smaller models reply faster with simpler advice.",
            )
        else:
            st.caption("Ollama isn't running, so the AI advisor tab won't respond.")
            selected_model = None
        st.session_state.ollama_model = selected_model

        st.divider()
        if st.button("Start over", icon=":material/refresh:", use_container_width=True):
            st.session_state.analyzed = False
            st.session_state.chat_histories = {}
            st.rerun()

    return sidebar_years, sidebar_education, sidebar_leadership, sidebar_company_size


def render_match_card(match):
    matched_count = len(match["matched_skills"])
    total_required = matched_count + len(match["missing_skills"])

    with st.container(border=True):
        title_col, score_col = st.columns([4, 1])
        with title_col:
            st.markdown(f"**{match['job_title']}** · {match['employer']}")
            st.caption(match["location"])
        with score_col:
            st.metric("Fit score", f"{match['overall_score']:.0f}%")
            st.caption("From your resume")

        salary_col, link_col = st.columns([3, 1])
        with salary_col:
            if match.get("personalized_salary"):
                st.metric(
                    "Your predicted salary",
                    f"€{match['personalized_salary']:,.0f}",
                    delta=f"{match['personalized_salary'] - match['salary']:+,.0f} € vs. market €{match['salary']:,.0f}",
                )
                st.caption("From your sidebar assumptions")
            else:
                st.metric("Market salary", f"€{match['salary']:,.0f}")
                st.caption("Personalized prediction unavailable (train the model via 3_ml_pipeline).")
        with link_col:
            st.write("")
            if match["job_url"] and match["job_url"] not in ("#", "nan", "None"):
                st.link_button("View posting", match["job_url"], icon=":material/open_in_new:", use_container_width=True)

        with st.expander("See how the fit score was calculated", icon=":material/insights:"):
            st.caption(
                f"Description match {match['semantic_score']:.0f}% (50%)  ·  "
                f"Skills match {match['skill_score']:.0f}% (35%)  ·  "
                f"Experience match {match['experience_score']:.0f}% (15%)  →  {match['overall_score']:.0f}% fit score"
            )
            if total_required:
                st.markdown(f"You have **{matched_count} of {total_required}** required skills.")
            if match["matched_skills"]:
                st.caption("You have")
                with st.container(horizontal=True):
                    for skill in match["matched_skills"]:
                        st.badge(skill, color="green")
            if match["missing_skills"]:
                st.caption("Missing")
                with st.container(horizontal=True):
                    for skill in match["missing_skills"]:
                        st.badge(skill, color="red")


def render_market_matches_tab():
    all_matches = st.session_state.top_matches
    locations = sorted({m["location"] for m in all_matches if m["location"]})

    count_col, filter_col = st.columns([4, 1])
    with filter_col:
        with st.popover("Filters", icon=":material/tune:", use_container_width=True):
            location_filter = st.multiselect("Location", locations, default=[])
            min_score = st.slider("Minimum fit score", 0, 100, 0)
            show_n = st.selectbox("Show", [5, 10, 20, 50], index=0)

    filtered = [m for m in all_matches if m["overall_score"] >= min_score]
    if location_filter:
        filtered = [m for m in filtered if m["location"] in location_filter]

    exp_bucket = sp.infer_experience_bucket(st.session_state.sidebar_years)
    # Personalized salary is recomputed live from the current sidebar
    # assumptions -- no need to re-run the whole analysis to see it change.
    for m in filtered:
        m["personalized_salary"] = sp.predict_salary(
            search_category=m["search_category"] or "Data Scientist",
            clean_location=m["location"],
            experience_level=exp_bucket,
            education=st.session_state.sidebar_education,
            leadership=st.session_state.sidebar_leadership,
            company_size=st.session_state.sidebar_company_size,
        )

    sort_by = st.segmented_control(
        "Sort by", ["Fit score", "Your salary", "Market salary"], default="Fit score",
    )
    if sort_by == "Your salary":
        filtered.sort(key=lambda m: m["personalized_salary"] or 0, reverse=True)
    elif sort_by == "Market salary":
        filtered.sort(key=lambda m: m["salary"], reverse=True)
    else:
        filtered.sort(key=lambda m: m["overall_score"], reverse=True)

    with count_col:
        st.caption(f"{len(filtered)} of {len(all_matches)} matches")

    for match in filtered[:show_n]:
        render_match_card(match)


def render_ai_advisor_tab():
    top_20 = sorted(st.session_state.top_matches, key=lambda m: m["overall_score"], reverse=True)[:20]
    options = {"MACRO": "Overall strategy (top 20 jobs)"}
    for match in top_20:
        options[match["jid"]] = f"{match['job_title']} @ {match['employer']}"

    selected_target = st.selectbox("Ask about", list(options.keys()), format_func=lambda x: options[x])
    st.divider()

    model = st.session_state.get("ollama_model")

    if selected_target not in st.session_state.chat_histories:
        st.session_state.chat_histories[selected_target] = [{
            "role": "system",
            "content": "You are a professional Executive Coach for Data Scientists. Be concise, direct, and highly strategic. Avoid overly enthusiastic language.",
        }]

        with st.spinner("Formulating strategy..."):
            if selected_target == "MACRO":
                jobs_summary = "\n".join(
                    f"{m['job_title']} at {m['employer']} (Missing: {', '.join(m['missing_skills']) or 'None'})"
                    for m in top_20
                )
                prompt = (
                    f"Based on my resume, I am missing these skills across my top 20 job matches:\n{jobs_summary}\n\n"
                    f"Resume: {st.session_state.resume_profile['text']}\n\n"
                    "Provide a macro-level strategy. Identify the single highest ROI skill I should learn, "
                    "and give me one bullet point on how to reframe my existing experience."
                )
            else:
                match = next(m for m in top_20 if m["jid"] == selected_target)
                prompt = (
                    f"I am applying for {match['job_title']} at {match['employer']}. "
                    f"My algorithmic fit is {match['overall_score']}%. "
                    f"I lack these skills: {', '.join(match['missing_skills']) or 'None'}. \n"
                    f"Job Description: {(match.get('translated_description') or match['description'])[:1000]}\n\n"
                    "Give me one strategic resume adjustment and one likely interview question."
                )

            st.session_state.chat_histories[selected_target].append({"role": "user", "content": prompt, "hidden": True})
            ai_response = chat_with_ollama(st.session_state.chat_histories[selected_target], model)
            st.session_state.chat_histories[selected_target].append({"role": "assistant", "content": ai_response})

    current_chat = st.session_state.chat_histories[selected_target]

    chat_container = st.container(height=450, border=True)
    with chat_container:
        for msg in current_chat:
            if msg["role"] != "system" and not msg.get("hidden", False):
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

    if user_msg := st.chat_input("Ask a follow-up question...", disabled=not model):
        current_chat.append({"role": "user", "content": user_msg})
        st.session_state.chat_histories[selected_target] = current_chat
        st.rerun()

    if current_chat and current_chat[-1]["role"] == "user" and not current_chat[-1].get("hidden", False):
        with chat_container:
            with st.chat_message("assistant"):
                with st.spinner("Processing..."):
                    ai_reply = chat_with_ollama(current_chat, model)
                    st.markdown(ai_reply)
        current_chat.append({"role": "assistant", "content": ai_reply})
        st.session_state.chat_histories[selected_target] = current_chat


# ==========================================
# STATE MANAGEMENT
# ==========================================
if "analyzed" not in st.session_state: st.session_state.analyzed = False
if "resume_profile" not in st.session_state: st.session_state.resume_profile = {}
if "top_matches" not in st.session_state: st.session_state.top_matches = []
if "chat_histories" not in st.session_state: st.session_state.chat_histories = {}

# ==========================================
# MAIN UI ROUTING
# ==========================================
if not st.session_state.analyzed:
    render_upload_screen()
else:
    sidebar_years, sidebar_education, sidebar_leadership, sidebar_company_size = render_sidebar()
    st.session_state.sidebar_years = sidebar_years
    st.session_state.sidebar_education = sidebar_education
    st.session_state.sidebar_leadership = sidebar_leadership
    st.session_state.sidebar_company_size = sidebar_company_size

    title_col, help_col = st.columns([5, 1])
    with title_col:
        st.title("Data science career strategist")
    with help_col:
        st.write("")
        if st.button("How this works", icon=":material/help:", use_container_width=True):
            show_how_it_works()

    matches_tab, advisor_tab = st.tabs(["Market matches", "AI advisor"])
    with matches_tab:
        render_market_matches_tab()
    with advisor_tab:
        render_ai_advisor_tab()
