"""
Step 2 of the RAG engine: same matching pipeline as 1_build_vector_db.py, but
hands the top match (or a macro view of the top N) to a local Ollama model
for a conversational gap-closing strategy session.

Shares all skill/requirement/scoring logic with 1_build_vector_db.py and the
Streamlit frontend via matching_core.py -- no more separately-maintained copy
of the skill database and scoring math.
"""
import sys
import argparse

import chromadb  # type: ignore
import requests

from matching_core import (
    RESUME_PATH,
    extract_resume_text,
    extract_skills_from_text,
    compute_resume_experience,
    fetch_job_postings,
    parse_job_requirements,
    calculate_skill_gap,
    blended_overall_score,
    translate_skill,
    translate_to_english,
    build_sentence_transformer_embedding_function,
)

OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "llama3"


def _parse_args():
    """CLI args for flexible job selection when launching the script.

    - `--list N` shows the top N matches and exits.
    - `--select IDX` preselects the Nth top match (1-based).
    - `--job-id ID` selects by internal id (e.g. job_12), or "ALL" for macro mode.
    """
    p = argparse.ArgumentParser(description="Ollama gap analysis - choose job for LLM")
    p.add_argument("--list", type=int, default=0, help="List top N matches and exit")
    p.add_argument("--select", type=int, default=0, help="Select the Nth top match (1-based)")
    p.add_argument("--job-id", type=str, default=None, help="Select job by internal id (job_#) or ALL")
    return p.parse_args()


def generate_gap_analysis(select_top_n: int = 5, preselect_top_idx: int = None, job_id: str = None, list_only: bool = False):
    print("1. Loading resume and job postings...")
    resume_text = extract_resume_text(RESUME_PATH)
    resume_skills = extract_skills_from_text(resume_text)
    resume_years = compute_resume_experience(resume_text, resume_skills)
    df_jobs = fetch_job_postings()

    print("2. Initializing ChromaDB for semantic matching...")
    chroma_client = chromadb.Client()
    emb_fn = build_sentence_transformer_embedding_function()
    collection = chroma_client.create_collection(name="german_jobs_llm", embedding_function=emb_fn)

    documents, metadatas, ids = [], [], []

    print("3. Building embeddings and computing skill/experience scores...")
    for index, row in df_jobs.iterrows():
        translated_text = translate_to_english(row['job_description'])
        job_reqs = parse_job_requirements(translated_text)
        gap = calculate_skill_gap(resume_skills, job_reqs, resume_years=resume_years)

        doc_text = f"Jobtitel: {row['job_title']}. Arbeitgeber: {row['employer']}. Beschreibung: {row['job_description']}"
        documents.append(doc_text)
        metadatas.append({
            "job_title": str(row['job_title']),
            "employer": str(row['employer']),
            "location": str(row['clean_location']),
            "salary": float(row['predicted_base_salary_eur']),
            "description": str(translated_text),
            "skill_match_score": float(gap['skill_match_score']),
            "experience_score": float(gap['experience_score']),
            "matched_skills": ', '.join(translate_skill(s) for s in gap['matched_required']),
            "missing_skills": ', '.join(translate_skill(s) for s in gap['missing_required']),
        })
        ids.append(f"job_{index}")

    collection.add(documents=documents, metadatas=metadatas, ids=ids)

    print("4. Running dual-query matching...")
    skills_summary = 'Skills: ' + ', '.join(sorted(resume_skills['technical_skills'] | resume_skills['frameworks']))
    total_jobs = len(ids)
    res_full = collection.query(query_texts=[resume_text], n_results=total_jobs)
    res_skills = collection.query(query_texts=[skills_summary], n_results=total_jobs)

    sim_map = {}
    for res in (res_full, res_skills):
        for idx, jid in enumerate(res['ids'][0]):
            sim_map.setdefault(jid, []).append(1 - res['distances'][0][idx])

    sorted_matches = sorted(sim_map.items(), key=lambda x: sum(x[1]) / len(x[1]), reverse=True)
    top_matches = sorted_matches[:select_top_n]

    print("\n" + "=" * 90)
    print(" TOP JOB MATCHES FOUND")
    print("=" * 90)
    for i, (jid, sims_list) in enumerate(top_matches):
        temp_idx = ids.index(jid)
        temp_meta = metadatas[temp_idx]
        semantic_pct = (sum(sims_list) / len(sims_list)) * 100
        overall = blended_overall_score(semantic_pct, temp_meta['skill_match_score'], temp_meta['experience_score'])
        print(f" [{i+1}] {temp_meta['job_title']} @ {temp_meta['employer']} (Score: {overall}%)  -- id: {jid}")
    print("=" * 90)

    if list_only:
        return

    best_match_id = None
    macro_limit = 20

    if job_id:
        if job_id.upper() == "ALL":
            best_match_id = "ALL"
        elif job_id in ids:
            best_match_id = job_id
        else:
            print(f"Warning: job_id {job_id} not found; falling back to top match.")
    elif preselect_top_idx is not None:
        sel = preselect_top_idx - 1
        if 0 <= sel < len(top_matches):
            best_match_id = top_matches[sel][0]
        else:
            print(f"Warning: select {preselect_top_idx} out of range of top {select_top_n}; falling back to top match.")

    if best_match_id is None:
        while True:
            try:
                selection = input(f"\nWhich job to analyze with the AI? (1-{len(top_matches)}, or 'all' for market analysis): ").strip()
                if selection.lower().startswith('all') or selection == '0':
                    best_match_id = "ALL"
                    parts = selection.lower().split()
                    macro_limit = min(int(parts[1]), len(sorted_matches)) if len(parts) > 1 and parts[1].isdigit() else min(20, len(sorted_matches))
                    break
                selection_idx = int(selection) - 1
                if 0 <= selection_idx < len(top_matches):
                    best_match_id = top_matches[selection_idx][0]
                    break
                print(f"Please enter a number between 1 and {len(top_matches)}.")
            except ValueError:
                print("Please enter a valid number.")

    if best_match_id == "ALL":
        print(f"\n-> Selected: MACRO ANALYSIS (Top {macro_limit} jobs)")
        jobs_summary = ""
        for i, (jid, sims_list) in enumerate(sorted_matches[:macro_limit]):
            meta = metadatas[ids.index(jid)]
            semantic_pct = (sum(sims_list) / len(sims_list)) * 100
            score = blended_overall_score(semantic_pct, meta['skill_match_score'], meta['experience_score'])
            jobs_summary += f"{i+1}. {meta['job_title']} @ {meta['employer']} | Fit: {score}% | Missing: {meta['missing_skills'] or 'None'}\n"

        prompt = f"""You are an expert Data Science Career Strategist.
I have matched with the following TOP {macro_limit} roles in the German job market based on my resume:

{jobs_summary}

Here is my raw resume:
{resume_text}

Provide a MACRO CAREER STRATEGY:
1. MARKET TRENDS: What common technical skills am I consistently missing across these top jobs?
2. BEST BET: Which of these roles is realistically my highest chance of getting an interview and why?
3. RESKILLING ROI: If I spend 1 month learning just ONE new skill, which one gives me the biggest boost across these specific companies?

Keep your response highly professional and actionable.
"""
    else:
        best_match_idx = ids.index(best_match_id)
        best_match = metadatas[best_match_idx]
        semantic_pct = (sum(sim_map[best_match_id]) / len(sim_map[best_match_id])) * 100
        overall_score = blended_overall_score(semantic_pct, best_match['skill_match_score'], best_match['experience_score'])

        print(f"\n-> Selected: {best_match['job_title']} at {best_match['employer']} (Score: {overall_score}%)")

        prompt = f"""I am applying for the following role:
Title: {best_match['job_title']}
Company: {best_match['employer']}
Predicted Salary: {best_match['salary']} EUR
Location: {best_match['location']}

Our internal algorithm has already calculated my fit:
- Overall Fit Score: {overall_score}%
- I HAVE these required skills: {best_match['matched_skills'] or 'None specifically identified'}
- I am MISSING these required skills: {best_match['missing_skills'] or 'None! Perfect match.'}

Job Description:
{best_match['description'][:2000]}...

Here is the raw text of my Resume:
{resume_text}

Based on the algorithmic scores provided above, act as my career advisor and provide:
1. STRATEGIC ASSESSMENT: A brief 2-sentence summary of why my score is {overall_score}%.
2. THE GAP CLOSER: For the specific missing skills identified above, how can I quickly bridge this gap or frame my existing experience on my resume to compensate?
3. RESUME ADVICE: 1 highly actionable tip on how to tweak my resume to highlight my matched skills specifically for this company.
4. INTERVIEW PREP: 1 likely technical interview question they will ask me based on this specific job description.

Do not recalculate the fit score, use the one provided. Keep your response highly professional and actionable.
"""

    messages = [
        {"role": "system", "content": "You are an expert Data Science Recruiter and Career Strategist."},
        {"role": "user", "content": prompt},
    ]

    try:
        response = requests.post(OLLAMA_URL, json={"model": OLLAMA_MODEL, "messages": messages, "stream": False})
        response.raise_for_status()
        ai_reply = response.json().get("message", {}).get("content", "No response generated.")
        messages.append({"role": "assistant", "content": ai_reply})

        print("\n" + "=" * 90)
        print(ai_reply)
        print("=" * 90 + "\n")

        print(" Chat with your career advisor is open. Type 'quit', 'exit' or 'q' to end.")
        while True:
            user_input = input("\nYou: ")
            if user_input.lower() in ('quit', 'exit', 'q'):
                print("Chat ended. Good luck with your application!")
                break
            messages.append({"role": "user", "content": user_input})
            chat_resp = requests.post(OLLAMA_URL, json={"model": OLLAMA_MODEL, "messages": messages, "stream": False})
            chat_resp.raise_for_status()
            new_reply = chat_resp.json().get("message", {}).get("content", "")
            print(f"\nOllama: {new_reply}")
            messages.append({"role": "assistant", "content": new_reply})

    except requests.exceptions.ConnectionError:
        print("\nERROR: Could not reach Ollama! Make sure Ollama is running locally with the llama3 model pulled.")


if __name__ == "__main__":
    args = _parse_args()
    if args.list and args.list > 0:
        generate_gap_analysis(select_top_n=args.list, list_only=True)
        sys.exit(0)

    generate_gap_analysis(
        select_top_n=max(5, args.list or 5),
        preselect_top_idx=(args.select if args.select and args.select > 0 else None),
        job_id=args.job_id,
        list_only=False,
    )
