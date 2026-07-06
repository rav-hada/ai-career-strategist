"""
Step 1 of the RAG engine: build the semantic job-matching index and print a
ranked, gap-analyzed shortlist for the resume in data/my_resume.pdf.

This used to contain a full copy of the skill database, requirement parser,
and gap-scoring logic (~600 lines) that had drifted out of sync with the copy
in 2_ollama_gap_analysis.py. Both scripts now share one implementation in
matching_core.py -- this file is just the "no LLM, just show me the matches"
entry point.
"""
import chromadb  # type: ignore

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


def match_resume_to_jobs():
    """End-to-end resume-to-job matching with semantic + skill + experience analysis."""
    resume_text = extract_resume_text(RESUME_PATH)
    df_jobs = fetch_job_postings()

    print("3. Extracting skills from your resume...")
    resume_skills = extract_skills_from_text(resume_text)
    resume_years = compute_resume_experience(resume_text, resume_skills)

    technical_en = [translate_skill(s) for s in sorted(resume_skills['technical_skills'])[:10]]
    frameworks_en = [translate_skill(s) for s in sorted(resume_skills['frameworks'])[:10]]
    print(f"   Technical Skills: {', '.join(technical_en)}")
    print(f"   Frameworks & Tools: {', '.join(frameworks_en)}")
    print(f"   Inferred total years of experience (best estimate): {resume_years} years\n")

    print("4. Initializing ChromaDB and loading the multilingual embedding model...")
    chroma_client = chromadb.Client()
    emb_fn = build_sentence_transformer_embedding_function()
    collection = chroma_client.create_collection(name="german_jobs", embedding_function=emb_fn)

    print("5. Building vector embeddings for all jobs (translating job descriptions locally)...")
    documents, metadatas, ids = [], [], []

    for index, row in df_jobs.iterrows():
        translated_text = translate_to_english(row['job_description'])
        job_reqs = parse_job_requirements(translated_text)
        gap = calculate_skill_gap(resume_skills, job_reqs, resume_years=resume_years)

        doc_text = f"Jobtitel: {row['job_title']}. Arbeitgeber: {row['employer']}. Standort: {row['clean_location']}. Beschreibung: {row['job_description']}"
        documents.append(doc_text)

        metadatas.append({
            "job_title": str(row['job_title']),
            "employer": str(row['employer']),
            "location": str(row['clean_location']),
            "salary": float(row['predicted_base_salary_eur']),
            "description": str(row['job_description']),
            "skill_match_score": float(gap['skill_match_score']),
            "experience_score": float(gap['experience_score']),
            "matched_required": ','.join(sorted(gap['matched_required'])),
            "missing_required": ','.join(sorted(gap['missing_required'])),
            "missing_nice": ','.join(sorted(gap['missing_nice'])),
        })
        ids.append(f"job_{index}")

    collection.add(documents=documents, metadatas=metadatas, ids=ids)

    print("6. Running dual-query semantic matching (full resume + skills-only)...")
    skills_summary = 'Skills: ' + ', '.join(sorted(resume_skills['technical_skills'] | resume_skills['frameworks']))
    n_query_results = min(10, len(ids))
    results_full = collection.query(query_texts=[resume_text], n_results=n_query_results)
    results_skills = collection.query(query_texts=[skills_summary], n_results=n_query_results)

    sim_map = {}
    for res in (results_full, results_skills):
        for idx, jid in enumerate(res.get('ids', [[]])[0]):
            sim = 1 - res['distances'][0][idx]
            sim_map.setdefault(jid, []).append(sim)

    metadata_map = {ids[i]: metadatas[i] for i in range(len(ids))}
    combined = [(jid, sum(sims) / len(sims)) for jid, sims in sim_map.items()]
    combined.sort(key=lambda x: x[1], reverse=True)
    top_combined = combined[:5]

    print("\n" + "=" * 100)
    print(" TOP 5 JOB MATCHES FOR YOUR RESUME (with Skill-Gap Analysis)")
    print("=" * 100)

    for rank, (jid, avg_sim) in enumerate(top_combined, start=1):
        meta = metadata_map.get(jid, {})
        semantic_pct = avg_sim * 100
        skill_match = meta.get('skill_match_score', 0.0)
        experience_score = meta.get('experience_score', 0.0)
        overall = blended_overall_score(semantic_pct, skill_match, experience_score)

        matched_required_en = [translate_skill(s) for s in meta.get('matched_required', '').split(',') if s]
        missing_required_en = [translate_skill(s) for s in meta.get('missing_required', '').split(',') if s]

        print(f"\n{'-' * 100}")
        print(f"Match #{rank} - {meta.get('job_title')} @ {meta.get('employer')}")
        print(f"Location: {meta.get('location')}   Predicted Salary: EUR {meta.get('salary', 0.0):,.2f}")
        print(f"Semantic {semantic_pct:.1f}% | Skills {skill_match:.1f}% | Experience {experience_score:.1f}% -> Overall {overall:.1f}%")
        print(f"You have: {', '.join(matched_required_en) or 'None identified'}")
        print(f"Missing:  {', '.join(missing_required_en) or 'Nothing! Full match.'}")

    print("\n" + "=" * 100)


if __name__ == "__main__":
    match_resume_to_jobs()
