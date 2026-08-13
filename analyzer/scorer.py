from sentence_transformers import SentenceTransformer, util
from analyzer.extractor import extract_known_skills

_model = None


def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer('all-MiniLM-L6-v2')
    return _model


def semantic_similarity(candidate_answer, jd_text):
    model = get_model()
    embeddings = model.encode([candidate_answer, jd_text])
    similarity = util.cos_sim(embeddings[0], embeddings[1])
    return float(similarity[0][0]) * 100


def evaluate_candidate_answer(answer, required_skills, jd_text):
    matched_skills = extract_known_skills(answer, required_skills)
    coverage_pct = (len(matched_skills) / len(required_skills)) * 100 if required_skills else 0
    similarity_pct = semantic_similarity(answer, jd_text)
    completeness_pct = coverage_pct  # same basis as coverage here

    overall = (coverage_pct * 0.35) + (similarity_pct * 0.4) + (completeness_pct * 0.25)

    return {
        "matched_skills": matched_skills,
        "missing_skills": [s for s in required_skills if s not in matched_skills],
        "coverage": round(coverage_pct, 1),
        "logical_strength": round(similarity_pct, 1),
        "completeness": round(completeness_pct, 1),
        "overall_score": round(overall, 1),
    }


def evaluate_qa_list(qa_list, required_skills, jd_text):
    """
    qa_list: list of dicts like {"question": "...", "answer": "..."}
    Returns per-question results plus an averaged overall result for the candidate.
    """
    per_question_results = []
    for qa in qa_list:
        result = evaluate_candidate_answer(qa["answer"], required_skills, jd_text)
        result["question"] = qa["question"]
        result["answer"] = qa["answer"]
        per_question_results.append(result)

    if per_question_results:
        avg_coverage = sum(r["coverage"] for r in per_question_results) / len(per_question_results)
        avg_logical = sum(r["logical_strength"] for r in per_question_results) / len(per_question_results)
        avg_completeness = sum(r["completeness"] for r in per_question_results) / len(per_question_results)
        avg_overall = sum(r["overall_score"] for r in per_question_results) / len(per_question_results)
    else:
        avg_coverage = avg_logical = avg_completeness = avg_overall = 0

    return {
        "per_question": per_question_results,
        "coverage": round(avg_coverage, 1),
        "logical_strength": round(avg_logical, 1),
        "completeness": round(avg_completeness, 1),
        "overall_score": round(avg_overall, 1),
    }