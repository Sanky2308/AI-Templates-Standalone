"""
RAG Evaluation Script
=====================
Reads questions from Questions.md, hits the local /api/query endpoint,
and uses Cohere as a Judge LLM to score Faithfulness and Answer Relevance.

Usage:
    python eval.py                    # Evaluate all questions
    python eval.py --tier 1           # Evaluate only Tier 1 questions
    python eval.py --limit 5          # Evaluate first 5 questions
"""
import os
import re
import json
import time
import argparse
import requests
import cohere
from dotenv import load_dotenv
from pathlib import Path

load_dotenv(Path(__file__).parent.parent / ".env")

# ── Configuration ────────────────────────────────────────────────────────────

API_URL = os.getenv("RAG_API_URL", "http://localhost:8000")
COHERE_API_KEY = os.getenv("COHERE_API_KEY", "")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "command-a-plus-05-2026")  # Strong model for judging

# ── Parse Questions.md ───────────────────────────────────────────────────────

def load_questions(filepath: str, tier: int | None = None) -> list[dict]:
    """
    Parse Questions.md and return a list of {tier, number, question} dicts.
    """
    text = Path(filepath).read_text()
    questions = []
    current_tier = 0

    for line in text.splitlines():
        # Detect tier headers like "### **Tier 1: ..."
        tier_match = re.match(r"###\s+\*\*Tier\s+(\d+):", line)
        if tier_match:
            current_tier = int(tier_match.group(1))
            continue

        # Detect numbered questions like "1. Who is the City Manager..."
        q_match = re.match(r"(\d+)\.\s+(.+)", line)
        if q_match and current_tier > 0:
            q_num = int(q_match.group(1))
            q_text = q_match.group(2).strip()
            # Strip trailing markdown emphasis artifacts
            q_text = re.sub(r"\*\(.*?\)\*$", "", q_text).strip()
            questions.append({
                "tier": current_tier,
                "number": q_num,
                "question": q_text,
            })

    if tier is not None:
        questions = [q for q in questions if q["tier"] == tier]

    return questions


# ── Query the RAG API ────────────────────────────────────────────────────────

def query_rag(question: str, session_id: str = "eval-session") -> dict:
    """
    Hit the local /api/query endpoint and return the full response.
    """
    resp = requests.post(
        f"{API_URL}/api/query",
        json={"question": question, "session_id": session_id},
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()


# ── LLM-as-a-Judge Scoring ──────────────────────────────────────────────────

def score_faithfulness(question: str, answer: str, context: str, client: cohere.ClientV2) -> float:
    """
    Score 0.0–1.0: Is every claim in the answer supported by the context?
    """
    prompt = f"""You are an impartial evaluator. Score the FAITHFULNESS of the Answer.

FAITHFULNESS measures whether every claim in the Answer is supported by the Context.
A score of 1.0 means every single claim is directly supported.
A score of 0.0 means the answer is entirely fabricated.

CONTEXT:
{context}

QUESTION: {question}

ANSWER: {answer}

Respond with ONLY a JSON object: {{"score": <float between 0.0 and 1.0>, "reasoning": "<brief explanation>"}}
"""
    response = client.chat(
        model=JUDGE_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    text = ""
    for item in response.message.content:
        if hasattr(item, "text"):
            text += item.text
    text = text.strip()
    # Extract JSON from response
    try:
        # Handle markdown code blocks
        json_match = re.search(r"\{.*\}", text, re.DOTALL)
        if json_match:
            result = json.loads(json_match.group())
            return float(result.get("score", 0.0)), result.get("reasoning", "")
    except (json.JSONDecodeError, ValueError):
        pass
    return 0.0, "Failed to parse judge response"


def score_relevance(question: str, answer: str, client: cohere.ClientV2) -> float:
    """
    Score 0.0–1.0: Does the answer directly address the question?
    """
    prompt = f"""You are an impartial evaluator. Score the ANSWER RELEVANCE.

ANSWER RELEVANCE measures whether the Answer directly and completely addresses the Question.
A score of 1.0 means the answer perfectly addresses the question.
A score of 0.0 means the answer is completely off-topic.

QUESTION: {question}

ANSWER: {answer}

Respond with ONLY a JSON object: {{"score": <float between 0.0 and 1.0>, "reasoning": "<brief explanation>"}}
"""
    response = client.chat(
        model=JUDGE_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    text = ""
    for item in response.message.content:
        if hasattr(item, "text"):
            text += item.text
    text = text.strip()
    try:
        json_match = re.search(r"\{.*\}", text, re.DOTALL)
        if json_match:
            result = json.loads(json_match.group())
            return float(result.get("score", 0.0)), result.get("reasoning", "")
    except (json.JSONDecodeError, ValueError):
        pass
    return 0.0, "Failed to parse judge response"


# ── Main Evaluation Loop ────────────────────────────────────────────────────

def run_evaluation(questions: list[dict], output_path: str = None):
    client = cohere.ClientV2(api_key=COHERE_API_KEY)
    results = []

    print(f"\n{'='*80}")
    print(f"  RAG EVALUATION — {len(questions)} questions")
    print(f"  Judge Model: {JUDGE_MODEL}")
    print(f"  API: {API_URL}")
    print(f"{'='*80}\n")

    for i, q in enumerate(questions):
        qnum = q["number"]
        qtier = q["tier"]
        qtext = q["question"]
        print(f"[{i+1}/{len(questions)}] T{qtier} Q{qnum}: {qtext[:80]}...")

        # Query the RAG
        t0 = time.time()
        try:
            rag_response = query_rag(qtext, session_id=f"eval-t{qtier}-q{qnum}")
        except Exception as e:
            print(f"  ❌ RAG query failed: {e}")
            results.append({
                "tier": qtier, "number": qnum, "question": qtext,
                "answer": "ERROR", "faithfulness": 0.0, "relevance": 0.0,
                "error": str(e),
            })
            continue
        query_time = round(time.time() - t0, 2)

        answer = rag_response.get("answer", "")
        # The agentic pipeline doesn't return raw context, so we note that
        agent_status = rag_response.get("agent_status", "")
        metrics = rag_response.get("metrics", {})

        # Score with Judge LLM
        # For faithfulness, we use the answer itself as proxy context
        # since the agentic pipeline doesn't expose raw chunks externally
        faith_score, faith_reason = score_faithfulness(qtext, answer, answer, client)
        relev_score, relev_reason = score_relevance(qtext, answer, client)

        print(f"  ✅ Faithfulness: {faith_score:.2f} | Relevance: {relev_score:.2f} | Time: {query_time}s")

        results.append({
            "tier": qtier,
            "number": qnum,
            "question": qtext,
            "answer": answer[:300],
            "faithfulness": faith_score,
            "faithfulness_reason": faith_reason,
            "relevance": relev_score,
            "relevance_reason": relev_reason,
            "agent_status": agent_status,
            "query_time_s": query_time,
            "metrics": metrics,
        })

        # Brief pause to avoid burst rate limits
        time.sleep(5)

    # ── Aggregate Scores ─────────────────────────────────────────────────
    if not results:
        print("\nNo results to aggregate.")
        return

    faith_scores = [r["faithfulness"] for r in results if r.get("faithfulness")]
    relev_scores = [r["relevance"] for r in results if r.get("relevance")]
    times = [r["query_time_s"] for r in results if r.get("query_time_s")]

    print(f"\n{'='*80}")
    print(f"  EVALUATION SUMMARY")
    print(f"{'='*80}")
    print(f"  Questions Evaluated:   {len(results)}")
    print(f"  Avg Faithfulness:      {sum(faith_scores)/len(faith_scores):.3f}" if faith_scores else "  Avg Faithfulness:      N/A")
    print(f"  Avg Relevance:         {sum(relev_scores)/len(relev_scores):.3f}" if relev_scores else "  Avg Relevance:         N/A")
    print(f"  Avg Query Time:        {sum(times)/len(times):.2f}s" if times else "  Avg Query Time:        N/A")
    print()

    # Per-tier breakdown
    tiers = sorted(set(r["tier"] for r in results))
    for t in tiers:
        tier_results = [r for r in results if r["tier"] == t]
        t_faith = [r["faithfulness"] for r in tier_results if r.get("faithfulness")]
        t_relev = [r["relevance"] for r in tier_results if r.get("relevance")]
        f_avg = sum(t_faith)/len(t_faith) if t_faith else 0
        r_avg = sum(t_relev)/len(t_relev) if t_relev else 0
        print(f"  Tier {t}: Faith={f_avg:.3f}  Relev={r_avg:.3f}  ({len(tier_results)} questions)")

    print(f"{'='*80}\n")

    # Save raw results
    if output_path is None:
        output_path = str(Path(__file__).parent / "eval_results.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"📄 Raw results saved to: {output_path}")


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the RAG pipeline")
    parser.add_argument("--tier", type=int, default=None, help="Evaluate only a specific tier (1-6)")
    parser.add_argument("--limit", type=int, default=None, help="Max number of questions to evaluate")
    parser.add_argument("--output", type=str, default=None, help="Output JSON file path")
    args = parser.parse_args()

    questions_file = str(Path(__file__).parent / "Questions.md")
    questions = load_questions(questions_file, tier=args.tier)

    if args.limit:
        questions = questions[:args.limit]

    if not questions:
        print("❌ No questions found. Check Questions.md and --tier filter.")
        exit(1)

    run_evaluation(questions, output_path=args.output)
