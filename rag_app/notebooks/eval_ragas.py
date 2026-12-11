import os
import sys
import csv
import json
from pathlib import Path
import requests
import pandas as pd
from datasets import Dataset
from unittest.mock import MagicMock

# --- HOTFIX for Ragas 0.1.x bug with newer Langchain ---
# Ragas has a hardcoded import for VertexAI which was removed in newer Langchain versions.
# We don't use VertexAI, so we just mock the module to prevent the import crash.
sys.modules["langchain_community.chat_models.vertexai"] = MagicMock()
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from langchain_cohere import ChatCohere, CohereEmbeddings
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "../.env"))

# Initialize Cohere models for RAGAS evaluation
cohere_api_key = os.getenv("COHERE_API_KEY")
if not cohere_api_key:
    raise ValueError("COHERE_API_KEY environment variable is missing.")

evaluator_llm = ChatCohere(model="command-a-plus-05-2026", temperature=0)
evaluator_embeddings = CohereEmbeddings(model="embed-english-v3.0")

def load_questions(csv_path: str):
    questions = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get('answerable', 'True').lower() == 'true':
                questions.append({
                    "question": row["question"],
                    "ground_truth": row["ground_truth"],
                })
    return questions

def run_compare(questions_batch: list[str]):
    url = "http://localhost:8000/api/compare"
    payload = {"questions": questions_batch}
    resp = requests.post(url, json=payload)
    resp.raise_for_status()
    return resp.json()["results"]

def main():
    csv_path = Path(__file__).with_name("Questions.csv")
    questions_data = load_questions(csv_path)
    
    # We will just evaluate the first 1 for speed and API rate limits
    test_set = questions_data[:1]
    questions = [q["question"] for q in test_set]
    
    print(f"Running /api/compare for {len(questions)} questions...")
    results = run_compare(questions)
    
    parsers = ["cohere", "llamaparse", "docling"]
    eval_datasets = {p: {"question": [], "answer": [], "contexts": [], "ground_truth": []} for p in parsers}
    
    for i, res in enumerate(results):
        gt = test_set[i]["ground_truth"]
        q = test_set[i]["question"]
        for p in parsers:
            ans = res[p]["answer"]
            # Extract content from sources
            contexts = [src["source"] for src in res[p].get("sources", [])]
            
            eval_datasets[p]["question"].append(q)
            eval_datasets[p]["answer"].append(ans)
            eval_datasets[p]["contexts"].append(contexts)
            eval_datasets[p]["ground_truth"].append(gt)

    metrics = [
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
    ]

    for p in parsers:
        print(f"\n--- Evaluating parser: {p} ---")
        dataset = Dataset.from_dict(eval_datasets[p])
        score = evaluate(
            dataset=dataset,
            metrics=metrics,
            llm=evaluator_llm,
            embeddings=evaluator_embeddings,
        )
        print(f"Results for {p}:")
        print(score.to_pandas())

if __name__ == "__main__":
    main()
