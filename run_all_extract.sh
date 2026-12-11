#!/bin/bash
cd "/Users/sarthakkapaliya/Projects/2026 AI/The-AI-Templates"
for pipeline in poc_llamaparse_extract_json poc_llamaparse_extract_toon poc_docling_extract_json poc_docling_extract_toon; do
    echo "Running extractbench for $pipeline"
    ExtractBench/.venv/bin/python rag_app/benchmark_runner.py extract \
        --pipeline "$pipeline" \
        --output-dir rag_app/benchmarks_output/extract \
        --test
done
