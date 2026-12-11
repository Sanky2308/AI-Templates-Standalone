# ParseBench three-parser results

These reports compare Cohere Parse, LlamaParse, and Docling on the same three
ParseBench table documents. All nine parser-document executions completed
successfully.

| Parser | GriTS content | GriTS composite | Structural consistency | Record match | Perfect record match | Average latency |
|---|---:|---:|---:|---:|---:|---:|
| Cohere Parse | 0.9738 | 0.7786 | 1.0000 | 0.5833 | 0.3333 | 8.26 s |
| LlamaParse | 0.9800 | 0.8233 | 1.0000 | 0.6667 | 0.6667 | 43.95 s |
| Docling | 0.7511 | 0.7089 | 1.0000 | 0.6667 | 0.6667 | 14.36 s |

LlamaParse produced the highest aggregate structural scores and tied Docling on
record matching, but it was substantially slower. Cohere was fastest. Docling
matched two of the three tables perfectly, while its aggregate GriTS score was
reduced by one weak document.

This is a three-document diagnostic comparison, not a general parser ranking.
Each pipeline directory contains:

- `evaluation_report_detailed.html`: interactive detailed report.
- `evaluation_report.md`: compact aggregate report.
- `evaluation_results.csv`: authoritative per-document metrics.

Source documents, raw parser responses, caches, environment files, and
credentials are intentionally excluded.
