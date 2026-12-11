# Wyoming ExtractBench JSON vs TOON results

These reports compare all six parser/format combinations on the same ten-page
`real_wyo_Goshen_2024` ExtractBench document. Every run completed successfully,
used a fresh parser invocation, and had formatting repair disabled on the
successful path. The TOON runs report `context_format_used=toon`; they did not
fall back to JSON.

| Pipeline | Value F1 | Accuracy | Row count ratio | Page F1 | BBox coverage | BBox IoU | Input tokens | Output tokens | Total time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Cohere JSON | 0.9142 | 0.9773 | 1.0000 | 0.4717 | 0.7497 | 0.0009 | 3,534 | 7,626 | 303.014 |
| Cohere TOON | 0.9142 | 0.9741 | 1.0000 | 0.4734 | 0.7528 | 0.0009 | 3,196 | 7,515 | 315.717 |
| LlamaParse JSON | 0.9400 | 0.9888 | 1.0000 | 0.3445 | 0.8586 | 0.1617 | 4,345 | 8,840 | 312.948 |
| LlamaParse TOON | 0.9125 | 0.9721 | 1.0000 | 0.3098 | 0.8433 | 0.1579 | 3,711 | 7,744 | 313.597 |
| Docling JSON | 0.8706 | 0.9051 | 0.9333 | 0.0000 | 0.0000 | 0.0000 | 11,247 | 9,816 | 350.826 |
| Docling TOON | 0.8989 | 0.9112 | 0.9333 | 0.0000 | 0.0000 | 0.0000 | 10,983 | 8,751 | 384.717 |

## TOON deltas

| Parser | Input-token reduction | Value F1 change | Page F1 change |
|---|---:|---:|---:|
| Cohere | 9.6% | 0.0000 | +0.0018 |
| LlamaParse | 14.6% | -0.0274 | -0.0347 |
| Docling | 2.3% | +0.0284 | unavailable |

This is a one-document diagnostic result, not a general parser ranking. Docling
used local Tesseract CLI OCR, but the current extraction service does not enable
the enhanced field-citation mapping path for Docling. Its page and bounding-box
zeros therefore mean "no mapped evidence was returned," not "OCR extracted no
data." Confidence metrics are also unsupported and should not be interpreted as
zero-quality confidence.

Each pipeline directory contains:

- `evaluation_report_detailed.html`: interactive detailed report.
- `evaluation_report.md`: compact aggregate report.
- `evaluation_results.csv`: authoritative per-document metrics.

The source PDF, raw model responses, caches, environment files, and credentials
are intentionally excluded.
