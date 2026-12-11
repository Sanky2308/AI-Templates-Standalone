# Bounding-box validation workflow

This workflow is intentionally split into implementation, visual validation, and benchmark execution. Do not run a real document until the document owner has approved sending it to the selected cloud parser and Cohere extraction service.

## What is implemented

- LlamaParse requests official granular `word`, `line`, and `cell` boxes and reads the `grounded_items` JSONL sidecar.
- UTF-8 byte spans are converted back to evidence text without corrupting Unicode.
- Cohere Parse preserves table-cell structures when the blocks response exposes cells or grounded rows.
- A cited table block is replaced by a real matching child-cell block when one exists; no box is invented.
- All accepted boxes are normalized to COCO `[x, y, width, height]` before the extraction API returns them.
- Offline utilities render boxes over PDF pages and compare two completed JSON reports.

## Approved one-document sequence

After explicit approval, use the same one-document ExtractBench input directory and schema for both runs:

```powershell
python benchmark_runner.py extract --pipeline poc_cohere_extract_json --input-dir <ONE_DOCUMENT_DIR> --output-dir <COHERE_OUTPUT_DIR> --max-concurrent 1 --force-reparse

python benchmark_runner.py extract --pipeline poc_llamaparse_extract_json --input-dir <ONE_DOCUMENT_DIR> --output-dir <LLAMA_OUTPUT_DIR> --max-concurrent 1 --force-reparse
```

Do not run the TOON variants until these JSON runs have been visually checked.

## Visual validation

Use a raw extraction response containing `field_citations`, not an ExtractBench aggregate report:

```powershell
python -m app.extraction.bbox_preview <PDF> <EXTRACTION_RESULT_JSON> <PREVIEW_OUTPUT_DIR> --max-boxes 24
```

Inspect several pages and confirm that boxes land on the cited value or the smallest real provider region containing it. Whole-table boxes must remain labelled `table`; they must not be presented as cell evidence.

## Metric comparison

```powershell
python -m app.extraction.bbox_compare <COHERE_EVALUATION_REPORT_JSON> <LLAMA_EVALUATION_REPORT_JSON>
```

The comparison reports value F1, page F1, bbox coverage, bbox IoU alignment, bbox F1, and the LlamaParse-minus-Cohere delta. Missing metrics remain `null`; they are never converted to zero.

## Gate before all four JSON/TOON pipelines

Proceed only when:

- Every returned box is inside `[0, 1]` and has positive width and height.
- Visual overlays land on the correct page and evidence region.
- Page F1 is positive for both parsers.
- Bbox coverage is positive when the provider supplies native boxes.
- Value F1 has not materially regressed.
- No TOON-to-JSON fallback occurred.
