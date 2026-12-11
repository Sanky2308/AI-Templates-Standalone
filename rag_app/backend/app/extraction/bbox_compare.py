"""Compare grounding metrics from two completed ExtractBench reports."""

from __future__ import annotations

import json
import argparse
from pathlib import Path
from typing import Any


METRIC_ALIASES = {
    "value_f1": (
        "avg_extract_unified_value_f1",
        "micro_value_f1",
        "value_f1",
        "avg_value_f1",
    ),
    "page_f1": (
        "avg_extract_unified_page_f1",
        "micro_page_f1",
        "page_f1",
        "avg_page_f1",
    ),
    "bbox_f1": ("micro_bbox_f1", "bounding_box_f1", "bbox_f1", "avg_bbox_f1"),
    "bbox_coverage": (
        "extract_evidence_bbox_coverage",
        "bbox_coverage",
        "avg_extract_evidence_bbox_coverage",
    ),
    "bbox_iou_alignment": (
        "extract_evidence_bbox_iou_alignment",
        "avg_extract_evidence_bbox_IOU_alignment",
        "bbox_iou_alignment",
        "avg_extract_evidence_bbox_iou_alignment",
    ),
}


def _find_number(value: Any, names: tuple[str, ...]) -> float | None:
    if isinstance(value, dict):
        for name in names:
            candidate = value.get(name)
            if isinstance(candidate, (int, float)) and not isinstance(candidate, bool):
                return float(candidate)
        for nested in value.values():
            found = _find_number(nested, names)
            if found is not None:
                return found
    elif isinstance(value, list):
        for nested in value:
            found = _find_number(nested, names)
            if found is not None:
                return found
    return None


def load_grounding_metrics(report_path: str | Path) -> dict[str, float | None]:
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    return {
        metric: _find_number(report, aliases)
        for metric, aliases in METRIC_ALIASES.items()
    }


def compare_grounding_reports(
    cohere_report: str | Path, llama_report: str | Path
) -> list[dict[str, float | str | None]]:
    """Return a compact Cohere-versus-Llama metric/delta table."""
    cohere = load_grounding_metrics(cohere_report)
    llama = load_grounding_metrics(llama_report)
    rows: list[dict[str, float | str | None]] = []
    for metric in METRIC_ALIASES:
        left, right = cohere[metric], llama[metric]
        rows.append(
            {
                "metric": metric,
                "cohere": left,
                "llamaparse": right,
                "llamaparse_minus_cohere": (
                    round(right - left, 6) if left is not None and right is not None else None
                ),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Cohere and LlamaParse bbox metrics")
    parser.add_argument("cohere_report", type=Path)
    parser.add_argument("llama_report", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare_grounding_reports(args.cohere_report, args.llama_report), indent=2))


if __name__ == "__main__":
    main()
