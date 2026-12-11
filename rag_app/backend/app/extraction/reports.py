"""Read-only discovery of completed ExtractBench report files."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def output_directory() -> Path:
    configured = os.getenv("BENCHMARK_OUTPUT_DIR")
    if configured:
        return Path(configured).resolve()
    return (Path(__file__).resolve().parents[3] / "benchmarks" / "output").resolve()


def _identifier(relative_path: str) -> str:
    return hashlib.sha256(relative_path.encode("utf-8")).hexdigest()[:20]


def _find_numeric(value: Any, names: set[str]) -> float | int | None:
    if isinstance(value, dict):
        for key, nested in value.items():
            if key.lower() in names and isinstance(nested, (int, float)) and not isinstance(nested, bool):
                return nested
        for nested in value.values():
            found = _find_numeric(nested, names)
            if found is not None:
                return found
    elif isinstance(value, list):
        for nested in value:
            found = _find_numeric(nested, names)
            if found is not None:
                return found
    return None


def _preferred_metric(raw: dict[str, Any], names: tuple[str, ...]) -> float | int | None:
    metrics = raw.get("aggregate_metrics")
    if isinstance(metrics, dict):
        for name in names:
            value = metrics.get(name)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return value
    return _find_numeric(raw, set(names))


def _aggregate_stat(raw: dict[str, Any], name: str, field: str) -> float | int | None:
    stats = raw.get("aggregate_stats")
    if not isinstance(stats, dict) or not isinstance(stats.get(name), dict):
        return None
    value = stats[name].get(field)
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _parser_and_format(pipeline: str) -> tuple[str, str]:
    parser = next((name for name in ("cohere", "llamaparse", "docling") if name in pipeline), "unknown")
    context_format = "toon" if pipeline.endswith("_toon") or "_toon_" in pipeline else "json"
    return parser, context_format


def _summary(path: Path, root: Path, include_raw: bool = False) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    relative = path.relative_to(root).as_posix()
    parts = path.relative_to(root).parts
    pipeline = parts[0] if parts else path.parent.name
    split = path.parent.name if path.parent != root / pipeline else "all"
    parser, context_format = _parser_and_format(pipeline)
    stat = path.stat()
    run_time = raw.get("completed_at")
    if not isinstance(run_time, str) or not run_time:
        run_time = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
    latency_ms = _aggregate_stat(raw, "latency_ms", "avg")
    median_latency_ms = _aggregate_stat(raw, "latency_ms", "p50")
    total_examples = _find_numeric(raw, {"total_examples", "document_count", "total_documents"})
    successful = _find_numeric(raw, {"successful"})
    result: dict[str, Any] = {
        "run_id": _identifier(relative),
        "pipeline": pipeline,
        "parser": parser,
        "context_format": context_format,
        "split": split,
        "run_time": run_time,
        "document_count": total_examples,
        "value_f1": _preferred_metric(
            raw, ("micro_extract_unified_value_f1", "avg_extract_unified_value_f1")
        ),
        "page_grounding_f1": _preferred_metric(
            raw, ("micro_extract_unified_page_f1", "avg_extract_unified_page_f1")
        ),
        "word_grounding_f1": _preferred_metric(
            raw, ("micro_extract_unified_grounded_f1", "avg_extract_unified_grounded_f1")
        ),
        "failures": _find_numeric(raw, {"failed", "failures", "failed_documents"}),
        "schema_validity_rate": (
            round(float(successful) / float(total_examples), 4)
            if successful is not None and total_examples
            else None
        ),
        "input_tokens": _aggregate_stat(raw, "input_tokens", "total"),
        "median_input_tokens": _aggregate_stat(raw, "input_tokens", "p50"),
        "latency_s": round(float(latency_ms) / 1000, 3) if latency_ms is not None else None,
        "median_latency_s": (
            round(float(median_latency_ms) / 1000, 3) if median_latency_ms is not None else None
        ),
    }
    if include_raw:
        result["raw_report"] = raw
    return result


def list_runs() -> list[dict[str, Any]]:
    root = output_directory()
    if not root.exists():
        return []
    reports = sorted(root.rglob("_evaluation_report.json"))
    runs: list[dict[str, Any]] = []
    for report in reports:
        try:
            runs.append(_summary(report.resolve(), root))
        except (OSError, ValueError, json.JSONDecodeError):
            continue
    return sorted(runs, key=lambda item: item["run_time"], reverse=True)


def get_run(run_id: str) -> dict[str, Any] | None:
    if not run_id.isalnum() or len(run_id) != 20:
        return None
    root = output_directory()
    if not root.exists():
        return None
    for report in root.rglob("_evaluation_report.json"):
        try:
            relative = report.resolve().relative_to(root).as_posix()
            if _identifier(relative) == run_id:
                return _summary(report.resolve(), root, include_raw=True)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
    return None
