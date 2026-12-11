"""Parser block normalization and versioned caching."""

from __future__ import annotations

import json
import hashlib
import time
from pathlib import Path
from typing import Any

CACHE_VERSION = 5
CACHE_VERSION_BY_PARSER = {"docling": 3, "llamaparse": 8, "cohere": 5}
BACKEND_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DATA_DIR = BACKEND_DIR / "processed_data"


def _normalise_bbox(block: dict[str, Any]) -> list[float] | None:
    """Return a normalized COCO [x, y, width, height] box when dimensions exist."""
    bbox = block.get("bbox")
    width = block.get("page_width")
    height = block.get("page_height")
    if not bbox or len(bbox) != 4 or not width or not height:
        return None

    try:
        left, top, right, bottom = (float(value) for value in bbox)
        page_width, page_height = float(width), float(height)
        if page_width <= 0 or page_height <= 0:
            return None

        box_width = abs(right - left)
        box_height = abs(bottom - top)
        x = min(left, right)
        origin = str(block.get("bbox_origin", "top-left")).lower()
        if "bottom" in origin:
            y = page_height - max(top, bottom)
        else:
            y = min(top, bottom)

        normalized_x = max(0.0, min(1.0, x / page_width))
        normalized_y = max(0.0, min(1.0, y / page_height))
        normalized_width = max(0.0, min(1.0 - normalized_x, box_width / page_width))
        normalized_height = max(0.0, min(1.0 - normalized_y, box_height / page_height))
        if normalized_width <= 0 or normalized_height <= 0:
            return None
        return [
            round(normalized_x, 6),
            round(normalized_y, 6),
            round(normalized_width, 6),
            round(normalized_height, 6),
        ]
    except (TypeError, ValueError):
        return None


def normalize_blocks(raw_blocks: list[dict[str, Any]], parser: str, source: str) -> list[dict[str, Any]]:
    """Convert every parser's output into one stable, evidence-friendly contract."""
    normalized: list[dict[str, Any]] = []
    page_counters: dict[int, int] = {}

    for raw_index, raw in enumerate(raw_blocks):
        content = str(raw.get("content", "")).strip()
        if not content:
            continue
        try:
            page = int(raw.get("page_number") or 1)
        except (TypeError, ValueError):
            page = 1
        page = max(1, page)
        page_counters[page] = page_counters.get(page, 0) + 1
        native_block_id = raw.get("native_block_id") or raw.get("block_id")
        block_id = f"p{page}-b{page_counters[page]}"
        normalized.append(
            {
                "block_id": block_id,
                "type": str(raw.get("type") or "text"),
                "label": raw.get("label"),
                "content": content,
                "html": raw.get("html"),
                "description": raw.get("description"),
                "page_number": page,
                "bbox": _normalise_bbox(raw),
                "bbox_level": raw.get("bbox_level") or (
                    str(raw.get("type") or "block") if raw.get("bbox") else "unavailable"
                ),
                "page_width": raw.get("page_width"),
                "page_height": raw.get("page_height"),
                "native_block_id": str(native_block_id) if native_block_id is not None else None,
                "parent_id": str(raw["parent_id"]) if raw.get("parent_id") is not None else None,
                "table_id": str(raw["table_id"]) if raw.get("table_id") is not None else None,
                "row_index": raw.get("row_index"),
                "column_index": raw.get("column_index"),
                "use_for_extraction": bool(raw.get("use_for_extraction", True)),
                "use_for_evidence": bool(raw.get("use_for_evidence", True)),
                "parser_warnings": raw.get("parser_warnings", []),
                "parser": parser,
                "source": source,
                "raw_index": raw_index,
            }
        )
    return normalized


def load_or_parse_blocks(
    file_path: str,
    parser: str,
    *,
    force: bool = False,
) -> tuple[list[dict[str, Any]], float, bool]:
    """Load normalized blocks from cache or parse once and save a v2 cache entry."""
    from app.ingestion.loaders.pdf import parse_pdf

    path = Path(file_path)
    file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache_version = CACHE_VERSION_BY_PARSER.get(parser, CACHE_VERSION)
    cache_path = PROCESSED_DATA_DIR / f"{file_hash}_{parser}_blocks_v{cache_version}.json"

    started = time.perf_counter()
    if cache_path.exists() and not force:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        if payload.get("cache_version") == cache_version and isinstance(payload.get("blocks"), list):
            return payload["blocks"], round(time.perf_counter() - started, 3), True

    raw_blocks = parse_pdf(str(path), parser_type=parser)
    blocks = normalize_blocks(raw_blocks, parser, path.name)
    cache_path.write_text(
        json.dumps(
            {"cache_version": cache_version, "parser": parser, "source": path.name, "blocks": blocks},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return blocks, round(time.perf_counter() - started, 3), False
