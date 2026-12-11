"""Normalize page-aware LlamaParse results without guessing page boundaries."""

from __future__ import annotations

import json
from typing import Any

from app.extraction.geometry import coordinate_page_size, geometry, page_size


def _item_text(item: dict[str, Any]) -> str:
    for key in ("md", "markdown", "csv", "html", "value", "text", "content"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _span_text(source: str, span: Any) -> str:
    """Slice LlamaParse UTF-8 byte offsets without corrupting Unicode."""
    if not (
        isinstance(span, (list, tuple))
        and len(span) == 2
        and all(isinstance(value, int) for value in span)
    ):
        return ""
    start, end = span
    encoded = source.encode("utf-8")
    if start < 0 or end <= start or end > len(encoded):
        return ""
    try:
        return encoded[start:end].decode("utf-8").strip()
    except UnicodeDecodeError:
        return ""


def _spatial_block(
    *,
    content: str,
    block_type: str,
    page_number: int,
    page_width: float | None,
    page_height: float | None,
    source: str,
    native_id: str,
    bbox_value: Any,
    bbox_level: str,
    parent_id: str | None = None,
    description: str | None = None,
    table_id: str | None = None,
    row_index: int | None = None,
    column_index: int | None = None,
    use_for_extraction: bool = True,
    use_for_evidence: bool = True,
) -> dict[str, Any] | None:
    content = content.strip()
    if not content:
        return None
    bbox, bbox_origin = geometry({"bbox": bbox_value})
    block_width, block_height = coordinate_page_size(bbox, page_width, page_height)
    return {
        "type": block_type,
        "content": content,
        "description": description,
        "page_number": page_number,
        "page_width": block_width,
        "page_height": block_height,
        "bbox": bbox,
        "bbox_origin": bbox_origin,
        "bbox_level": bbox_level if bbox else "unavailable",
        "native_block_id": native_id,
        "parent_id": parent_id,
        "table_id": table_id,
        "row_index": row_index,
        "column_index": column_index,
        "use_for_extraction": use_for_extraction,
        "use_for_evidence": use_for_evidence,
        "source": source,
    }


def _granular_item_blocks(
    item: dict[str, Any],
    *,
    page_number: int,
    page_width: float | None,
    page_height: float | None,
    source: str,
    item_index: int,
    span_source: str | None = None,
) -> list[dict[str, Any]]:
    content = _item_text(item)
    native_id = str(item.get("id") or item.get("item_id") or f"p{page_number}-item{item_index + 1}")
    grounding = item.get("grounding")
    evidence_blocks: list[dict[str, Any]] = []
    semantic_blocks: list[dict[str, Any]] = []

    item_rows = item.get("rows") if isinstance(item.get("rows"), list) else None

    if isinstance(grounding, dict):
        rows = grounding.get("rows")
        if isinstance(rows, list):
            row_values: list[list[str]] = []
            for row_index, row in enumerate(rows):
                if not isinstance(row, list):
                    continue
                values: list[str] = []
                for column_index, cell in enumerate(row):
                    if not isinstance(cell, dict):
                        values.append("")
                        continue
                    
                    cell_text = ""
                    if item_rows and row_index < len(item_rows) and isinstance(item_rows[row_index], list) and column_index < len(item_rows[row_index]):
                        cell_text_candidate = item_rows[row_index][column_index]
                        if isinstance(cell_text_candidate, str):
                            cell_text = cell_text_candidate
                    
                    if not cell_text:
                        cell_text = _item_text(cell) or _span_text(
                            span_source or content, cell.get("span")
                        )
                    values.append(cell_text)
                    block = _spatial_block(
                        content=cell_text,
                        block_type="table_cell",
                        page_number=page_number,
                        page_width=page_width,
                        page_height=page_height,
                        source=source,
                        native_id=f"{native_id}-r{row_index + 1}c{column_index + 1}",
                        bbox_value=cell.get("bbox"),
                        bbox_level="cell",
                        parent_id=f"{native_id}-row{row_index + 1}",
                        table_id=native_id,
                        row_index=row_index,
                        column_index=column_index,
                        use_for_extraction=False,
                        use_for_evidence=True,
                        description=f"table cell row={row_index} column={column_index}",
                    )
                    if block:
                        evidence_blocks.append(block)
                if values:
                    row_values.append(values)

            if row_values:
                md_lines = []
                if len(row_values) > 0:
                    sanitized_headers = [v.replace("|", "\\|").replace("\n", "<br>") for v in row_values[0]]
                    md_lines.append("| " + " | ".join(sanitized_headers) + " |")
                    md_lines.append("|" + "|".join(["---"] * len(row_values[0])) + "|")
                    for values in row_values[1:]:
                        sanitized_values = [v.replace("|", "\\|").replace("\n", "<br>") for v in values]
                        md_lines.append("| " + " | ".join(sanitized_values) + " |")
                md_content = "\n".join(md_lines)
                
                block = _spatial_block(
                    content=md_content,
                    block_type="table",
                    page_number=page_number,
                    page_width=page_width,
                    page_height=page_height,
                    source=source,
                    native_id=native_id,
                    bbox_value=item.get("bbox"),
                    bbox_level="table",
                    parent_id=None,
                    table_id=native_id,
                    use_for_extraction=True,
                    use_for_evidence=True,
                    description="table",
                )
                if block:
                    semantic_blocks.append(block)
                return semantic_blocks + evidence_blocks

        lines = grounding.get("lines")
        if isinstance(lines, list):
            for line_index, line in enumerate(lines):
                if not isinstance(line, dict):
                    continue
                line_text = _item_text(line) or _span_text(
                    span_source or content, line.get("span")
                )
                block = _spatial_block(
                    content=line_text,
                    block_type="text",
                    page_number=page_number,
                    page_width=page_width,
                    page_height=page_height,
                    source=source,
                    native_id=f"{native_id}-line{line_index + 1}",
                    bbox_value=line.get("bbox"),
                    bbox_level="line",
                    parent_id=native_id,
                    use_for_extraction=False,
                    use_for_evidence=True,
                )
                if block:
                    evidence_blocks.append(block)

    item_type = str(item.get("type") or "text").lower()
    block = _spatial_block(
        content=content,
        block_type="table" if item_type == "table" else "text",
        page_number=page_number,
        page_width=page_width,
        page_height=page_height,
        source=source,
        native_id=native_id,
        bbox_value=item.get("bbox") or item.get("bounding_box"),
        bbox_level="table" if item_type == "table" else "block",
        parent_id=str(item.get("parent_id")) if item.get("parent_id") is not None else None,
    )
    return ([block] if block else []) + evidence_blocks


def _page_markdown(page: dict[str, Any]) -> str:
    """Return the best available Markdown/text representation for one page."""
    for key in ("md", "markdown", "text"):
        value = page.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    item_parts: list[str] = []
    for item in page.get("items") or []:
        if not isinstance(item, dict):
            continue
        value = _item_text(item)
        if value:
            item_parts.append(value)
    return "\n\n".join(item_parts)


def blocks_from_structured_result(payload: dict[str, Any], source: str) -> list[dict[str, Any]]:
    """Convert inline LlamaParse items into evidence blocks with real boxes."""
    pages = payload.get("pages")
    if not isinstance(pages, list) and isinstance(payload.get("items"), dict):
        pages = payload["items"].get("pages")
    if not isinstance(pages, list):
        return []

    blocks: list[dict[str, Any]] = []
    for index, page in enumerate(pages):
        if not isinstance(page, dict) or page.get("success") is False:
            continue
        raw_page_number = page.get("page_number", page.get("page", index + 1))
        try:
            page_number = max(1, int(raw_page_number))
        except (TypeError, ValueError):
            page_number = index + 1
        page_width, page_height = page_size(page)
        page_blocks: list[dict[str, Any]] = []
        page_span_source = next(
            (
                str(page[key])
                for key in ("md", "markdown", "text")
                if isinstance(page.get(key), str) and page[key].strip()
            ),
            None,
        )
        items = page.get("items")
        if isinstance(items, list):
            for item_index, item in enumerate(items):
                if isinstance(item, dict):
                    page_blocks.extend(
                        _granular_item_blocks(
                            item,
                            page_number=page_number,
                            page_width=page_width,
                            page_height=page_height,
                            source=source,
                            item_index=item_index,
                            span_source=page_span_source,
                        )
                    )
        if page_blocks:
            blocks.extend(page_blocks)
            continue

        content = _page_markdown(page)
        if not content:
            continue
        blocks.append(
            {
                "type": "text",
                "content": content,
                "page_number": page_number,
                "page_width": page_width,
                "page_height": page_height,
                "bbox_level": "unavailable",
                "source": source,
            }
        )
    return blocks


def blocks_from_grounded_jsonl(payload: str, source: str) -> list[dict[str, Any]]:
    """Parse the official grounded-items JSONL sidecar into cell/line blocks."""
    pages: list[dict[str, Any]] = []
    for line_number, line in enumerate(payload.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            page = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid grounded-items JSONL on line {line_number}") from exc
        if isinstance(page, dict):
            pages.append(page)
    return blocks_from_structured_result({"pages": pages}, source)


def block_from_full_markdown(markdown: str, source: str) -> list[dict[str, Any]]:
    """Safely retain legacy full-document Markdown when pages are unavailable.

    Markdown horizontal rules and table header separators commonly contain
    ``---``. They must never be interpreted as page delimiters.
    """
    content = markdown.strip()
    if not content:
        return []
    return [
        {
            "type": "text",
            "content": content,
            "page_number": 1,
            "bbox_level": "unavailable",
            "source": source,
        }
    ]
