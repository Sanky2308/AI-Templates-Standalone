"""Offline visual validation for normalized extraction evidence boxes."""

from __future__ import annotations

import json
import argparse
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


def render_evidence_overlays(
    pdf_path: str | Path,
    citations: list[dict[str, Any]],
    output_dir: str | Path,
    *,
    max_boxes: int = 24,
    max_boxes_per_page: int | None = None,
    dpi: int = 150,
) -> list[Path]:
    """Render several normalized COCO boxes over their source PDF pages.

    This helper performs no parser or model calls. It is intentionally invoked
    only after a user has approved processing the selected local document.
    """
    from pdf2image import convert_from_path
    from PIL import ImageDraw

    source = Path(pdf_path)
    destination = Path(output_dir)
    if not source.is_file() or source.suffix.lower() != ".pdf":
        raise ValueError("pdf_path must point to an existing PDF")
    if max_boxes < 1:
        raise ValueError("max_boxes must be positive")
    destination.mkdir(parents=True, exist_ok=True)

    by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)
    accepted = 0
    for citation in citations:
        bbox = citation.get("bbox")
        if not (
            isinstance(bbox, list)
            and len(bbox) == 4
            and all(isinstance(value, (int, float)) for value in bbox)
            and all(0.0 <= float(value) <= 1.0 for value in bbox)
            and float(bbox[2]) > 0
            and float(bbox[3]) > 0
            and float(bbox[0]) + float(bbox[2]) <= 1.0
            and float(bbox[1]) + float(bbox[3]) <= 1.0
        ):
            continue
        try:
            page = max(1, int(citation.get("page")))
        except (TypeError, ValueError):
            continue
        if max_boxes_per_page is not None and len(by_page[page]) >= max_boxes_per_page:
            continue
        by_page[page].append(citation)
        accepted += 1
        if accepted >= max_boxes:
            break

    rendered: list[Path] = []
    for page, page_citations in sorted(by_page.items()):
        image = convert_from_path(
            str(source), dpi=dpi, first_page=page, last_page=page
        )[0].convert("RGB")
        draw = ImageDraw.Draw(image)
        for index, citation in enumerate(page_citations, start=1):
            x, y, width, height = (float(value) for value in citation["bbox"])
            left, top = x * image.width, y * image.height
            right, bottom = (x + width) * image.width, (y + height) * image.height
            color = (220, 38, 38)
            draw.rectangle((left, top, right, bottom), outline=color, width=4)
            label = f"{index}: {citation.get('field_path', 'field')}"
            draw.text((left + 3, max(0, top - 16)), label[:90], fill=color)
        output = destination / f"page-{page:04d}-evidence.png"
        image.save(output)
        rendered.append(output)
    return rendered


def load_citations(result_path: str | Path) -> list[dict[str, Any]]:
    path = Path(result_path)
    try:
        content = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        # ExtractBench may write artifacts using the active Windows code page.
        # Decode that legacy output without losing typographic punctuation.
        content = path.read_text(encoding="cp1252")
    payload = json.loads(content)
    if isinstance(payload, dict):
        for candidate in (
            payload,
            payload.get("output"),
            payload.get("raw_output"),
        ):
            if isinstance(candidate, dict) and isinstance(
                candidate.get("field_citations"), list
            ):
                return candidate["field_citations"]
    raise ValueError(
        "Result JSON must contain a field_citations array directly or in "
        "ExtractBench output/raw_output"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Render extraction evidence boxes over a PDF")
    parser.add_argument("pdf", type=Path)
    parser.add_argument("result_json", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--max-boxes", type=int, default=24)
    parser.add_argument("--max-boxes-per-page", type=int)
    parser.add_argument(
        "--field-pattern",
        help="Only render citations whose field_path matches this regular expression",
    )
    parser.add_argument(
        "--pages",
        help="Optional comma-separated one-based page numbers",
    )
    parser.add_argument(
        "--bbox-levels",
        help="Optional comma-separated bbox levels such as cell,row",
    )
    args = parser.parse_args()
    citations = load_citations(args.result_json)
    if args.field_pattern:
        pattern = re.compile(args.field_pattern)
        citations = [
            citation
            for citation in citations
            if pattern.search(str(citation.get("field_path", "")))
        ]
    if args.pages:
        pages = {int(value.strip()) for value in args.pages.split(",") if value.strip()}
        citations = [citation for citation in citations if citation.get("page") in pages]
    if args.bbox_levels:
        levels = {value.strip() for value in args.bbox_levels.split(",") if value.strip()}
        citations = [
            citation for citation in citations if citation.get("bbox_level") in levels
        ]
    paths = render_evidence_overlays(
        args.pdf,
        citations,
        args.output_dir,
        max_boxes=args.max_boxes,
        max_boxes_per_page=args.max_boxes_per_page,
    )
    print(json.dumps([str(path) for path in paths], indent=2))


if __name__ == "__main__":
    main()
