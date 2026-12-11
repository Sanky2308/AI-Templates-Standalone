import base64
import re
import time
import os
import requests
import threading
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import TypedDict, Protocol



import logfire
from app.config import settings
from app.extraction.geometry import coordinate_page_size as _coordinate_page_size
from app.extraction.geometry import geometry as _geometry
from app.extraction.geometry import page_size as _page_size
from app.extraction.geometry import read_value as _read
from app.ingestion.loaders.llamaparse_pages import (
    blocks_from_grounded_jsonl,
    blocks_from_structured_result,
)

def html_table_to_markdown(html: str) -> str:
    from bs4 import BeautifulSoup
    try:
        soup = BeautifulSoup(html, "html.parser")
        rows = soup.find_all("tr")
        if not rows:
            return ""
        
        md_rows = []
        for i, row in enumerate(rows):
            cells = row.find_all(["th", "td"])
            row_text = "| " + " | ".join(c.get_text(separator=" ", strip=True).replace("|", "\\|") for c in cells) + " |"
            md_rows.append(row_text)
            
            if i == 0:
                sep = "| " + " | ".join("---" for _ in cells) + " |"
                md_rows.append(sep)
                
        return "\n".join(md_rows)
    except Exception:
        return html

# Prevent Apple Silicon MPS float64 incompatibility (RT-DETR layout model)
os.environ["DOCLING_DEVICE"] = "cpu"

class Block(TypedDict, total=False):
    type: str
    content: str
    page_number: int | None
    source: str
    bbox: list[float] | None
    bbox_origin: str | None
    page_width: float | None
    page_height: float | None
    description: str | None
    native_block_id: str | None
    parent_id: str | None
    table_id: str | None
    row_index: int | None
    column_index: int | None
    use_for_extraction: bool
    use_for_evidence: bool
    bbox_level: str | None
    parser_warnings: list[str]

class ParserProtocol(Protocol):
    name: str
    def parse(self, pdf_path: str) -> list[Block]: ...


def _table_cell_blocks(
    table: object,
    *,
    page_number: int,
    page_width: float | None,
    page_height: float | None,
    source: str,
    parent_id: object = None,
    provider_block: object = None,
) -> list[Block]:
    """Preserve provider-native table cells when a parser exposes them."""
    indexed_cells: list[tuple[object, int | None, int | None]] = []

    def add_cells(value: object) -> None:
        if isinstance(value, dict):
            value = list(value.values())
        if isinstance(value, (list, tuple)):
            indexed_cells.extend((cell, None, None) for cell in value if cell is not None)

    def add_rows(rows: object) -> None:
        if isinstance(rows, (list, tuple)):
            for row_index, row_cells in enumerate(rows):
                if isinstance(row_cells, dict):
                    nested_cells = _read(row_cells, "cells") or _read(row_cells, "table_cells")
                    if isinstance(nested_cells, dict):
                        nested_cells = list(nested_cells.values())
                    row_cells = nested_cells
                if not isinstance(row_cells, (list, tuple)):
                    continue
                indexed_cells.extend(
                    (cell, row_index, column_index)
                    for column_index, cell in enumerate(row_cells)
                    if cell is not None
                )

    for container in (table, provider_block):
        if container is None:
            continue
        add_cells(_read(container, "cells"))
        add_cells(_read(container, "table_cells"))
        add_rows(_read(container, "rows"))
        grounding = _read(container, "grounding")
        if grounding is not None:
            add_cells(_read(grounding, "cells"))
            add_cells(_read(grounding, "table_cells"))
            add_rows(_read(grounding, "rows"))
    if not indexed_cells:
        return []
    blocks: list[Block] = []
    seen: set[tuple[str, object, object, str]] = set()
    table_text = str(_read(table, "md") or _read(table, "markdown") or "")
    for index, (cell, inferred_row, inferred_column) in enumerate(indexed_cells):
        content = (
            _read(cell, "content")
            or _read(cell, "text")
            or _read(cell, "value")
            or _read(cell, "md")
        )
        span = _read(cell, "span")
        if not content and table_text and isinstance(span, (list, tuple)) and len(span) == 2:
            encoded = table_text.encode("utf-8")
            try:
                content = encoded[int(span[0]):int(span[1])].decode("utf-8")
            except (TypeError, ValueError, UnicodeDecodeError):
                content = None
        if isinstance(content, dict):
            content = content.get("content") or content.get("text")
        content = str(content or "").strip()
        if not content:
            continue
        row = _read(cell, "row", _read(cell, "row_index", inferred_row))
        column = _read(cell, "column", _read(cell, "column_index", inferred_column))
        bbox, bbox_origin = _geometry(cell)
        cell_page_width, cell_page_height = _coordinate_page_size(
            bbox, page_width, page_height
        )
        native_id = _read(cell, "id") or _read(cell, "cell_id") or f"cell-{index + 1}"
        marker = (content, row, column, repr(bbox))
        if marker in seen:
            continue
        seen.add(marker)
        blocks.append(
            {
                "type": "table_cell",
                "content": content,
                "description": f"table cell row={row} column={column}",
                "page_number": page_number,
                "source": source,
                "native_block_id": str(native_id),
                "parent_id": str(parent_id) if parent_id is not None else None,
                "table_id": str(parent_id) if parent_id is not None else None,
                "row_index": row,
                "column_index": column,
                "use_for_extraction": False,
                "use_for_evidence": True,
                "bbox": bbox,
                "bbox_origin": bbox_origin,
                "bbox_level": "cell",
                "page_width": cell_page_width,
                "page_height": cell_page_height,
            }
        )
    return blocks


class CohereParseParser:
    name = "cohere"

    def __init__(self):
        self.dpi = 150
        self.parse_workers = int(os.getenv("COHERE_PARSE_WORKERS", "5"))
        self.parse_timeout_s = float(os.getenv("COHERE_PARSE_TIMEOUT_S", "180"))
        self.parse_model = "parse-v5.0"

    @staticmethod
    def _to_data_uri(page) -> str:
        from PIL import Image
        buf = BytesIO()
        IMG_MAX_SIZE = 1536
        page.thumbnail((IMG_MAX_SIZE, IMG_MAX_SIZE), Image.Resampling.LANCZOS)
        if page.mode != "RGB":
            page = page.convert("RGB")
        page.save(buf, format="WEBP", quality=90)
        return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()

    def _parse_page(self, pdf_path: str, page_num: int):
        from pdf2image import convert_from_path
        page = convert_from_path(pdf_path, dpi=self.dpi,
                                 first_page=page_num, last_page=page_num)[0]
        uri = self._to_data_uri(page)
        image_size = (float(page.width), float(page.height))
        page.close()

        resp = {}
        for attempt in range(3):
            try:
                response = requests.post(
                    "https://api.cohere.com/v2/parse",
                    headers={
                        "Authorization": f"Bearer {settings.COHERE_API_KEY}",
                        "Content-Type": "application/json"
                    },
                    json={
                        "model": self.parse_model,
                        "document": {
                            "type": "image_url",
                            "image_url": uri
                        },
                        "output_format": "blocks"
                    },
                    timeout=self.parse_timeout_s
                )
                if response.status_code == 429:
                    time.sleep(int(response.headers.get("Retry-After", 5)))
                    continue
                response.raise_for_status()
                resp = response.json()
                break
            except requests.exceptions.RequestException as e:
                if attempt == 2:
                    raise e
                time.sleep(2 ** attempt)

        blocks = []
        for pp in resp.get("pages", []):
            page_width, page_height = _page_size(pp, image_size)
            for block_index, b in enumerate(pp.get("blocks", [])):
                b_type = b.get("type")
                bbox, bbox_origin = _geometry(b)
                native_id = b.get("id") or b.get("block_id") or f"p{page_num}-block{block_index + 1}"
                if b_type == "text":
                    text_obj = b.get("text", {})
                    if bbox is None:
                        bbox, bbox_origin = _geometry(text_obj)
                    block_width, block_height = _coordinate_page_size(
                        bbox, page_width, page_height
                    )
                    content = (
                        text_obj.get("content", "")
                        if isinstance(text_obj, dict)
                        else str(text_obj or "")
                    ).strip()
                    if content:
                        blocks.append({"type": "text", "content": content,
                                       "page_number": page_num, "source": pdf_path,
                                       "native_block_id": native_id,
                                       "use_for_extraction": True,
                                       "use_for_evidence": True,
                                       "bbox": bbox, "bbox_origin": bbox_origin,
                                       "bbox_level": "block",
                                       "page_width": block_width, "page_height": block_height})
                elif b_type == "table":
                    table_obj = b.get("table", {})
                    if isinstance(table_obj, dict):
                        if bbox is None:
                            bbox, bbox_origin = _geometry(table_obj)
                        block_width, block_height = _coordinate_page_size(
                            bbox, page_width, page_height
                        )
                        desc = table_obj.get("description", "")
                        html = table_obj.get("html", "")
                        md_table = html_table_to_markdown(html) if html else ""
                        
                        content = md_table
                        blocks.append({"type": "table",
                                       "content": content.strip(),
                                       "html": html,
                                       "description": desc,
                                       "page_number": page_num, "source": pdf_path,
                                       "native_block_id": native_id,
                                       "table_id": native_id,
                                       "use_for_extraction": True,
                                       "use_for_evidence": True,
                                       "bbox": bbox, "bbox_origin": bbox_origin,
                                       "bbox_level": "table",
                                       "page_width": block_width, "page_height": block_height})
                        blocks.extend(
                            _table_cell_blocks(
                                table_obj,
                                page_number=page_num,
                                page_width=page_width,
                                page_height=page_height,
                                source=pdf_path,
                                parent_id=native_id,
                                provider_block=b,
                            )
                        )
                elif b_type == "image":
                    img_obj = b.get("image", {})
                    if isinstance(img_obj, dict):
                        if bbox is None:
                            bbox, bbox_origin = _geometry(img_obj)
                        desc = img_obj.get("description", "").strip()
                        if desc:
                            blocks.append({
                                "type": "picture",
                                "content": f"[Picture: {desc}]",
                                "page_number": page_num,
                                "source": pdf_path,
                                "native_block_id": native_id,
                                "use_for_extraction": True,
                                "use_for_evidence": True,
                                "bbox": bbox, "bbox_origin": bbox_origin,
                                "bbox_level": "block",
                                "page_width": page_width, "page_height": page_height
                            })
        return page_num, blocks

    def parse(self, pdf_path: str) -> list:
        from pdf2image import pdfinfo_from_path
        total = pdfinfo_from_path(pdf_path)["Pages"]
        logfire.info(f"[{self.name}] parsing {total} pages, {self.parse_workers} workers")
        results: dict[int, list[Block]] = {}
        failed_pages: dict[int, str] = {}
        with ThreadPoolExecutor(max_workers=self.parse_workers) as ex:
            futs = {ex.submit(self._parse_page, pdf_path, p): p for p in range(1, total + 1)}
            for fut in as_completed(futs):
                p_num = futs[fut]
                try:
                    p, blocks = fut.result()
                    if blocks:
                        results[p] = blocks
                        logfire.info(f"[{self.name}] p{p_num} finished ({len(blocks)} blocks)")
                    else:
                        failed_pages[p_num] = "no usable blocks"
                except Exception as e:
                    failed_pages[p_num] = str(e)
                    logfire.error(f"[{self.name}] p{p_num} failed: {e}")

        # Retry only failed or empty pages; never re-submit successful pages.
        final_errors: list[str] = []
        for page_num in sorted(failed_pages):
            try:
                page, blocks = self._parse_page(pdf_path, page_num)
                if not blocks:
                    raise RuntimeError("no usable blocks after page retry")
                results[page] = blocks
                logfire.info(f"[{self.name}] p{page_num} retry finished ({len(blocks)} blocks)")
            except Exception as exc:
                final_errors.append(f"p{page_num}: {exc}")
                logfire.error(f"[{self.name}] p{page_num} retry failed: {exc}")

        if not results:
            example = final_errors[0] if final_errors else "no usable blocks"
            raise RuntimeError(f"All {total} pages failed to parse. Example error: {example}")
        ordered_blocks = [block for page in sorted(results) for block in results[page]]
        if final_errors:
            ordered_blocks[0]["parser_warnings"] = final_errors
        return ordered_blocks


class LlamaParseParser:
    name = "llamaparse"

    def parse(self, pdf_path: str) -> list:
        from llama_cloud import LlamaCloud

        logfire.info(f"[{self.name}] parsing {pdf_path} with granular grounded items")
        client = LlamaCloud(api_key=settings.LLAMA_CLOUD_API_KEY)
        uploaded = client.files.create(file=pdf_path, purpose="parse")
        result = client.parsing.parse(
            file_id=uploaded.id,
            tier="agentic_plus",
            version="latest",
            output_options={"granular_bboxes": ["word", "line", "cell"]},
            expand=["items"],
        )

        metadata = _read(result, "result_content_metadata") or {}
        grounded_items = _read(metadata, "grounded_items")
        grounded_url = (
            _read(grounded_items, "presigned_url")
            or _read(grounded_items, "url")
            if grounded_items is not None
            else None
        )
        if grounded_url:
            response = requests.get(str(grounded_url), timeout=180)
            response.raise_for_status()
            blocks = blocks_from_grounded_jsonl(response.text, pdf_path)
            if blocks:
                return blocks

        items = _read(result, "items")
        if hasattr(items, "model_dump"):
            items = items.model_dump(by_alias=True)
        elif hasattr(items, "dict"):
            items = items.dict(by_alias=True)
        blocks = blocks_from_structured_result({"items": items}, pdf_path)
        if not blocks:
            raise RuntimeError("LlamaParse returned no usable grounded or item-level blocks")
        return blocks


_docling_converter = None
_docling_lock = threading.Lock()

class DoclingParser:
    """IBM Docling — local, offline PDF parser with layout-aware extraction.
    
    Uses the docling DocumentConverter to extract structured content (text,
    tables, headings) with page-level provenance.  Runs entirely on-device —
    no API key required.

    Ref: https://python.langchain.com/docs/integrations/document_loaders/docling/
    """
    name = "docling"

    @staticmethod
    def _page_number(item) -> int | None:
        """Extract the first page number from an item's provenance list."""
        prov = getattr(item, "prov", None)
        if prov:
            for p in prov:
                page_no = getattr(p, "page_no", None)
                if page_no is not None:
                    return max(1, page_no)
        return 1

    @staticmethod
    def _get_bbox(item) -> list | None:
        """Extract the bounding box from an item's provenance list."""
        prov = getattr(item, "prov", None)
        if prov:
            for p in prov:
                bbox = getattr(p, "bbox", None)
                if bbox is not None:
                    return [bbox.l, bbox.t, bbox.r, bbox.b]
        return None

    @staticmethod
    def _get_bbox_origin(item) -> str | None:
        prov = getattr(item, "prov", None)
        if prov:
            for p in prov:
                bbox = getattr(p, "bbox", None)
                origin = getattr(bbox, "coord_origin", None) if bbox is not None else None
                if origin is not None:
                    return str(origin)
        return None

    @staticmethod
    def _get_page_size(doc, page_num: int | None) -> tuple[float | None, float | None]:
        if page_num is None:
            return None, None
        try:
            page = doc.pages[page_num]
            size = page.size
            return float(size.width), float(size.height)
        except (KeyError, TypeError, AttributeError, ValueError):
            return None, None

    @staticmethod
    def _table_cell_blocks(item, provenance: dict, table_id: str) -> list[Block]:
        """Return evidence-only blocks for Docling's native cells and rows."""
        data = getattr(item, "data", None)
        cells = getattr(data, "table_cells", None) if data is not None else None
        if not cells:
            return []

        blocks: list[Block] = []
        rows: dict[int, list[tuple[int, str, list | None, str | None]]] = {}
        for index, cell in enumerate(cells):
            content = str(getattr(cell, "text", "") or "").strip()
            if not content:
                continue
            bbox = getattr(cell, "bbox", None)
            raw_bbox = None
            bbox_origin = None
            if bbox is not None:
                raw_bbox = [bbox.l, bbox.t, bbox.r, bbox.b]
                origin = getattr(bbox, "coord_origin", None)
                bbox_origin = str(origin) if origin is not None else None

            row_index = getattr(cell, "start_row_offset_idx", None)
            column_index = getattr(cell, "start_col_offset_idx", None)
            if isinstance(row_index, int):
                rows.setdefault(row_index, []).append(
                    (
                        column_index if isinstance(column_index, int) else index,
                        content,
                        raw_bbox,
                        bbox_origin,
                    )
                )
            blocks.append(
                {
                    "type": "table_cell",
                    "content": content,
                    "description": f"Docling table cell row={row_index} column={column_index}",
                    "page_number": provenance.get("page_number"),
                    "source": provenance.get("source"),
                    "native_block_id": f"{table_id}-cell-{index + 1}",
                    "parent_id": table_id,
                    "table_id": table_id,
                    "row_index": row_index,
                    "column_index": column_index,
                    "use_for_extraction": False,
                    "use_for_evidence": True,
                    "bbox": raw_bbox,
                    "bbox_origin": bbox_origin,
                    "bbox_level": "cell" if raw_bbox else "unavailable",
                    "page_width": provenance.get("page_width"),
                    "page_height": provenance.get("page_height"),
                }
            )

        # A schema may represent a complete table row as one scalar (for
        # example a whitespace-separated vote sequence). Build a row evidence
        # block by joining native cells and taking the enclosing rectangle of
        # their real boxes. This is provider-derived geometry, not an invented
        # subdivision of the table box.
        for row_index, entries in sorted(rows.items()):
            entries.sort(key=lambda entry: entry[0])
            row_text = " ".join(entry[1] for entry in entries).strip()
            boxes = [entry[2] for entry in entries if entry[2] is not None]
            row_bbox = None
            if boxes:
                row_bbox = [
                    min(min(box[0], box[2]) for box in boxes),
                    min(min(box[1], box[3]) for box in boxes),
                    max(max(box[0], box[2]) for box in boxes),
                    max(max(box[1], box[3]) for box in boxes),
                ]
            row_origin = next((entry[3] for entry in entries if entry[3]), None)
            if row_text:
                blocks.append(
                    {
                        "type": "table_row",
                        "content": row_text,
                        "description": f"Docling table row={row_index}",
                        "page_number": provenance.get("page_number"),
                        "source": provenance.get("source"),
                        "native_block_id": f"{table_id}-row-{row_index}",
                        "parent_id": table_id,
                        "table_id": table_id,
                        "row_index": row_index,
                        "column_index": None,
                        "use_for_extraction": False,
                        "use_for_evidence": True,
                        "bbox": row_bbox,
                        "bbox_origin": row_origin,
                        "bbox_level": "row" if row_bbox else "unavailable",
                        "page_width": provenance.get("page_width"),
                        "page_height": provenance.get("page_height"),
                    }
                )
        return blocks

    @staticmethod
    def _resolve_child(doc, ref):
        """Resolve a child RefItem like '#/<collection>/<idx>' against the document."""
        cref = getattr(ref, "cref", ref)
        m = re.match(r"^#/([a-z_]+)/(\d+)$", str(cref))
        if not m:
            return None
        try:
            return getattr(doc, m.group(1))[int(m.group(2))]
        except (AttributeError, IndexError, TypeError, ValueError):
            return None

    _NUMERIC_CELL_RE = re.compile(r"^[-+]?\d[\d\s,.\-%]*%?$")
    _YEAR_TOKEN_RE = re.compile(r"^\d{4}$")
    _SHORT_TOKEN_RE = re.compile(r"^.{1,8}$")

    @classmethod
    def _is_numeric_cell(cls, text: str) -> bool:
        return bool(cls._NUMERIC_CELL_RE.match(text.strip()))

    @staticmethod
    def _cluster_rows(entries: list[dict]) -> list[list[dict]]:
        """Group OCR fragments into visual rows by y-interval overlap (union-find).

        Same-row tokens overlap vertically even when their y-centers differ by
        up to a full line height (BOTTOMLEFT origins make centers unreliable).
        """
        n = len(entries)
        parent = list(range(n))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        eps = 1.0  # small gap tolerance between adjacent token boxes
        for i in range(n):
            for j in range(i + 1, n):
                a, b = entries[i], entries[j]
                if min(a["y_hi"], b["y_hi"]) + eps >= max(a["y_lo"], b["y_lo"]):
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[rj] = ri

        rows: dict[int, list[dict]] = {}
        for i in range(n):
            rows.setdefault(find(i), []).append(entries[i])
        # Visual top first: with BOTTOMLEFT origins larger y means higher up.
        return sorted(rows.values(), key=lambda row: -max(e["y_hi"] for e in row))

    @classmethod
    def _picture_children_table(cls, doc, item) -> str | None:
        """Reconstruct a markdown table from a PictureItem's OCR'd children.

        Docling's standard pipeline detects charts as PictureItem and stores
        their text labels/values as child TextItems, but (a) iterate_items()
        does not surface those children and (b) picture description is off,
        so chart data never reaches the output. Grouping children by vertical
        overlap recovers (label, value…) rows that downstream table scorers
        can consume.
        """
        children = getattr(item, "children", None) or []
        entries = []
        for ref in children:
            child = cls._resolve_child(doc, ref)
            if child is None:
                continue
            text = (getattr(child, "text", "") or "").strip()
            bbox = cls._get_bbox(child)
            if not text or not bbox:
                continue
            l, t, r, b = bbox
            entries.append({
                "text": text,
                "x": (l + r) / 2.0,
                "y_lo": min(t, b),
                "y_hi": max(t, b),
            })
        if len(entries) < 2:
            return None

        rows = cls._cluster_rows(entries)
        # Keep (text, x) per cell so transposed layouts can rebuild columns.
        cell_rows = [
            [(c["text"], c["x"]) for c in sorted(row, key=lambda e: e["x"])]
            for row in rows
        ]

        def is_numeric(text: str) -> bool:
            return cls._is_numeric_cell(text)

        def is_legend_header(cells: list[tuple[str, float]]) -> bool:
            texts = [t for t, _ in cells]
            return (
                len(cells) >= 2
                and all(cls._SHORT_TOKEN_RE.match(t) for t in texts)
                and (
                    any(cls._YEAR_TOKEN_RE.match(t) for t in texts)
                    or any(any(ch.isalpha() for ch in t) for t in texts)
                )
            )

        def has_duplicate_tokens(cells: list[tuple[str, float]]) -> bool:
            """Legend rows repeat the same phrase per series (e.g. two
            'OECD Non-OECD' cells); axis-label rows have distinct labels."""
            texts = [t.strip().lower() for t, _ in cells]
            for i in range(len(texts)):
                for j in range(i + 1, len(texts)):
                    a, b = texts[i], texts[j]
                    if a == b or (len(a) >= 6 and a in b) or (len(b) >= 6 and b in a):
                        return True
            return False

        table: list[list[str]] = []

        # Transposed layout: a bottom row of text labels with numeric cells
        # floating above them (column-chart style). Use the label row as the
        # header and merge every numeric cell into one values row by x order.
        footer_idx = next(
            (
                i
                for i, cells in enumerate(cell_rows)
                if len(cells) >= 2
                and not any(is_numeric(t) for t, _ in cells)
                and not has_duplicate_tokens(cells)
            ),
            None,
        )
        if footer_idx is not None:
            header = [t for t, _ in cell_rows[footer_idx]]
            numerics = [
                (x, t)
                for i, cells in enumerate(cell_rows)
                if i != footer_idx
                for t, x in cells
                if is_numeric(t)
            ]
            numerics.sort(key=lambda pair: pair[0])
            if numerics:
                table = [header, [t for _, t in numerics]]
        else:
            # Legend header first: a top row of short year/alpha tokens
            # (e.g. '2024 | 2022') is a series header, not a data row.
            header_cells = cell_rows[0] if cell_rows and is_legend_header(cell_rows[0]) else None
            data_cells = cell_rows[1:] if header_cells else cell_rows

            # Label-led rows only: an axis tick or year as the leftmost cell
            # means the "row" is chart chrome, not a label→value binding.
            parsed_rows = [
                [t for t, _ in cells]
                for cells in data_cells
                if len(cells) >= 2
                and not is_numeric(cells[0][0])
                and not has_duplicate_tokens(cells)
            ]
            has_numeric = any(is_numeric(t) for row in parsed_rows for t in row[1:])
            if not parsed_rows or not has_numeric:
                return None

            header = [t for t, _ in header_cells] if header_cells else None
            if not parsed_rows:
                return None

            width = max((len(r) for r in parsed_rows), default=0)
            if header:
                if len(header) < width:
                    header = ["Category"] * (width - len(header)) + header
                width = max(width, len(header))
            else:
                header = ["Category"] + [f"Value {i}" for i in range(1, width)]
            table = [header, *parsed_rows]

        if not table or len(table) < 2:
            return None
        width = max(len(r) for r in table)

        def fmt(cells: list[str]) -> str:
            padded = cells + [""] * (width - len(cells))
            return "| " + " | ".join(c.replace("|", " ") for c in padded) + " |"

        lines = [fmt(table[0]), "| " + " | ".join(["---"] * width) + " |"]
        lines += [fmt(r) for r in table[1:]]
        return "\n".join(lines)

    def parse(self, pdf_path: str) -> list[Block]:
        global _docling_converter
        import platform
        from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions, TesseractCliOcrOptions, OcrMode
        from docling.document_converter import DocumentConverter, PdfFormatOption
        from docling_core.types.doc import TableItem, TextItem, PictureItem

        ocr_options = TesseractCliOcrOptions(lang=[], mode=OcrMode.FULL_PAGE)

        logfire.info(f"[{self.name}] parsing {pdf_path} (local CPU)")
        with _docling_lock:
            if _docling_converter is None:
                logfire.info(f"[{self.name}] initializing DocumentConverter (loading models into memory on CPU)...")
                pipeline_options = PdfPipelineOptions(
                    # Keep local CPU parsing within Docker Desktop's memory limit.
                    # The extracted blocks only use text/layout/table data, so
                    # retaining rendered page and picture images wastes several GB.
                    accelerator_options=AcceleratorOptions(
                        device=AcceleratorDevice.CPU,
                        num_threads=4,
                    ),
                    do_ocr=True,
                    ocr_options=ocr_options,
                    do_picture_description=False,
                    images_scale=1.0,
                    generate_picture_images=False,
                    generate_page_images=False,
                    ocr_batch_size=1,
                    layout_batch_size=1,
                    table_batch_size=1,
                    queue_max_size=4,
                )
                _docling_converter = DocumentConverter(
                    format_options={
                        InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
                    }
                )
            
        result = _docling_converter.convert(pdf_path)
        doc = result.document

        blocks = []
        seen_refs: set[str] = set()  # de-dup table cells that appear twice in iterate_items

        # iterate_items() yields (DocItem, level) tuples across the document tree
        for item, _level in doc.iterate_items():
            # Guard against duplicates (table cells may appear as both
            # TableItem children and standalone TextItems in newer docling)
            ref = getattr(item, "self_ref", None) or id(item)
            if ref in seen_refs:
                continue
            seen_refs.add(ref)

            page_num = self._page_number(item)
            bbox = self._get_bbox(item)
            bbox_origin = self._get_bbox_origin(item)
            page_width, page_height = self._get_page_size(doc, page_num)

            raw_label = getattr(item, "label", None)
            if raw_label is not None:
                raw_label = getattr(raw_label, "value", str(raw_label)).lower()
            else:
                raw_label = "text"

            provenance = {
                "page_number": page_num,
                "bbox": bbox,
                "bbox_origin": bbox_origin,
                "page_width": page_width,
                "page_height": page_height,
                "source": pdf_path,
                "label": raw_label,
            }
            native_id = str(getattr(ref, "cref", ref))

            if isinstance(item, TableItem):
                table_html = ""
                try:
                    table_html = item.export_to_html(doc=doc, add_caption=True)
                except Exception:
                    pass
                try:
                    table_md = item.export_to_markdown(doc=doc)
                except Exception as e:
                    logfire.warning(f"Failed to export table to markdown: {e}")
                    table_md = getattr(item, "text", "") or ""
                
                content = table_md
                if content.strip() or table_html.strip():
                    blocks.append({
                        "type": "table",
                        "content": content.strip(),
                        "html": table_html,
                        "description": "Docling Extracted Table",
                        "native_block_id": native_id,
                        "table_id": native_id,
                        "use_for_extraction": True,
                        "use_for_evidence": True,
                        "bbox_level": "table" if bbox else "unavailable",
                        **provenance,
                    })
                    blocks.extend(self._table_cell_blocks(item, provenance, native_id))
            elif isinstance(item, TextItem):
                text = (item.text or "").strip()
                if text:
                    formatted_text = text
                    formatting = getattr(item, "formatting", None)
                    if formatting:
                        if getattr(formatting, "bold", False):
                            formatted_text = f"**{formatted_text}**"
                        if getattr(formatting, "italic", False):
                            formatted_text = f"*{formatted_text}*"
                        if getattr(formatting, "underline", False):
                            formatted_text = f"<u>{formatted_text}</u>"
                        if getattr(formatting, "strikethrough", False):
                            formatted_text = f"~~{formatted_text}~~"
                        script = getattr(formatting, "script", None)
                        if script:
                            s_val = getattr(script, "value", str(script)).lower()
                            if "sup" in s_val:
                                formatted_text = f"<sup>{formatted_text}</sup>"
                            elif "sub" in s_val:
                                formatted_text = f"<sub>{formatted_text}</sub>"

                    if raw_label in ("title",):
                        formatted_text = f"# {formatted_text}"
                    elif raw_label in ("section_header", "subtitle"):
                        formatted_text = f"## {formatted_text}"
                    elif raw_label in ("code",):
                        formatted_text = f"```\n{text}\n```"
                    elif raw_label in ("list_item",):
                        formatted_text = f"- {formatted_text}"
                    elif raw_label in ("page_header", "header"):
                        formatted_text = f"<page_header>{formatted_text}</page_header>"
                    elif raw_label in ("page_footer", "footer"):
                        formatted_text = f"<page_footer>{formatted_text}</page_footer>"

                    blocks.append({
                        "type": "text",
                        "content": formatted_text,
                        "native_block_id": native_id,
                        "use_for_extraction": True,
                        "use_for_evidence": True,
                        "bbox_level": "block" if bbox else "unavailable",
                        **provenance,
                    })
            elif isinstance(item, PictureItem):
                pic_desc = ""
                if item.meta is not None and item.meta.description is not None:
                    pic_desc = item.meta.description.text
                if pic_desc:
                    blocks.append({
                        "type": "picture",
                        "content": f"[Picture: {pic_desc}]",
                        "native_block_id": native_id,
                        "use_for_extraction": True,
                        "use_for_evidence": True,
                        "bbox_level": "block" if bbox else "unavailable",
                        **provenance,
                    })
                # Charts: PictureItem children carry OCR'd labels/values that
                # iterate_items() never surfaces. Reconstruct a table from them
                # so chart data reaches downstream table scorers.
                try:
                    chart_table = self._picture_children_table(doc, item)
                except Exception as e:
                    logfire.warning(f"[{self.name}] chart table reconstruction failed: {e}")
                    chart_table = None
                if chart_table:
                    blocks.append({
                        "type": "table",
                        "content": chart_table,
                        "description": "Chart data reconstructed from picture text",
                        "native_block_id": native_id,
                        "table_id": native_id,
                        "use_for_extraction": True,
                        "use_for_evidence": True,
                        "bbox_level": "table" if bbox else "unavailable",
                        **provenance,
                    })

        logfire.info(f"[{self.name}] extracted {len(blocks)} blocks")
        return blocks


def parse_pdf(file_path: str, parser_type: str = "cohere") -> list[Block]:
    """Extract text from a PDF using Cohere Parse, LlamaParse, or Docling."""
    with logfire.span(f"PDF Parsing ({parser_type})", filename=file_path):
        if parser_type == "llamaparse":
            parser = LlamaParseParser()
        elif parser_type == "docling":
            parser = DoclingParser()
        else:
            parser = CohereParseParser()

        blocks = parser.parse(file_path)

        if not blocks:
            logfire.warning(f"No text extracted from {file_path}.")
        else:
            logfire.info(f"Extracted {len(blocks)} blocks from {file_path}.")

        return blocks
