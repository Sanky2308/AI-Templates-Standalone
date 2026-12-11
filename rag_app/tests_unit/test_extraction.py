from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app.extraction.blocks import CACHE_VERSION_BY_PARSER, _normalise_bbox, normalize_blocks
from app.extraction.merge import compare_data, merge_values, merge_values_with_path_maps
from app.extraction.paths import (
    FieldPathError,
    canonicalize_field_path,
    parse_field_path,
    value_at_tokens,
)
from app.extraction.reports import get_run, list_runs
from app.extraction.schema_service import (
    ExtractionSchemaError,
    build_response_schema,
    fill_missing_nullable,
    validate_schema,
    validation_errors,
)
from app.extraction.serialization import prompt_records, serialize_blocks
from app.ingestion.loaders.llamaparse_pages import (
    block_from_full_markdown,
    blocks_from_grounded_jsonl,
    blocks_from_structured_result,
)


SCHEMA = {
    "type": "object",
    "properties": {
        "invoice_number": {"type": "string"},
        "note": {"type": ["string", "null"]},
    },
    "required": ["invoice_number", "note"],
}


def _blocks() -> list[dict]:
    return [
        {
            "block_id": "p1-b1",
            "type": "text",
            "content": 'Line one, "quoted"\nUnicode: café 東京',
            "page_number": 1,
            "bbox": [0.1, 0.2, 0.3, 0.4],
        }
    ]


def test_block_normalization_page_number_and_bottom_left_bbox():
    raw = {
        "type": "text",
        "content": "Invoice 123",
        "page_number": 2,
        "bbox": [10, 80, 30, 60],
        "bbox_origin": "bottom-left",
        "page_width": 100,
        "page_height": 100,
    }
    assert _normalise_bbox(raw) == [0.1, 0.2, 0.2, 0.2]
    blocks = normalize_blocks([raw], "docling", "invoice.pdf")
    assert blocks[0]["block_id"] == "p2-b1"
    assert blocks[0]["page_number"] == 2
    assert blocks[0]["bbox"] == [0.1, 0.2, 0.2, 0.2]
    assert blocks[0]["use_for_extraction"] is True
    assert blocks[0]["use_for_evidence"] is True


def test_llamaparse_structured_pages_preserve_markdown_table_separators():
    table = "| Name | Value |\n|---|---|\n| Alpha | 1 |"
    payload = {
        "pages": [
            {
                "page": 1,
                "md": table,
                "width": 612,
                "height": 792,
            },
            {"page_number": 2, "markdown": "Second page"},
        ]
    }

    blocks = blocks_from_structured_result(payload, "sample.pdf")

    assert [block["page_number"] for block in blocks] == [1, 2]
    assert blocks[0]["content"] == table
    assert blocks[0]["page_width"] == 612
    assert blocks[0]["page_height"] == 792


def test_llamaparse_items_and_grounded_cells_preserve_real_boxes():
    inline = {
        "items": {
            "pages": [
                {
                    "page_number": 1,
                    "page_width": 100,
                    "page_height": 200,
                    "success": True,
                    "items": [
                        {
                            "id": "heading-1",
                            "type": "heading",
                            "md": "Invoice",
                            "bbox": [{"x": 10, "y": 20, "w": 30, "h": 40}],
                        }
                    ],
                }
            ]
        }
    }
    blocks = blocks_from_structured_result(inline, "sample.pdf")
    assert blocks[0]["native_block_id"] == "heading-1"
    assert blocks[0]["bbox"] == [10.0, 20.0, 40.0, 60.0]
    assert normalize_blocks(blocks, "llamaparse", "sample.pdf")[0]["bbox"] == [0.1, 0.1, 0.3, 0.2]

    grounded_page = {
        "page_number": 1,
        "page_width": 100,
        "page_height": 200,
        "md": "PREFIX Name Value Alpha 1",
        "success": True,
        "items": [
            {
                "id": "table-1",
                "type": "table",
                "md": "Name Value Alpha 1",
                "grounding": {
                    "rows": [
                        [
                            {"span": [7, 11], "bbox": {"x": 10, "y": 20, "w": 10, "h": 8}},
                            {"span": [12, 17], "bbox": {"x": 25, "y": 20, "w": 10, "h": 8}},
                        ],
                        [
                            {"span": [18, 23], "bbox": {"x": 10, "y": 35, "w": 10, "h": 8}},
                            {"span": [24, 25], "bbox": {"x": 25, "y": 35, "w": 10, "h": 8}},
                        ],
                    ]
                },
            }
        ],
    }
    grounded = blocks_from_grounded_jsonl(json.dumps(grounded_page), "sample.pdf")
    semantic = [block for block in grounded if block["use_for_extraction"]]
    evidence_only = [block for block in grounded if not block["use_for_extraction"]]
    assert len(semantic) == 1
    assert "| Name | Value |" in semantic[0]["content"]
    assert "| Alpha | 1 |" in semantic[0]["content"]
    assert len(evidence_only) == 4
    assert all(block["bbox_level"] == "cell" for block in evidence_only)
    assert all(block["table_id"] == "table-1" for block in grounded)
    normalized = normalize_blocks(grounded, "llamaparse", "sample.pdf")
    extraction_ids = {
        block["block_id"] for block in normalized if block["use_for_extraction"]
    }
    serialized = serialize_blocks(
        [block for block in normalized if block["use_for_extraction"]], "json"
    ).text
    assert all(block_id in serialized for block_id in extraction_ids)
    assert not any(
        block["block_id"] in serialized
        for block in normalized
        if not block["use_for_extraction"]
    )


def test_llamaparse_full_markdown_fallback_never_splits_on_dashes():
    markdown = "Before\n\n| A | B |\n|---|---|\n| 1 | 2 |\n\n---\n\nAfter"

    blocks = block_from_full_markdown(markdown, "sample.pdf")

    assert len(blocks) == 1
    assert blocks[0]["page_number"] == 1
    assert blocks[0]["content"] == markdown


def test_invalid_and_out_of_page_boxes_are_rejected_or_clamped():
    assert _normalise_bbox(
        {"bbox": [10, 10, 10, 20], "page_width": 100, "page_height": 100}
    ) is None
    assert _normalise_bbox(
        {"bbox": [90, 90, 120, 120], "page_width": 100, "page_height": 100}
    ) == [0.9, 0.9, 0.1, 0.1]
    assert CACHE_VERSION_BY_PARSER["docling"] == 3
    assert CACHE_VERSION_BY_PARSER["llamaparse"] == 8
    assert CACHE_VERSION_BY_PARSER["cohere"] == 5


def test_parser_geometry_accepts_rectangles_and_polygons():
    from app.extraction.geometry import bbox_from_value, geometry

    assert bbox_from_value({"x": 10, "y": 20, "width": 30, "height": 40}) == [
        10,
        20,
        40,
        60,
    ]
    bbox, origin = geometry(
        {"polygon": [{"x": 10, "y": 5}, {"x": 40, "y": 30}]}
    )
    assert bbox == [10, 5, 40, 30]
    assert origin == "top-left"
    assert bbox_from_value(
        [{"x": 72, "y": 100, "w": 35, "h": 12}, {"x": 110, "y": 100, "w": 40, "h": 12}]
    ) == [72, 100, 150, 112]
    assert bbox_from_value(
        {"top_left_x": 12, "top_left_y": 8, "bottom_right_x": 48, "bottom_right_y": 44}
    ) == [12, 8, 48, 44]


def test_cohere_nested_grounding_rows_become_cell_blocks(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "logfire",
        SimpleNamespace(info=lambda *_args, **_kwargs: None, error=lambda *_args, **_kwargs: None),
    )
    monkeypatch.setitem(
        sys.modules,
        "app.services.llm",
        SimpleNamespace(get_client=lambda: None),
    )
    from app.ingestion.loaders.pdf import _table_cell_blocks

    table = {
        "md": "Amount",
        "grounding": {
            "rows": [[
                {
                    "content": "Amount",
                    "bbox": {
                        "top_left_x": 10,
                        "top_left_y": 20,
                        "bottom_right_x": 40,
                        "bottom_right_y": 30,
                    },
                }
            ]]
        },
    }
    blocks = _table_cell_blocks(
        table,
        page_number=1,
        page_width=100,
        page_height=200,
        source="sample.pdf",
        parent_id="table-1",
    )
    assert len(blocks) == 1
    assert blocks[0]["bbox_level"] == "cell"
    assert blocks[0]["parent_id"] == "table-1"
    assert blocks[0]["table_id"] == "table-1"
    assert blocks[0]["use_for_extraction"] is False
    assert blocks[0]["use_for_evidence"] is True
    assert blocks[0]["bbox"] == [10.0, 20.0, 40.0, 30.0]


def test_json_and_toon_represent_the_same_prompt_values():
    records = prompt_records(_blocks())
    json_payload = json.loads(serialize_blocks(_blocks(), "json").text)
    assert json_payload == {"blocks": records}

    toon = pytest.importorskip("toon_format")
    toon_result = serialize_blocks(_blocks(), "toon")
    assert toon_result.actual_format == "toon"
    assert toon.decode(toon_result.text) == {"blocks": records}


def test_toon_encoding_failure_does_not_fallback_to_json(monkeypatch):
    class BrokenToon:
        @staticmethod
        def encode(value):
            raise RuntimeError("encoder unavailable")

    monkeypatch.setitem(sys.modules, "toon_format", BrokenToon)
    with pytest.raises(RuntimeError, match="JSON fallback is disabled"):
        serialize_blocks(_blocks(), "toon")


def test_schema_validation_local_refs_nullable_and_remote_ref_rejection():
    schema = {
        "$defs": {"money": {"type": ["number", "null"]}},
        "type": "object",
        "properties": {"total": {"$ref": "#/$defs/money"}},
        "required": ["total"],
    }
    validate_schema(schema)
    adapted = build_response_schema(schema)
    assert adapted["properties"]["data"]["properties"]["total"]["type"] == ["number", "null"]
    assert fill_missing_nullable({}, schema) == {"total": None}
    assert validation_errors({"total": None}, schema) == []

    with pytest.raises(ExtractionSchemaError, match="Remote"):
        validate_schema(
            {
                "type": "object",
                "properties": {"x": {"$ref": "https://example.com/schema.json"}},
            }
        )


def test_recursive_merge_deduplicates_arrays_and_reports_scalar_conflicts():
    merged, conflicts = merge_values(
        [
            {"vendor": {"name": "A"}, "lines": [{"sku": "1"}]},
            {"vendor": {"name": "B"}, "lines": [{"sku": "1"}, {"sku": "2"}]},
        ]
    )
    assert merged["lines"] == [{"sku": "1"}, {"sku": "2"}]
    assert merged["vendor"]["name"] == "A"
    assert conflicts == [{"field_path": "vendor.name", "candidates": ["A", "B"]}]

    rows, matching, different = compare_data(
        {"a": 1, "rows": [{"x": "same"}]},
        {"a": 2, "rows": [{"x": "same"}]},
    )
    assert matching == 1
    assert different == 1
    assert next(row for row in rows if row["field_path"] == "a")["matches"] is False


@pytest.mark.parametrize(
    ("raw", "canonical"),
    [
        ("data.contests[0].columns[0]", "contests[0].columns[0]"),
        ("contests.0.columns.0", "contests[0].columns[0]"),
        ('records[0]["unusual.key"]', 'records[0]["unusual.key"]'),
    ],
)
def test_field_paths_are_canonical_and_root_relative(raw, canonical):
    assert canonicalize_field_path(raw) == canonical


@pytest.mark.parametrize("raw", ["rows[-1]", "rows[*]", "rows..value", "data"])
def test_invalid_field_paths_are_rejected(raw):
    with pytest.raises(FieldPathError):
        parse_field_path(raw)


def test_provenance_merge_remaps_batch_indexes_and_deduplicates_records():
    first = {"rows": [{"name": "A", "votes": [1]}]}
    second = {"rows": [{"name": "A", "votes": [1]}, {"name": "B", "votes": [2]}]}
    merged, conflicts, maps, deduplicated = merge_values_with_path_maps([first, second])

    assert merged == {"rows": [{"name": "A", "votes": [1]}, {"name": "B", "votes": [2]}]}
    assert conflicts == []
    assert maps[1][("rows", 1, "votes", 0)] == ("rows", 1, "votes", 0)
    assert maps[1][("rows", 0, "name")] == ("rows", 0, "name")
    assert deduplicated >= 1


def test_citations_expand_and_remap_to_final_leaf_paths():
    from app.extraction.service import _map_citations, _merge_citations

    payloads = [
        {
            "data": {"rows": [{"name": "A"}]},
            "citations": [{"field_path": "data.rows[0]", "block_ids": ["p1-b1"]}],
        },
        {
            "data": {"rows": [{"name": "B"}]},
            "citations": [{"field_path": "rows.0", "block_ids": ["p2-b1"]}],
        },
    ]
    merged, _, maps, _ = merge_values_with_path_maps([payload["data"] for payload in payloads])
    citations, metrics = _merge_citations(payloads, maps, merged)
    blocks = [
        {**_blocks()[0], "block_id": "p1-b1", "content": "A", "bbox_level": "block"},
        {
            **_blocks()[0],
            "block_id": "p2-b1",
            "page_number": 2,
            "content": "B",
            "bbox_level": "block",
        },
    ]
    mapped, dropped = _map_citations(citations, blocks, merged)

    assert [citation["field_path"] for citation in mapped] == ["rows[0].name", "rows[1].name"]
    assert [citation["page"] for citation in mapped] == [1, 2]
    assert metrics["citation_paths_remapped"] == 1
    assert dropped == {}
    assert value_at_tokens(merged, parse_field_path(mapped[1]["field_path"])) == (True, "B")


def test_table_citation_prefers_matching_child_cell():
    from app.extraction.service import _map_citations

    blocks = [
        {
            "block_id": "p1-b1",
            "native_block_id": "table-1",
            "parent_id": None,
            "type": "table",
            "content": "Amount 2,451",
            "page_number": 1,
            "bbox": [0.1, 0.1, 0.8, 0.6],
            "bbox_level": "table",
        },
        {
            "block_id": "p1-b2",
            "native_block_id": "table-1-r2c2",
            "parent_id": "table-1",
            "type": "table_cell",
            "content": "2,451",
            "page_number": 1,
            "bbox": [0.7, 0.4, 0.08, 0.03],
            "bbox_level": "cell",
        },
    ]
    mapped, dropped = _map_citations(
        [{"field_path": "amount", "_tokens": ("amount",), "block_ids": ["p1-b1"]}],
        blocks,
        {"amount": 2451},
    )
    assert dropped == {}
    assert mapped[0]["block_id"] == "p1-b2"
    assert mapped[0]["bbox_level"] == "cell"


def test_duplicate_values_use_record_row_context_instead_of_guessing():
    from app.extraction.service import _map_citations

    blocks = [
        {
            "block_id": "p1-b1",
            "native_block_id": "table-1-row2",
            "parent_id": "table-1",
            "table_id": "table-1",
            "row_index": 1,
            "type": "table_row",
            "content": "Headers: precinct | votes\nRow: B | 0",
            "page_number": 1,
            "bbox": None,
            "bbox_level": "unavailable",
        },
        {
            "block_id": "p1-b2",
            "native_block_id": "a-votes",
            "parent_id": "table-1-row1",
            "table_id": "table-1",
            "row_index": 0,
            "type": "table_cell",
            "content": "0",
            "page_number": 1,
            "bbox": [0.7, 0.2, 0.05, 0.03],
            "bbox_level": "cell",
        },
        {
            "block_id": "p1-b3",
            "native_block_id": "a-name",
            "parent_id": "table-1-row1",
            "table_id": "table-1",
            "row_index": 0,
            "type": "table_cell",
            "content": "A",
            "page_number": 1,
            "bbox": [0.1, 0.2, 0.1, 0.03],
            "bbox_level": "cell",
        },
        {
            "block_id": "p1-b4",
            "native_block_id": "b-votes",
            "parent_id": "table-1-row2",
            "table_id": "table-1",
            "row_index": 1,
            "type": "table_cell",
            "content": "0",
            "page_number": 1,
            "bbox": [0.7, 0.3, 0.05, 0.03],
            "bbox_level": "cell",
        },
        {
            "block_id": "p1-b5",
            "native_block_id": "b-name",
            "parent_id": "table-1-row2",
            "table_id": "table-1",
            "row_index": 1,
            "type": "table_cell",
            "content": "B",
            "page_number": 1,
            "bbox": [0.1, 0.3, 0.1, 0.03],
            "bbox_level": "cell",
        },
    ]
    data = {"rows": [{"precinct": "A", "votes": 0}, {"precinct": "B", "votes": 0}]}
    mapped, dropped, diagnostics = _map_citations(
        [
            {
                "field_path": "rows[1].votes",
                "_tokens": ("rows", 1, "votes"),
                "block_ids": ["p1-b1"],
            }
        ],
        blocks,
        data,
        return_diagnostics=True,
    )
    assert dropped == {}
    assert mapped[0]["block_id"] == "p1-b4"
    assert diagnostics["evidence_exact_matches"] == 1


def test_ambiguous_repeated_value_falls_back_to_real_table_box():
    from app.extraction.service import _map_citations

    table = {
        "block_id": "p1-b1",
        "native_block_id": "table-1",
        "table_id": "table-1",
        "type": "table",
        "content": "0 0",
        "page_number": 1,
        "bbox": [0.1, 0.1, 0.8, 0.6],
        "bbox_level": "table",
    }
    cells = [
        {
            "block_id": f"p1-b{index + 2}",
            "native_block_id": f"cell-{index}",
            "parent_id": "table-1",
            "table_id": "table-1",
            "row_index": index,
            "type": "table_cell",
            "content": "0",
            "page_number": 1,
            "bbox": [0.2, 0.2 + index * 0.1, 0.05, 0.03],
            "bbox_level": "cell",
        }
        for index in range(2)
    ]
    mapped, _, diagnostics = _map_citations(
        [{"field_path": "amount", "_tokens": ("amount",), "block_ids": ["p1-b1"]}],
        [table, *cells],
        {"amount": 0},
        return_diagnostics=True,
    )
    assert mapped[0]["block_id"] == "p1-b1"
    assert mapped[0]["bbox_level"] == "table"
    assert diagnostics["evidence_ambiguous_matches"] == 1


@pytest.mark.parametrize(
    ("value", "evidence", "expected"),
    [
        (2451, "$2,451.00", "matched_normalized"),
        ("12%", "12 %", "matched_normalized"),
        ("café", "CAFE\u0301", "matched"),
    ],
)
def test_evidence_value_normalization(value, evidence, expected):
    from app.extraction.service import _evidence_verification

    assert _evidence_verification(value, evidence) == expected


def test_auto_citations_reject_unrelated_substring_and_ambiguous_blocks():
    from app.extraction.service import _auto_citations

    unrelated = {
        "block_id": "p1-b103",
        "content": "- Maximum Surface Injection Pressure__2,925",
        "page_number": 1,
        "bbox": [0.1, 0.7, 0.2, 0.02],
        "bbox_level": "block",
        "use_for_extraction": True,
        "use_for_evidence": True,
    }
    data = {"casing_records": [{"casing_type": "Surface"}]}
    assert _auto_citations(data, [unrelated]) == []
    misleading_header = {
        **unrelated,
        "content": "12: UPDATED SURFACE CASING DEPTH",
    }
    assert _auto_citations(data, [misleading_header]) == []

    matching = {
        **unrelated,
        "block_id": "p1-b40",
        "content": "Casing Type: Surface",
    }
    assert _auto_citations(data, [unrelated, matching]) == [
        {
            "field_path": "casing_records[0].casing_type",
            "block_ids": ["p1-b40"],
            "_tokens": ("casing_records", 0, "casing_type"),
        }
    ]

    duplicate = {**matching, "block_id": "p1-b41"}
    assert _auto_citations(data, [matching, duplicate]) == []


def test_bbox_preview_loads_extractbench_wrappers(tmp_path):
    from app.extraction.bbox_preview import load_citations

    citations = [{"field_path": "amount", "page": 1, "bbox": [0.1, 0.2, 0.3, 0.4]}]
    for key in ("output", "raw_output"):
        path = tmp_path / f"{key}.json"
        path.write_text(json.dumps({key: {"field_citations": citations}}), encoding="utf-8")
        assert load_citations(path) == citations

    legacy_path = tmp_path / "windows-codepage.json"
    legacy_citations = [{**citations[0], "evidence_text": "Permit – approved"}]
    legacy_path.write_bytes(
        json.dumps({"raw_output": {"field_citations": legacy_citations}}, ensure_ascii=False)
        .encode("cp1252")
    )
    assert load_citations(legacy_path) == legacy_citations


class FakeCohereClient:
    def __init__(self):
        self.prompts: list[str] = []

    def chat(self, **kwargs):
        self.prompts.append(kwargs["messages"][0]["content"])
        payload = {
            "data": {"invoice_number": "INV-123", "note": None},
            "citations": [{"field_path": "invoice_number", "block_ids": ["p1-b1"]}],
        }
        return SimpleNamespace(
            message=SimpleNamespace(content=[SimpleNamespace(text=json.dumps(payload))]),
            meta=SimpleNamespace(tokens=SimpleNamespace(input_tokens=40, output_tokens=12)),
        )


def test_evidence_only_blocks_never_enter_prompt_and_metrics_are_reported():
    from app.extraction.service import extract_blocks

    raw = [
        {
            "type": "table",
            "content": "Invoice number INV-123",
            "page_number": 1,
            "native_block_id": "table-1",
            "table_id": "table-1",
            "bbox": [0, 0, 100, 100],
            "page_width": 100,
            "page_height": 100,
            "bbox_level": "table",
            "use_for_extraction": True,
            "use_for_evidence": True,
        },
        {
            "type": "table_cell",
            "content": "INV-123 EVIDENCE_ONLY_SENTINEL",
            "page_number": 1,
            "native_block_id": "cell-1",
            "parent_id": "table-1",
            "table_id": "table-1",
            "row_index": 0,
            "column_index": 0,
            "bbox": [10, 10, 20, 20],
            "page_width": 100,
            "page_height": 100,
            "bbox_level": "cell",
            "use_for_extraction": False,
            "use_for_evidence": True,
        },
    ]
    blocks = normalize_blocks(raw, "cohere", "sample.pdf")
    client = FakeCohereClient()
    result = extract_blocks(blocks, SCHEMA, "json", "cohere", client=client)

    assert all("EVIDENCE_ONLY_SENTINEL" not in prompt for prompt in client.prompts)
    assert result["field_citations"][0]["bbox_level"] == "cell"
    assert result["metrics"]["extraction_block_count"] == 1
    assert result["metrics"]["evidence_block_count"] == 2
    assert result["metrics"]["native_cell_bbox_available"] is True
    assert result["metrics"]["bbox_level_counts"] == {"cell": 1, "table": 1}


def test_docling_native_table_cells_are_evidence_only():
    from app.ingestion.loaders.pdf import DoclingParser

    bbox = SimpleNamespace(l=10, t=20, r=30, b=40, coord_origin="TOPLEFT")
    item = SimpleNamespace(
        data=SimpleNamespace(
            table_cells=[
                SimpleNamespace(
                    text="INV-123",
                    bbox=bbox,
                    start_row_offset_idx=1,
                    start_col_offset_idx=2,
                )
            ]
        )
    )
    raw = DoclingParser._table_cell_blocks(
        item,
        {
            "page_number": 2,
            "source": "sample.pdf",
            "page_width": 100,
            "page_height": 200,
        },
        "#/tables/0",
    )
    assert raw[0] == {
            "type": "table_cell",
            "content": "INV-123",
            "description": "Docling table cell row=1 column=2",
            "page_number": 2,
            "source": "sample.pdf",
            "native_block_id": "#/tables/0-cell-1",
            "parent_id": "#/tables/0",
            "table_id": "#/tables/0",
            "row_index": 1,
            "column_index": 2,
            "use_for_extraction": False,
            "use_for_evidence": True,
            "bbox": [10, 20, 30, 40],
            "bbox_origin": "TOPLEFT",
            "bbox_level": "cell",
            "page_width": 100,
            "page_height": 200,
    }
    assert raw[1] == {
        "type": "table_row",
        "content": "INV-123",
        "description": "Docling table row=1",
        "page_number": 2,
        "source": "sample.pdf",
        "native_block_id": "#/tables/0-row-1",
        "parent_id": "#/tables/0",
        "table_id": "#/tables/0",
        "row_index": 1,
        "column_index": None,
        "use_for_extraction": False,
        "use_for_evidence": True,
        "bbox": [10, 20, 30, 40],
        "bbox_origin": "TOPLEFT",
        "bbox_level": "row",
        "page_width": 100,
        "page_height": 200,
    }
    normalized = normalize_blocks(raw, "docling", "sample.pdf")
    assert normalized[0]["bbox"] == [0.1, 0.1, 0.2, 0.1]
    assert normalized[0]["use_for_extraction"] is False
    assert normalized[0]["bbox_level"] == "cell"


def test_docling_uses_native_cell_for_backend_mapped_evidence():
    from app.extraction.service import extract_blocks

    raw = [
        {
            "type": "table",
            "content": "| Invoice |\n|---|\n| INV-123 |",
            "page_number": 1,
            "native_block_id": "#/tables/0",
            "table_id": "#/tables/0",
            "bbox": [0, 0, 100, 100],
            "page_width": 100,
            "page_height": 100,
            "bbox_level": "table",
            "use_for_extraction": True,
            "use_for_evidence": True,
        },
        {
            "type": "table_cell",
            "content": "INV-123 EVIDENCE_ONLY_SENTINEL",
            "page_number": 1,
            "native_block_id": "#/tables/0-cell-1",
            "parent_id": "#/tables/0",
            "table_id": "#/tables/0",
            "row_index": 1,
            "column_index": 0,
            "bbox": [10, 10, 20, 20],
            "page_width": 100,
            "page_height": 100,
            "bbox_level": "cell",
            "use_for_extraction": False,
            "use_for_evidence": True,
        },
    ]
    blocks = normalize_blocks(raw, "docling", "sample.pdf")
    client = FakeCohereClient()
    result = extract_blocks(blocks, SCHEMA, "json", "docling", client=client)

    assert all("EVIDENCE_ONLY_SENTINEL" not in prompt for prompt in client.prompts)
    assert result["field_citations"][0]["bbox_level"] == "cell"
    assert result["field_citations"][0]["page"] == 1
    assert result["metrics"]["citation_coverage"] == 1.0
    assert result["metrics"]["bbox_coverage"] == 1.0


def test_compare_formats_parses_once_and_reuses_identical_blocks(monkeypatch):
    from app.extraction import blocks as block_module
    from app.extraction.service import compare_formats

    parse_calls = 0
    blocks = [
        {
            **_blocks()[0],
            "content": 'Invoice INV-123\nLine one, "quoted"\nUnicode: café 東京',
            "bbox_level": "block",
            "use_for_extraction": True,
            "use_for_evidence": True,
        }
    ]

    def fake_load(*_args, **_kwargs):
        nonlocal parse_calls
        parse_calls += 1
        return blocks, 0.25, False

    monkeypatch.setattr(block_module, "load_or_parse_blocks", fake_load)
    client = FakeCohereClient()
    result = compare_formats("invoice.pdf", "docling", SCHEMA, client=client)

    assert parse_calls == 1
    assert len(client.prompts) == 2
    assert all("p1-b1" in prompt and "café 東京" in prompt for prompt in client.prompts)
    assert result["comparison"]["matching_fields"] == 2
    assert result["json_run"]["metrics"]["parse_time_s"] == 0.25
    assert result["toon_run"]["metrics"]["parse_time_s"] == 0.25
    citation = result["json_run"]["field_citations"][0]
    assert citation["field_path"] == "invoice_number"
    assert citation["block_id"] == "p1-b1"
    assert citation["page"] == 1
    assert citation["bbox"] == [0.1, 0.2, 0.3, 0.4]
    assert citation["bbox_level"] == "block"
    assert citation["evidence_verification"] == "matched"


def test_llamaparse_batches_backend_map_values_to_pages_and_report_coverage(monkeypatch):
    from app.extraction.service import extract_blocks

    schema = {
        "type": "object",
        "properties": {
            "rows": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                    "required": ["name"],
                },
            }
        },
        "required": ["rows"],
    }
    blocks = [
        {
            **_blocks()[0],
            "block_id": "p1-b1",
            "page_number": 1,
            "content": "Name: Alexandra Person " + "A" * 120,
            "bbox_level": "block",
        },
        {
            **_blocks()[0],
            "block_id": "p2-b1",
            "page_number": 2,
            "content": "Name: Benjamin Person " + "B" * 120,
            "bbox_level": "block",
        },
    ]

    class BatchClient:
        def chat(self, **kwargs):
            prompt = kwargs["messages"][0]["content"]
            page = 1 if "p1-b1" in prompt else 2
            payload = {
                "data": {
                    "rows": [
                        {
                            "name": (
                                "Alexandra Person" if page == 1 else "Benjamin Person"
                            )
                        }
                    ]
                },
            }
            return SimpleNamespace(
                message=SimpleNamespace(content=[SimpleNamespace(text=json.dumps(payload))]),
                meta=SimpleNamespace(tokens=SimpleNamespace(input_tokens=20, output_tokens=10)),
            )

    monkeypatch.setenv("EXTRACTION_INPUT_TOKEN_BUDGET_LLAMAPARSE", "40")
    result = extract_blocks(blocks, schema, "json", "llamaparse", client=BatchClient())

    assert result["data"] == {
        "rows": [{"name": "Alexandra Person"}, {"name": "Benjamin Person"}]
    }
    assert [item["field_path"] for item in result["field_citations"]] == [
        "rows[0].name",
        "rows[1].name",
    ]
    # The data-only model contract has no model citations to remap; evidence is
    # generated by the backend from the final merged values.
    assert result["metrics"]["citation_paths_remapped"] == 0
    assert result["metrics"]["citation_coverage"] == 1.0
    assert result["metrics"]["bbox_coverage"] == 1.0


def test_malformed_model_json_gets_one_formatting_repair(monkeypatch):
    from app.extraction.service import _call_model

    class RepairingClient:
        def __init__(self):
            self.calls = 0

        def chat(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                text = '{"data":{"invoice_number":"INV-123"}'
            else:
                text = json.dumps(
                    {
                        "data": {"invoice_number": "INV-123", "note": None},
                        "citations": [],
                    }
                )
            return SimpleNamespace(
                message=SimpleNamespace(content=[SimpleNamespace(text=text)]),
                meta=SimpleNamespace(tokens=SimpleNamespace(input_tokens=10, output_tokens=5)),
            )

    client = RepairingClient()
    monkeypatch.setenv("EXTRACTION_ALLOW_FORMATTING_REPAIR", "true")
    payload, metrics, warnings = _call_model(_blocks(), SCHEMA, "json", client)

    assert client.calls == 2
    assert payload["data"]["invoice_number"] == "INV-123"
    assert metrics["formatting_repair_used"] is True
    assert any("formatting-repair" in warning for warning in warnings)


def test_formatting_repair_cannot_silently_replace_values_with_null(monkeypatch):
    from app.extraction.service import ExtractionFailure, _call_model

    class DestructiveRepairClient:
        def __init__(self):
            self.calls = 0

        def chat(self, **kwargs):
            self.calls += 1
            text = (
                '{"data":{"invoice_number":"INV-123"'
                if self.calls == 1
                else json.dumps(
                    {
                        "data": {"invoice_number": None, "note": None},
                        "citations": [],
                    }
                )
            )
            return SimpleNamespace(
                message=SimpleNamespace(content=[SimpleNamespace(text=text)]),
                meta=SimpleNamespace(tokens=SimpleNamespace(input_tokens=10, output_tokens=5)),
            )

    monkeypatch.setenv("EXTRACTION_ALLOW_FORMATTING_REPAIR", "true")
    with pytest.raises(ExtractionFailure, match="discarded all non-null extracted values"):
        _call_model(_blocks(), SCHEMA, "json", DestructiveRepairClient())


def test_page_aligned_batching(monkeypatch):
    from app.extraction.service import _page_batches

    blocks = [
        {**_blocks()[0], "block_id": "p1-b1", "page_number": 1, "content": "A" * 120},
        {**_blocks()[0], "block_id": "p2-b1", "page_number": 2, "content": "B" * 120},
    ]
    monkeypatch.setenv("EXTRACTION_INPUT_TOKEN_BUDGET", "40")
    batches = _page_batches(blocks, "json")
    assert [[block["page_number"] for block in batch] for batch in batches] == [[1], [2]]


def test_benchmark_report_discovery_uses_opaque_ids(monkeypatch, tmp_path):
    report_dir = tmp_path / "poc_docling_extract_toon"
    report_dir.mkdir()
    report = {
        "total_examples": 6,
        "failed": 1,
        "completed_at": "2026-10-01T12:00:00",
        "aggregate_metrics": {
            "micro_extract_unified_value_f1": 0.91,
            "micro_extract_unified_page_f1": 0.85,
            "micro_extract_unified_grounded_f1": 0.75,
        },
        "aggregate_stats": {
            "input_tokens": {"total": 1234, "avg": 205.6},
            "latency_ms": {"total": 9000, "avg": 1500},
        },
    }
    (report_dir / "_evaluation_report.json").write_text(json.dumps(report), encoding="utf-8")
    monkeypatch.setenv("BENCHMARK_OUTPUT_DIR", str(tmp_path))

    runs = list_runs()
    assert len(runs) == 1
    assert runs[0]["document_count"] == 6
    assert runs[0]["value_f1"] == 0.91
    assert runs[0]["input_tokens"] == 1234
    assert runs[0]["latency_s"] == 1.5
    assert get_run(runs[0]["run_id"])["raw_report"] == report
    assert get_run("../outside.json") is None
