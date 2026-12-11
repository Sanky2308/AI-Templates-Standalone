"""Validation and Cohere-compatible schema construction."""

from __future__ import annotations

import copy
import json
import os
from typing import Any

from jsonschema import Draft202012Validator


class ExtractionSchemaError(ValueError):
    pass


UNSUPPORTED_COHERE_KEYS = {
    "$schema",
    "$id",
    "allOf",
    "oneOf",
    "not",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "minItems",
    "maxItems",
    "minLength",
    "maxLength",
    "dependencies",
    "dependentRequired",
    "dependentSchemas",
    "propertyNames",
}

COHERE_SCHEMA_ANNOTATION_KEYS = {"title", "description", "default", "examples"}


def _reject_remote_refs(value: Any) -> None:
    if isinstance(value, dict):
        reference = value.get("$ref")
        if isinstance(reference, str):
            if not reference.startswith("#"):
                raise ExtractionSchemaError("Remote JSON Schema references are not allowed")
            if reference != "#" and not reference.startswith("#/"):
                raise ExtractionSchemaError(
                    "Local schema anchors are not supported; use a local JSON Pointer such as #/$defs/name"
                )
        for nested in value.values():
            _reject_remote_refs(nested)
    elif isinstance(value, list):
        for nested in value:
            _reject_remote_refs(nested)


def validate_schema(schema: dict[str, Any]) -> None:
    if not isinstance(schema, dict):
        raise ExtractionSchemaError("schema must be a JSON object")
    _reject_remote_refs(schema)
    try:
        Draft202012Validator.check_schema(schema)
    except Exception as exc:
        raise ExtractionSchemaError(f"Invalid JSON Schema: {exc}") from exc
    root_type = schema.get("type")
    if root_type != "object" and not (
        isinstance(root_type, list) and "object" in root_type
    ):
        raise ExtractionSchemaError("The top-level schema type must be object")


def _json_pointer(root: dict[str, Any], reference: str) -> Any:
    if reference == "#":
        return copy.deepcopy(root)
    node: Any = root
    for token in reference[2:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, dict) or token not in node:
            raise ExtractionSchemaError(f"Unresolvable local schema reference: {reference}")
        node = node[token]
    return copy.deepcopy(node)


def _adapt_node(node: Any, root: dict[str, Any], resolving: frozenset[str] = frozenset()) -> Any:
    if isinstance(node, list):
        return [_adapt_node(item, root, resolving) for item in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        reference = node["$ref"]
        if reference in resolving:
            raise ExtractionSchemaError(
                f"Recursive local schema reference is not supported for Cohere output: {reference}"
            )
        resolved = _json_pointer(root, reference)
        overlay = {key: value for key, value in node.items() if key != "$ref"}
        if isinstance(resolved, dict):
            resolved.update(overlay)
        return _adapt_node(resolved, root, resolving | {reference})

    adapted: dict[str, Any] = {}
    for key, value in node.items():
        if key in UNSUPPORTED_COHERE_KEYS or key in {"$defs", "definitions", "default", "examples"}:
            continue
        adapted[key] = _adapt_node(value, root, resolving)

    properties = adapted.get("properties")
    if isinstance(properties, dict) and properties:
        required = adapted.get("required")
        if not isinstance(required, list) or not required:
            adapted["required"] = [next(iter(properties))]
    return adapted


def _strip_schema_annotations(node: Any) -> Any:
    """Remove model hints only when a schema is too large for Cohere to compile."""
    if isinstance(node, list):
        return [_strip_schema_annotations(item) for item in node]
    if not isinstance(node, dict):
        return node
    return {
        key: _strip_schema_annotations(value)
        for key, value in node.items()
        if key not in COHERE_SCHEMA_ANNOTATION_KEYS
    }


def build_response_schema_info(schema: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    validate_schema(schema)
    adapted_data = _adapt_node(copy.deepcopy(schema), schema)
    # The model returns only the requested data. Evidence is mapped by the
    # backend after extraction, so it is never model-generated.
    response_schema = adapted_data
    threshold = int(os.getenv("EXTRACTION_COHERE_SCHEMA_COMPACT_THRESHOLD_BYTES", str(128 * 1024)))
    encoded_size = len(json.dumps(response_schema, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    if encoded_size <= threshold:
        return response_schema, False
    return _strip_schema_annotations(response_schema), True


def build_response_schema(schema: dict[str, Any]) -> dict[str, Any]:
    # Keep the historical helper contract for callers that use it to inspect
    # the full API envelope.  Cohere itself receives the data-only schema from
    # build_response_schema_info().
    adapted_data, _ = build_response_schema_info(schema)
    return {
        "type": "object",
        "properties": {
            "data": adapted_data,
            "citations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "field_path": {"type": "string"},
                        "block_ids": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["field_path", "block_ids"],
                },
            },
        },
        "required": ["data", "citations"],
    }


def validation_errors(data: Any, schema: dict[str, Any]) -> list[str]:
    validator = Draft202012Validator(schema)
    return [
        f"{'/'.join(str(part) for part in error.absolute_path) or '<root>'}: {error.message}"
        for error in sorted(validator.iter_errors(data), key=lambda item: list(item.absolute_path))
    ]


def fill_missing_nullable(data: Any, schema: dict[str, Any], root: dict[str, Any] | None = None) -> Any:
    """Materialize absent nullable object fields as ``None`` without inventing facts."""
    root = root or schema
    if "$ref" in schema:
        schema = _json_pointer(root, schema["$ref"])

    if isinstance(data, dict):
        properties = schema.get("properties", {})
        if isinstance(properties, dict):
            for key, property_schema in properties.items():
                if not isinstance(property_schema, dict):
                    continue
                resolved = (
                    _json_pointer(root, property_schema["$ref"])
                    if "$ref" in property_schema
                    else property_schema
                )
                property_type = resolved.get("type")
                nullable = property_type == "null" or (
                    isinstance(property_type, list) and "null" in property_type
                )
                if key not in data and nullable:
                    data[key] = None
                elif key in data:
                    data[key] = fill_missing_nullable(data[key], resolved, root)
    elif isinstance(data, list) and isinstance(schema.get("items"), dict):
        data = [fill_missing_nullable(item, schema["items"], root) for item in data]
    return data
