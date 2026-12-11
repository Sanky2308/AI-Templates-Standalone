"""Deterministic merge and comparison helpers for extraction results."""

from __future__ import annotations

import json
from typing import Any

from app.extraction.paths import FieldPath


def merge_values(values: list[Any]) -> tuple[Any, list[dict[str, Any]]]:
    conflicts: list[dict[str, Any]] = []

    def merge_at(items: list[Any], path: str) -> Any:
        non_null = [item for item in items if item is not None]
        if not non_null:
            return None
        if all(isinstance(item, dict) for item in non_null):
            keys: list[str] = []
            for item in non_null:
                for key in item:
                    if key not in keys:
                        keys.append(key)
            return {
                key: merge_at([item.get(key) for item in non_null], f"{path}.{key}".strip("."))
                for key in keys
            }
        if all(isinstance(item, list) for item in non_null):
            merged: list[Any] = []
            seen: set[str] = set()
            for item_list in non_null:
                for item in item_list:
                    marker = json.dumps(item, sort_keys=True, ensure_ascii=False, default=str)
                    if marker not in seen:
                        seen.add(marker)
                        merged.append(item)
            return merged

        unique: list[Any] = []
        markers: set[str] = set()
        for item in non_null:
            marker = json.dumps(item, sort_keys=True, ensure_ascii=False, default=str)
            if marker not in markers:
                markers.add(marker)
                unique.append(item)
        if len(unique) > 1:
            conflicts.append({"field_path": path, "candidates": unique})
        return unique[0]

    return merge_at(values, ""), conflicts


def _marker(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def _map_source_paths(
    source: Any,
    merged: Any,
    source_path: FieldPath = (),
    merged_path: FieldPath = (),
) -> dict[FieldPath, FieldPath]:
    """Map a batch's paths onto their final paths after deterministic merging."""
    mapping: dict[FieldPath, FieldPath] = {}
    if isinstance(source, dict) and isinstance(merged, dict):
        for key, value in source.items():
            if key in merged:
                mapping.update(
                    _map_source_paths(value, merged[key], (*source_path, key), (*merged_path, key))
                )
        return mapping
    if isinstance(source, list) and isinstance(merged, list):
        final_indexes: dict[str, int] = {}
        for index, value in enumerate(merged):
            final_indexes.setdefault(_marker(value), index)
        for source_index, value in enumerate(source):
            final_index = final_indexes.get(_marker(value))
            if final_index is None:
                continue
            mapping[(*source_path, source_index)] = (*merged_path, final_index)
            mapping.update(
                _map_source_paths(
                    value,
                    merged[final_index],
                    (*source_path, source_index),
                    (*merged_path, final_index),
                )
            )
        return mapping
    if source == merged:
        mapping[source_path] = merged_path
    return mapping


def _count_array_deduplications(values: list[Any], merged: Any) -> int:
    """Count exact array items removed while combining page batches."""
    present = [value for value in values if value is not None]
    if not present:
        return 0
    if all(isinstance(value, dict) for value in present) and isinstance(merged, dict):
        keys = {key for value in present for key in value}
        return sum(
            _count_array_deduplications(
                [value.get(key) for value in present if key in value], merged.get(key)
            )
            for key in keys
        )
    if all(isinstance(value, list) for value in present) and isinstance(merged, list):
        unique = {_marker(item) for value in present for item in value}
        return max(0, sum(len(value) for value in present) - len(unique))
    return 0


def merge_values_with_path_maps(
    values: list[Any],
) -> tuple[Any, list[dict[str, Any]], list[dict[FieldPath, FieldPath]], int]:
    """Merge values and return one local-to-final path map per input value."""
    merged, conflicts = merge_values(values)
    mappings = [_map_source_paths(value, merged) for value in values]
    records_deduplicated = _count_array_deduplications(values, merged)
    return merged, conflicts, mappings, records_deduplicated


def flatten_values(value: Any, path: str = "") -> dict[str, Any]:
    if isinstance(value, dict):
        flattened: dict[str, Any] = {}
        for key, nested in value.items():
            child = f"{path}.{key}" if path else key
            flattened.update(flatten_values(nested, child))
        return flattened
    if isinstance(value, list):
        flattened = {}
        for index, nested in enumerate(value):
            child = f"{path}.{index}" if path else str(index)
            flattened.update(flatten_values(nested, child))
        if not value:
            flattened[path] = []
        return flattened
    return {path or "<root>": value}


def compare_data(json_data: Any, toon_data: Any) -> tuple[list[dict[str, Any]], int, int]:
    left, right = flatten_values(json_data), flatten_values(toon_data)
    rows: list[dict[str, Any]] = []
    matching = different = 0
    for field_path in sorted(set(left) | set(right)):
        same = left.get(field_path) == right.get(field_path)
        matching += int(same)
        different += int(not same)
        rows.append(
            {
                "field_path": field_path,
                "json_value": left.get(field_path),
                "toon_value": right.get(field_path),
                "matches": same,
            }
        )
    return rows, matching, different
