"""Canonical field-path handling for extracted data and evidence citations."""

from __future__ import annotations

import json
import re
from typing import Any, Iterable


PathToken = str | int
FieldPath = tuple[PathToken, ...]

_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class FieldPathError(ValueError):
    """Raised when a model-produced field path is unsafe or malformed."""


def parse_field_path(path: str, *, strip_data_root: bool = True) -> FieldPath:
    """Parse dot/bracket notation into safe object keys and array indexes."""
    if not isinstance(path, str) or not path.strip():
        raise FieldPathError("empty_path")
    text = path.strip()
    tokens: list[PathToken] = []
    index = 0
    expect_segment = True

    while index < len(text):
        char = text[index]
        if char == ".":
            if expect_segment:
                raise FieldPathError("empty_segment")
            expect_segment = True
            index += 1
            continue

        if char == "[":
            end = _find_bracket_end(text, index)
            raw = text[index + 1 : end].strip()
            if not raw:
                raise FieldPathError("empty_bracket")
            if raw.startswith(('"', "'")):
                if raw[0] == "'":
                    raw = json.dumps(raw[1:-1]) if raw.endswith("'") else raw
                try:
                    value = json.loads(raw)
                except (json.JSONDecodeError, TypeError) as exc:
                    raise FieldPathError("invalid_quoted_key") from exc
                if not isinstance(value, str) or not value:
                    raise FieldPathError("invalid_quoted_key")
                tokens.append(value)
            else:
                if not raw.isdigit():
                    raise FieldPathError("invalid_array_index")
                tokens.append(int(raw))
            index = end + 1
            expect_segment = False
            continue

        if not expect_segment:
            raise FieldPathError("missing_separator")
        if char.isdigit():
            end = index
            while end < len(text) and text[end].isdigit():
                end += 1
            tokens.append(int(text[index:end]))
            index = end
            expect_segment = False
            continue

        match = _IDENTIFIER.match(text, index)
        if not match:
            raise FieldPathError("invalid_segment")
        token = match.group(0)
        # A bare numeric segment is accepted only after a dot (items.0.value).
        tokens.append(token)
        index = match.end()
        expect_segment = False

        if index < len(text) and text[index].isdigit():
            raise FieldPathError("invalid_segment")

    if expect_segment or not tokens:
        raise FieldPathError("incomplete_path")

    normalized: list[PathToken] = []
    for token in tokens:
        if isinstance(token, str) and token.isdigit():
            normalized.append(int(token))
        else:
            normalized.append(token)
    if strip_data_root and normalized and normalized[0] == "data":
        normalized = normalized[1:]
    if not normalized:
        raise FieldPathError("root_only_path")
    return tuple(normalized)


def _find_bracket_end(text: str, start: int) -> int:
    quote: str | None = None
    escaped = False
    for index in range(start + 1, len(text)):
        char = text[index]
        if escaped:
            escaped = False
            continue
        if char == "\\" and quote:
            escaped = True
            continue
        if char in {'"', "'"}:
            quote = None if quote == char else char if quote is None else quote
            continue
        if char == "]" and quote is None:
            return index
    raise FieldPathError("unclosed_bracket")


def format_field_path(tokens: Iterable[PathToken]) -> str:
    """Return canonical JSONPath-lite notation without a root marker."""
    parts: list[str] = []
    for token in tokens:
        if isinstance(token, int):
            if token < 0:
                raise FieldPathError("negative_array_index")
            parts.append(f"[{token}]")
        elif _IDENTIFIER.fullmatch(token):
            parts.append(("." if parts else "") + token)
        elif isinstance(token, str) and token:
            parts.append(f"[{json.dumps(token, ensure_ascii=False)}]")
        else:
            raise FieldPathError("invalid_token")
    if not parts:
        raise FieldPathError("empty_path")
    return "".join(parts)


def value_at_tokens(data: Any, tokens: Iterable[PathToken]) -> tuple[bool, Any]:
    current = data
    for token in tokens:
        if isinstance(token, str) and isinstance(current, dict) and token in current:
            current = current[token]
        elif isinstance(token, int) and isinstance(current, list) and 0 <= token < len(current):
            current = current[token]
        else:
            return False, None
    return True, current


def leaf_paths(value: Any, prefix: FieldPath = ()) -> list[FieldPath]:
    """Return paths to non-null scalar leaves below value."""
    if isinstance(value, dict):
        return [
            leaf
            for key, child in value.items()
            for leaf in leaf_paths(child, (*prefix, str(key)))
        ]
    if isinstance(value, list):
        return [
            leaf
            for index, child in enumerate(value)
            for leaf in leaf_paths(child, (*prefix, index))
        ]
    return [prefix] if value is not None and prefix else []


def canonicalize_field_path(path: str, data: Any | None = None) -> str:
    tokens = parse_field_path(path)
    if data is not None:
        exists, _ = value_at_tokens(data, tokens)
        if not exists:
            raise FieldPathError("path_not_found")
    return format_field_path(tokens)
