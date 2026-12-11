"""JSON and TOON prompt serialization behind one safe adapter."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SerializedContext:
    text: str
    requested_format: str
    actual_format: str
    elapsed_s: float
    warning: str | None = None


def prompt_records(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep model context compact while retaining evidence identifiers."""
    records: list[dict[str, Any]] = []
    for block in blocks:
        record = {
            "block_id": block["block_id"],
            "page": block["page_number"],
            "type": block["type"],
            "content": block["content"],
        }
        if block.get("parser") in {"cohere", "llamaparse"}:
            record["evidence_level"] = block.get("bbox_level", "unavailable")
            if block.get("parent_id"):
                record["parent_id"] = block["parent_id"]
        records.append(record)
    return records


def serialize_blocks(blocks: list[dict[str, Any]], requested_format: str) -> SerializedContext:
    if requested_format not in {"json", "toon"}:
        raise ValueError("context_format must be 'json' or 'toon'")

    records = prompt_records(blocks)
    started = time.perf_counter()
    if requested_format == "toon":
        try:
            from toon_format import encode

            encoded = encode({"blocks": records})
            return SerializedContext(encoded, "toon", "toon", round(time.perf_counter() - started, 6))
        except Exception as exc:
            # Do not silently turn a TOON benchmark into a JSON benchmark.
            # A caller that requested TOON must either receive actual TOON or
            # receive an explicit failure that can be counted as such.
            raise RuntimeError(f"TOON encoding unavailable; JSON fallback is disabled: {exc}") from exc

    encoded = json.dumps({"blocks": records}, ensure_ascii=False, separators=(",", ":"))
    return SerializedContext(encoded, "json", "json", round(time.perf_counter() - started, 6))


def approximate_tokens(text: str) -> int:
    """Stable fallback used when the provider does not return token usage."""
    return max(1, (len(text) + 3) // 4)


def blocks_to_markdown(blocks: list[dict[str, Any]]) -> str:
    """Convert parsed blocks into raw markdown text."""
    return "\n\n".join(str(block.get("content", "")) for block in blocks if block.get("content"))
