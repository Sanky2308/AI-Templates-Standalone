"""Provider-neutral page geometry helpers."""

from __future__ import annotations

from typing import Any


def read_value(value: Any, key: str, default: Any = None) -> Any:
    return value.get(key, default) if isinstance(value, dict) else getattr(value, key, default)


def as_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def page_size(
    value: Any, fallback: tuple[float, float] | None = None
) -> tuple[float | None, float | None]:
    width = as_float(read_value(value, "width", read_value(value, "page_width")))
    height = as_float(read_value(value, "height", read_value(value, "page_height")))
    if width and height:
        return width, height
    dimensions = (
        read_value(value, "dimensions")
        or read_value(value, "size")
        or read_value(value, "page_size")
    )
    if dimensions is not None:
        width = as_float(read_value(dimensions, "width"))
        height = as_float(read_value(dimensions, "height"))
        if width and height:
            return width, height
    position = read_value(value, "position")
    if isinstance(position, (list, tuple)) and position:
        position = position[0]
    if position is not None and position is not value:
        position_width = as_float(
            read_value(position, "page_width", read_value(position, "width"))
        )
        position_height = as_float(
            read_value(position, "page_height", read_value(position, "height"))
        )
        if position_width and position_height:
            return position_width, position_height
    return fallback or (None, None)


def bbox_from_value(value: Any) -> list[float] | None:
    """Convert common rectangle/polygon representations to [left, top, right, bottom]."""
    if value is None:
        return None
    nested = read_value(value, "bbox") or read_value(value, "bounding_box")
    if nested is not None and nested is not value:
        nested_box = bbox_from_value(nested)
        if nested_box is not None:
            return nested_box
    if isinstance(value, (list, tuple)):
        if len(value) == 4 and all(as_float(item) is not None for item in value):
            return [float(item) for item in value]
        rectangles = [bbox_from_value(item) for item in value]
        rectangles = [rectangle for rectangle in rectangles if rectangle is not None]
        if rectangles:
            return [
                min(rectangle[0] for rectangle in rectangles),
                min(rectangle[1] for rectangle in rectangles),
                max(rectangle[2] for rectangle in rectangles),
                max(rectangle[3] for rectangle in rectangles),
            ]
        points: list[tuple[float, float]] = []
        for point in value:
            x = as_float(read_value(point, "x"))
            y = as_float(read_value(point, "y"))
            if x is None or y is None:
                if isinstance(point, (list, tuple)) and len(point) >= 2:
                    x, y = as_float(point[0]), as_float(point[1])
            if x is not None and y is not None:
                points.append((x, y))
        if points:
            xs, ys = zip(*points)
            return [min(xs), min(ys), max(xs), max(ys)]

    left = as_float(
        read_value(
            value,
            "left",
            read_value(value, "l", read_value(value, "x1", read_value(value, "top_left_x"))),
        )
    )
    top = as_float(
        read_value(
            value,
            "top",
            read_value(value, "t", read_value(value, "y1", read_value(value, "top_left_y"))),
        )
    )
    right = as_float(
        read_value(
            value,
            "right",
            read_value(value, "r", read_value(value, "x2", read_value(value, "bottom_right_x"))),
        )
    )
    bottom = as_float(
        read_value(
            value,
            "bottom",
            read_value(value, "b", read_value(value, "y2", read_value(value, "bottom_right_y"))),
        )
    )
    if None not in (left, top, right, bottom):
        return [left, top, right, bottom]

    x = as_float(read_value(value, "x"))
    y = as_float(read_value(value, "y"))
    width = as_float(read_value(value, "width", read_value(value, "w")))
    height = as_float(read_value(value, "height", read_value(value, "h")))
    if None not in (x, y, width, height):
        return [x, y, x + width, y + height]

    points = read_value(value, "points") or read_value(value, "polygon") or read_value(
        value, "vertices"
    )
    return bbox_from_value(points) if points is not None and points is not value else None


def geometry(value: Any) -> tuple[list[float] | None, str]:
    for key in ("bbox", "bounding_box", "boundingBox", "polygon", "coordinates", "position"):
        candidate = read_value(value, key)
        bbox = bbox_from_value(candidate)
        if bbox is not None:
            origin = str(
                read_value(candidate, "coord_origin", read_value(candidate, "origin", "top-left"))
            )
            return bbox, origin
        if isinstance(candidate, (list, tuple)):
            child_boxes = [bbox_from_value(item) for item in candidate]
            child_boxes = [box for box in child_boxes if box is not None]
            if child_boxes:
                return [
                    min(box[0] for box in child_boxes),
                    min(box[1] for box in child_boxes),
                    max(box[2] for box in child_boxes),
                    max(box[3] for box in child_boxes),
                ], "top-left"
    return None, "top-left"


def coordinate_page_size(
    bbox: list[float] | None,
    page_width: float | None,
    page_height: float | None,
) -> tuple[float | None, float | None]:
    """Use a unit page only when a provider clearly returned normalized coordinates."""
    if bbox and all(0.0 <= value <= 1.0 for value in bbox):
        return 1.0, 1.0
    return page_width, page_height
