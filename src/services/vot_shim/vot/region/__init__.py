"""vot.region tối thiểu: RegionType + các lớp vùng (DAM4SAM chỉ dùng MASK / RECTANGLE)."""

from enum import Enum


class RegionType(Enum):
    SPECIAL = 0
    RECTANGLE = 1
    POLYGON = 2
    MASK = 3


from vot.region.shapes import Mask, Rectangle  # noqa: E402

__all__ = ["Mask", "Rectangle", "RegionType"]
