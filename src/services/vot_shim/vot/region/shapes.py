"""Mask / Rectangle tối thiểu (cùng ý nghĩa với vot-toolkit 0.7: Rectangle là x, y, width, height)."""

import numpy as np


class Rectangle:
    def __init__(self, x=0.0, y=0.0, width=0.0, height=0.0):
        self.x, self.y, self.width, self.height = float(x), float(y), float(width), float(height)

    @property
    def type(self):
        from vot.region import RegionType

        return RegionType.RECTANGLE

    def is_empty(self) -> bool:
        return self.width <= 0 or self.height <= 0

    def convert(self, rtype):
        from vot.region import RegionType

        if rtype != RegionType.RECTANGLE:
            raise NotImplementedError("vot_shim chỉ đổi được sang RECTANGLE")
        return self

    def __repr__(self) -> str:
        return f"Rectangle({self.x}, {self.y}, {self.width}, {self.height})"


class Mask:
    def __init__(self, mask, offset=(0, 0)):
        self.mask = (np.asarray(mask) > 0).astype(np.uint8)
        self.offset = (int(offset[0]), int(offset[1]))

    @property
    def type(self):
        from vot.region import RegionType

        return RegionType.MASK

    def is_empty(self) -> bool:
        return not self.mask.any()

    def bounds(self):
        ys, xs = np.nonzero(self.mask)
        if len(xs) == 0:
            return 0, 0, 0, 0
        ox, oy = self.offset
        return int(xs.min()) + ox, int(ys.min()) + oy, int(xs.max()) + ox, int(ys.max()) + oy

    def convert(self, rtype):
        from vot.region import RegionType

        if rtype == RegionType.MASK:
            return self
        if rtype != RegionType.RECTANGLE:
            raise NotImplementedError("vot_shim chỉ đổi được sang RECTANGLE")
        if self.is_empty():
            return Rectangle(0, 0, 0, 0)
        x0, y0, x1, y1 = self.bounds()
        return Rectangle(x0, y0, x1 - x0 + 1, y1 - y0 + 1)

    def rasterize(self, bounds):
        """Mảng uint8 kích thước theo bounds (left, top, right, bottom) — gồm cả hai đầu, như vot-toolkit."""
        left, top, right, bottom = (int(b) for b in bounds)
        out = np.zeros((bottom - top + 1, right - left + 1), np.uint8)
        ox, oy = self.offset[0] - left, self.offset[1] - top
        h, w = self.mask.shape[:2]
        sy0, sx0 = max(0, -oy), max(0, -ox)
        dy0, dx0 = max(0, oy), max(0, ox)
        hh = min(h - sy0, out.shape[0] - dy0)
        ww = min(w - sx0, out.shape[1] - dx0)
        if hh > 0 and ww > 0:
            out[dy0 : dy0 + hh, dx0 : dx0 + ww] = self.mask[sy0 : sy0 + hh, sx0 : sx0 + ww]
        return out
