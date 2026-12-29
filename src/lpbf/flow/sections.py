"""Measure fusion in fixed material planes before transport of the heated state."""

import numpy as np

from ..section_study import TS as REFERENCE_SOLIDUS
from ..section_study import dimensions
from .materials import ROOM


class Measurements:
    def __init__(self, shape, air, scan, options):
        self.h = options.h_um
        self.air = air
        self.ts = scan.material.solidus
        self.offsets = sorted(
            {
                -1,
                0,
                *(
                    np.rint(np.arange(-2, 3) * options.span_um / (8 * self.h))
                    .astype(int)
                    .tolist()
                    if options.sections
                    else []
                ),
            }
        )
        self.peak = {dx: np.full(shape[:2], ROOM) for dx in self.offsets}
        self.middle = np.full(shape[:2], ROOM)
        self.current = np.full_like(self.middle, ROOM)
        self.previous = np.zeros_like(self.middle, dtype=bool)

    def sample(self, metal, temp, index):
        planes = {}
        for dx in self.offsets:
            j = index + dx
            if 0 <= j < temp.shape[-1]:
                planes[dx] = np.where(metal[:, :, j] >= 0.5, temp[:, :, j], ROOM)
        return planes

    def accept(self, planes):
        for dx, t in planes.items():
            np.maximum(self.peak[dx], t, out=self.peak[dx])
        if 0 in planes:
            np.maximum(self.current, planes[0], out=self.current)
            if -1 in planes:
                np.maximum(self.middle, 0.5 * (planes[0] + planes[-1]), out=self.middle)

    def measure(self, peak):
        return dimensions(peak + (REFERENCE_SOLIDUS - self.ts), self.air, self.h)

    def finish(self):
        hot = self.current >= self.ts
        result = self.measure(self.current)
        result["hot_area_um2"] = int(hot.sum()) * self.h**2
        result["remelt_area_um2"] = int((hot & self.previous).sum()) * self.h**2
        self.previous |= hot
        self.current.fill(ROOM)
        return result

    def report(self):
        return {
            "interpolated": self.measure(self.peak[0]),
            "upstream": self.measure(self.peak[-1]),
            "midpoint": self.measure(self.middle),
            "sections": [
                {"x_um": (dx + 0.5) * self.h, **self.measure(t)}
                for dx, t in self.peak.items()
            ],
        }
