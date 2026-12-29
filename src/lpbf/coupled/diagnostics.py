"""Fixed material sections and open-boundary accounting for translating grids."""

import numpy as np

from ..section_study import dimensions
from ..track3d import TS as ARCHIVED_TS
from .material import T0, TS


def geometry(peak, air, h_um):
    return dimensions(peak + (ARCHIVED_TS - TS), air, h_um)


def translate(m, e, v, gas, skin, air, count):
    """Drop only complete trailing planes. Admit virgin substrate at the front."""
    if not 0 < count < m.shape[-1]:
        raise ValueError("Invalid translation")
    leaving = m[..., :count].sum() - count * m.shape[1] * (len(m) - air)
    energy = e[..., :count].sum()
    out = gas[..., :count].sum(axis=(1, 2))
    for a in (m, e, v, gas, skin):
        a[..., :-count] = a[..., count:]
        a[..., -count:] = 0
    m[air:, :, -count:] = 1
    skin[:, -count:] = T0
    return leaving, energy, out


class Sections:
    """Accumulate five fixed sections and overlap during successive passes."""

    def __init__(self, shape, air, settings):
        nz, ny, _ = shape
        self.h = settings.h_um
        self.air = air
        self.offsets = np.rint(
            np.arange(-2, 3) * settings.span_um / (8 * self.h)
        ).astype(int)
        self.peaks = np.full((nz, ny, 5), T0)
        self.current = np.full((nz, ny), T0)
        self.previous = np.zeros((nz, ny), bool)

    def update(self, metal, temp, i):
        for k, dx in enumerate(self.offsets):
            j = i + dx
            if 0 <= j < temp.shape[-1]:
                a = np.where(metal[:, :, j] >= 0.5, temp[:, :, j], T0)
                np.maximum(self.peaks[:, :, k], a, out=self.peaks[:, :, k])
                if k == 2:
                    np.maximum(self.current, a, out=self.current)

    def finish(self):
        hot = self.current >= TS
        overlap = int((hot & self.previous).sum())
        self.previous |= hot
        row = geometry(self.current, self.air, self.h)
        row.update(
            remelt_area_um2=overlap * self.h**2, hot_area_um2=int(hot.sum()) * self.h**2
        )
        self.current.fill(T0)
        return row

    def report(self):
        rows = [
            dict(
                x_um=(float(dx) + 0.5) * self.h,
                **geometry(self.peaks[:, :, k], self.air, self.h),
            )
            for k, dx in enumerate(self.offsets)
        ]
        spread = {
            key: float(np.ptp([r[key] for r in rows]))
            for key in ("width_um", "depth_um")
        }
        return {
            "sections": rows,
            "section_range_um": spread,
            "uniform_sections": bool(
                max(spread.values()) < 3 and min(r["depth_um"] for r in rows) > 0
            ),
        }
