"""Validated physical inputs and discretization for the modular flow solver."""

from dataclasses import dataclass, fields
from math import isfinite
from numbers import Real

import numpy as np

from .materials import ALLOYS, properties


def _numeric(item):
    for field in fields(item):
        if field.type is float:
            x = getattr(item, field.name)
            if isinstance(x, bool) or not isinstance(x, Real) or not isfinite(x):
                raise ValueError(f"Expected a finite number for {field.name}")


@dataclass(frozen=True)
class Scan:
    power_W: float
    speed_m_s: float
    beam_um: float
    alloy: str = "IN718"

    def __post_init__(self):
        _numeric(self)
        if not isinstance(self.alloy, str) or self.alloy not in ALLOYS:
            raise ValueError("Unknown alloy")
        if not (
            0 < self.power_W <= 1000
            and 0.05 <= self.speed_m_s <= 5
            and 0 < self.beam_um <= 350
        ):
            raise ValueError("Invalid laser input")

    @property
    def material(self):
        return ALLOYS[self.alloy]


@dataclass(frozen=True)
class FlowSettings:
    """Controls for the rectangular grid, track plan and surface physics."""

    h_um: float = 10.0
    step_us: float = 0.2
    pad_um: float = 60.0
    span_um: float = 160.0
    cool_us: float = 16.0
    samples: int = 2
    angle_deg: float = 0.0
    solid_absorption: float | None = None
    liquid_absorption: float | None = None
    liquid_k: float = 1.0
    transverse_k: float = 1.0
    vapor_feedback: bool = True
    gas_limit: float = 0.5
    window_um: float = 0.0
    sections: bool = False
    viscosity_scale: float = 1.0
    tension_scale: float = 1.0
    capture_slope: float = 0.0
    gas_layer_um: float = 300.0
    wind_m_s: float = 2.3
    adaptive: bool = False
    local_flow: bool = True
    tracks: int = 1
    hatch_um: float = 90.0
    dwell_us: float = 40.0
    film_um: float = 10.0
    plume_um: float = 12.0
    spread_um: float = 0.0
    recoil_um: float = 0.0
    angular: bool = True
    joint_source: bool = False

    def __post_init__(self):
        _numeric(self)
        for field in fields(self):
            x = getattr(self, field.name)
            if field.type in (int, bool) and type(x) is not field.type:
                raise ValueError(f"Invalid type for {field.name}")
        if not (
            3.5 <= self.h_um <= 16
            and 0 < self.step_us <= 2
            and 0 <= self.pad_um <= 160
            and 4 * self.h_um <= self.span_um <= 640
            and 0 <= self.cool_us <= 500
            and 1 <= self.tracks <= 4
            and 0 < self.hatch_um <= 250
            and 0 <= self.dwell_us <= 500
        ):
            raise ValueError("Invalid mesh or track plan")
        if self.window_um and (
            self.tracks != 1
            or self.adaptive
            or not 80 <= self.window_um <= self.span_um - 2 * self.h_um
        ):
            raise ValueError("Invalid or incompatible moving window")
        for x in (self.solid_absorption, self.liquid_absorption):
            if x is not None and (
                isinstance(x, bool) or not isinstance(x, Real) or not 0 < x <= 1
            ):
                raise ValueError("Invalid per-hit absorption")
        if not (
            1 <= self.samples <= 4
            and abs(self.angle_deg) <= 20
            and abs(self.capture_slope) <= 5.0e-5
            and 1 <= self.film_um <= 40
            and 0 <= self.spread_um <= 40
            and 0 <= self.recoil_um <= 40
        ):
            raise ValueError("Invalid surface treatment")
        if not (
            0.5 <= self.liquid_k <= 2
            and 1 <= self.transverse_k <= 8
            and 0.5 <= self.viscosity_scale <= 2
            and 0.5 <= self.tension_scale <= 1.5
        ):
            raise ValueError("Invalid transport multiplier")
        if not (
            0.1 <= self.gas_limit <= 1.0
            and 50 <= self.gas_layer_um <= 1000
            and abs(self.wind_m_s) <= 20
            and 0 <= self.plume_um <= 80
        ):
            raise ValueError("Invalid vapor model")

    def domain(self, scan):
        if scan.beam_um > 250:
            raise ValueError("Beam too wide for the flow domain")
        if scan.beam_um < 4 * self.h_um:
            raise ValueError("Unresolved beam")
        air = round(220 / self.h_um)
        half_y = 160 + self.pad_um + 0.5 * (self.tracks - 1) * self.hatch_um
        half_x = 120 + self.pad_um + 0.5 * (self.window_um or self.span_um)
        shape = (
            air + round((260 + self.pad_um) / self.h_um),
            2 * round(half_y / self.h_um),
            2 * round(half_x / self.h_um),
        )
        u, t, k = properties(scan.alloy, self.liquid_k)
        # Bound the total outgoing conductive weights for each cell, including
        # a cut cell surrounded by more conductive liquid on all six faces.
        alpha = k.max() * np.max(np.diff(t) / np.diff(u)) / scan.material.rho
        h = self.h_um * 1.0e-6
        ceiling = min(
            self.step_us * 1e-6,
            0.42 * h * h / ((2 + self.transverse_k) * alpha),
            h / scan.speed_m_s,
        )
        if (
            np.prod(shape) > 3_000_000
            or sum(dt for _, _, _, dt in self.schedule(scan.speed_m_s))
            > 20000 * ceiling
        ):
            raise ValueError("Run exceeds resource limits")
        return shape, air, float(ceiling)

    def schedule(self, speed):
        for i in range(self.tracks):
            y = (i - (self.tracks - 1) / 2) * self.hatch_um * 1.0e-6
            yield i, y, True, self.span_um * 1.0e-6 / speed
            idle = self.cool_us if i == self.tracks - 1 else self.dwell_us
            if idle > 0:
                yield i, y, False, idle * 1.0e-6
