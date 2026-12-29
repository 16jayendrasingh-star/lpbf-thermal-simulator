"""Retrospective IN718 estimators. No change to the underlying V4 fields."""

from dataclasses import dataclass
from math import expm1, isfinite, log1p, sqrt
from statistics import mean

METRICS = ("depth_um", "width_um", "coupling_pct")
LIMITS = dict(zip(METRICS, (10.0, 15.0, 10.0), strict=True))


@dataclass(frozen=True)
class Setting:
    power_W: float
    speed_m_s: float
    beam_um: float

    def __post_init__(self):
        if not all(
            isfinite(v) and v > 0 for v in (self.power_W, self.speed_m_s, self.beam_um)
        ):
            raise ValueError("Nonpositive or nonfinite setting")


def thickness(coupling):
    if not 0 < coupling < 1:
        raise ValueError("Optical fraction must be strictly between zero and one")
    return -log1p(-coupling)


def feature(setting, metric, simulation=None):
    """Positive shape factor for one output. Diameter is in µm."""
    if metric not in METRICS:
        raise ValueError("Unknown response")
    p, v, d = setting.power_W, setting.speed_m_s, setting.beam_um
    if simulation is None:
        if metric == "coupling_pct":
            return sqrt(p) / (v**0.25 * d**0.75)
        line = p / v
        return line / d**1.5 if metric == "depth_um" else sqrt(line * d)

    if simulation.get("error") or "boundary_heating" in simulation["warnings"]:
        raise ValueError("Unresolved solver result")
    if Setting(*simulation["inputs"]) != setting:
        raise ValueError("Mismatched simulation")
    coupling = simulation["coupling"]
    optical = thickness(coupling)
    if metric == "coupling_pct":
        return optical
    incident, lost = simulation["absorbed_J"], simulation["vapor_J"]
    if not (isfinite(incident) and 0 <= lost < incident):
        raise ValueError("Invalid energy budget")
    line = p / v * coupling * (1 - lost / incident)
    return line / d if metric == "depth_um" else sqrt(line * d)


@dataclass(frozen=True)
class Observation:
    setting: Setting
    measured: float
    simulation: dict
    metric: str
    campaign: str


def fit(train, metric, *, hybrid, exclude=None):
    """Mean ratio estimated on six disjoint settings or seven for transfer."""
    unique = {r.setting for r in train}
    if len(train) not in (6, 7) or len(unique) != len(train) or exclude in unique:
        raise ValueError("Incomplete, repeated or overlapping settings")
    factors = []
    for row in train:
        if row.metric != metric or row.campaign != "2022":
            raise ValueError("Mixed outputs or campaign leakage")
        y = row.measured
        if not isfinite(y) or y <= 0:
            raise ValueError("Invalid measurement")
        if metric == "coupling_pct":
            y = thickness(y / 100)
        factors.append(
            y / feature(row.setting, metric, row.simulation if hybrid else None)
        )
    return mean(factors)


def predict(scale, metric, setting, simulation=None):
    if not isfinite(scale) or scale <= 0:
        raise ValueError("Invalid fitted coefficient")
    value = scale * feature(setting, metric, simulation)
    return -100 * expm1(-value) if metric == "coupling_pct" else value
