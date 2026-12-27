"""Cell-centred finite volumes on a symmetric half plate. SI units throughout."""

from dataclasses import asdict, dataclass
from math import ceil, isfinite, sqrt
from time import perf_counter

import numpy as np
from scipy.ndimage import laplace
from scipy.special import erf

from .material import KNOTS, tables


@dataclass(frozen=True)
class Case:
    power_W: float
    speed_m_s: float
    radius_m: float
    absorptivity: float
    initial_K: float
    density_kg_m3: float
    cp_J_kgK: float
    k_W_mK: float
    solidus_K: float
    liquidus_K: float
    warning_K: float
    dx_m: float
    dt_s: float
    track_m: float
    padding_m: float
    half_width_m: float
    depth_m: float
    latent_J_kg: float = 0.0
    cooldown_s: float = 0.0
    convection_W_m2K: float = 0.0

    @property
    def alpha(self):
        return self.k_W_mK / (self.density_kg_m3 * self.cp_J_kgK)

    def __post_init__(self):
        for name, value in asdict(self).items():
            if (
                type(value) not in (float, int)
                or not isfinite(value)
                or value < 0
                or (
                    value == 0
                    and name
                    not in ("power_W", "latent_J_kg", "cooldown_s", "convection_W_m2K")
                )
            ):
                raise ValueError(f"Invalid {name}: {value}")
        min_k = self.k_W_mK * (9.8 / 20.8 if self.latent_J_kg else 1)
        if self.convection_W_m2K * self.dx_m > min_k:
            raise ValueError("Top loss exceeds explicit face conductance")
        if self.absorptivity > 1:
            raise ValueError("absorptivity must be at most 1")
        if not self.initial_K < self.solidus_K < self.liquidus_K < self.warning_K:
            raise ValueError(
                "Require initial < solidus < liquidus < warning temperatures"
            )
        if self.dt_s > self.dx_m**2 / (6 * self.alpha):
            raise ValueError("Time step exceeds explicit diffusion stability limit")
        if self.radius_m < 3 * self.dx_m:
            raise ValueError("Resolve beam radius with at least three cells")
        if min(self.padding_m, self.half_width_m) < 2 * self.radius_m:
            raise ValueError("Domain clips laser footprint")
        if self.speed_m_s * self.dt_s > self.dx_m:
            raise ValueError("Laser moves more than one cell per step")


def fractions(edges, center, radius):
    """Exact cell integrals of the normalized 1D Gaussian."""
    return 0.5 * np.diff(erf(sqrt(2) * (edges - center) / radius))


def extent(profile, threshold, h):
    indices = np.flatnonzero(profile >= threshold)
    if not indices.size:
        return 0.0
    i = indices[-1]
    if i + 1 == len(profile):
        raise ValueError("Melt region reaches domain boundary")
    return float(
        h * (i + 0.5 + (profile[i] - threshold) / (profile[i] - profile[i + 1]))
    )


def cooling(time, history, threshold):
    """Last downward crossing and its local slope."""
    ids = np.flatnonzero((history[:-1] >= threshold) & (history[1:] < threshold))
    if not ids.size or history[-1] >= threshold:
        return None
    i = ids[-1]
    return float((history[i] - history[i + 1]) / (time[i + 1] - time[i]))


def solve(c):
    start = perf_counter()
    h = c.dx_m
    mid = ceil((c.track_m / 2 + c.padding_m) / h)
    nx, ny, nz = 2 * mid + 1, ceil(c.half_width_m / h), ceil(c.depth_m / h)
    duration = c.track_m / c.speed_m_s
    steps = ceil(duration / c.dt_s)
    dt = duration / steps
    scan_steps = steps
    steps += ceil(c.cooldown_s / dt)
    if nx * ny * nz > 5_000_000 or steps > 100_000 or nx * ny * nz * steps > 5e9:
        raise ValueError("Case exceeds local solver budget")
    loss = 0.0
    x_edges = (np.arange(nx + 1) - mid - 0.5) * h
    y_edges = np.arange(ny + 1) * h
    fy = fractions(y_edges, 0, c.radius_m)
    capacity = c.density_kg_m3 * c.cp_J_kgK * h**3
    energy = c.power_W * c.absorptivity * dt
    T = np.full((nz, ny, nx), float(c.initial_K))
    delta = np.empty_like(T)
    if c.latent_J_kg:
        enthalpies, temperatures, potentials = tables(c)
        H = np.zeros_like(T)
        phi = np.zeros_like(T)
    frames = []
    frame_steps = np.unique(np.linspace(0, steps, 31, dtype=int))
    frames.append(T[0].copy())
    envelope = T[:, :, mid].copy()
    history = np.empty(steps + 1)
    history[0] = c.initial_K
    peak = c.initial_K
    max_tail = 0.0
    boundary_peak = c.initial_K
    for i in range(steps):
        center = -c.track_m / 2 + (i + 0.5) * dt * c.speed_m_s
        fx = fractions(x_edges, center, c.radius_m) if i < scan_steps else np.zeros(nx)
        if i < scan_steps:
            max_tail = max(max_tail, abs(1 - 2 * fx.sum() * fy.sum()))
        # Replicated ghost cells give zero normal flux at all outer faces.
        source = energy * np.outer(fy, fx)
        if c.convection_W_m2K:
            removed = dt * h * h * c.convection_W_m2K * (T[0] - c.initial_K)
            loss += 2 * removed.sum()
            source -= removed
        if c.latent_J_kg:
            laplace(phi, output=delta, mode="nearest")
            delta *= dt / (h * h * c.density_kg_m3)
            delta[0] += source / (h**3 * c.density_kg_m3)
            H += delta
            if H.max() > enthalpies[-1] or H.min() < enthalpies[0]:
                raise ArithmeticError("Enthalpy outside inversion bounds")
            phi = np.interp(H, enthalpies, potentials)
            T = np.interp(H, enthalpies, temperatures)
        else:
            laplace(T, output=delta, mode="nearest")
            delta *= c.alpha * dt / h**2
            delta[0] += source / capacity
            T += delta
        if i + 1 in frame_steps:
            frames.append(T[0].copy())
        np.maximum(envelope, T[:, :, mid], out=envelope)
        history[i + 1] = T[0, 0, mid]
        peak = max(peak, T.max())
        boundary_peak = max(
            boundary_peak,
            T[-1].max(),
            T[:, -1].max(),
            T[:, :, 0].max(),
            T[:, :, -1].max(),
        )
    if not np.isfinite(T).all():
        raise ArithmeticError("Non-finite temperature")
    absorbed = energy * scan_steps
    stored = 2 * capacity * (T - c.initial_K).sum()
    warnings = []
    if c.latent_J_kg:
        stored = 2 * c.density_kg_m3 * h**3 * H.sum()
        if peak > KNOTS[-2] or c.initial_K < KNOTS[0]:
            warnings.append("properties_extrapolated")
    if peak > c.warning_K:
        warnings.append("high_temperature")
    if boundary_peak - c.initial_K > 0.01 * (peak - c.initial_K):
        warnings.append("outer_boundary_heating")
    if history[-1] >= c.solidus_K:
        warnings.append("section_still_hot")
    summary = {
        "cooling_K_s": cooling(np.arange(steps + 1) * dt, history, c.solidus_K),
        "shape_zyx": T.shape,
        "steps": steps,
        "actual_dt_s": dt,
        "peak_cell_K": float(peak),
        "boundary_peak_K": float(boundary_peak),
        "max_missing_power_fraction": float(max_tail),
        "absorbed_J": absorbed,
        "boundary_loss_J": float(loss),
        "stored_J": float(stored),
        "relative_energy_residual": float((stored + loss - absorbed) / absorbed)
        if absorbed
        else None,
        "width_m": 2 * extent(envelope[0], c.solidus_K, h),
        "depth_m": extent(envelope[:, 0], c.solidus_K, h),
        "warnings": warnings,
        "runtime_s": perf_counter() - start,
    }
    return summary, {
        "final_K": T,
        "surface_K": np.array(frames),
        "frame_s": frame_steps * dt,
        "section_max_K": envelope,
        "probe_K": history,
        "time_s": np.arange(steps + 1) * dt,
        "x_m": x_edges[:-1] + h / 2,
        "y_m": y_edges[:-1] + h / 2,
        "z_m": (np.arange(nz) + 0.5) * h,
    }
