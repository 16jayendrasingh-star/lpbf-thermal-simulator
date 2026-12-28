"""V3 transverse slice. Depth and displacement are positive into the plate."""

import json
from functools import lru_cache
from math import ceil, exp, pi, sqrt
from pathlib import Path

import numpy as np
from numba import njit
from scipy.special import erf

from .moving import diffuse, move, thickness
from .resolved import losses
from .stage3_study import tabulated_in718_properties

MU = 0.006
GAMMA = 1.8
DGDT = -3.7e-4
RHO = 8190.0
TS = 1533.15
TL = 1609.15
K = 23.8


@njit(cache=True)
def trace(height, incident, h, absorption, budget):
    """Trace one vertical ray per cell against a piecewise linear surface."""
    n = len(incident)
    captured = np.zeros(n)
    escape = unresolved = 0.0
    for i in range(n):
        power = incident[i]
        if power == 0:
            continue
        j = i
        x = (i + 0.5) * h
        z = (height[i] + height[i + 1]) * 0.5
        vx, vz = 0.0, 1.0
        for _ in range(budget):
            captured[j] += power * absorption
            power *= 1 - absorption
            slope = (height[j + 1] - height[j]) / h
            dot = (vz - vx * slope) / (1 + slope * slope)
            vx += 2 * dot * slope
            vz -= 2 * dot
            if abs(vx) < 1e-14:
                escape += power
                power = 0.0
                break
            direction = 1 if vx > 0 else -1
            j += direction
            while 0 <= j < n:
                m = (height[j + 1] - height[j]) / h
                den = vz - vx * m
                if den > 1e-14:
                    distance = (height[j] + m * (x - j * h) - z) / den
                    hit = x + vx * distance
                    if (
                        distance > 1e-9 * h
                        and j * h - 1e-12 * h <= hit <= (j + 1) * h + 1e-12 * h
                    ):
                        x = hit
                        z += vz * distance
                        break
                j += direction
            if j < 0 or j >= n:
                escape += power
                power = 0.0
                break
        unresolved += power
    return captured, escape, unresolved


@njit(cache=True)
def stream(T, skin, h):
    """A closed recirculation cell driven by thermocapillary shear."""
    nz, n = T.shape
    psi = np.zeros((nz + 1, n + 1))
    for j in range(1, n):
        d = 0
        while d < nz and min(T[d, j - 1], T[d, j]) > TS:
            d += 1
        if d < 2:
            continue
        depth = d * h
        shear = DGDT * (skin[j] - skin[j - 1]) / h
        # |tau| = 4 mu |u|/D + rho u², with a signed tangential velocity.
        visc = 4 * MU / depth
        u = 2 * shear / (visc + sqrt(visc * visc + 4 * RHO * abs(shear)))
        for k in range(1, d):
            psi[k, j] = u * (k * h) * (1 - k / d) ** 2
    return psi


@njit(cache=True)
def advect(U, psi, h, dt, delta):
    """Shared upwind face fluxes of specific enthalpy; no normal boundary flow."""
    nz, n = U.shape
    vmax = 0.0
    for k in range(nz):
        for j in range(n):
            if j:
                u = (psi[k + 1, j] - psi[k, j]) / h
                f = dt / h * u * (U[k, j - 1] if u > 0 else U[k, j])
                delta[k, j - 1] -= f
                delta[k, j] += f
                vmax = max(vmax, abs(u))
            if k:
                w = (psi[k, j] - psi[k, j + 1]) / h
                f = dt / h * w * (U[k - 1, j] if w > 0 else U[k, j])
                delta[k - 1, j] -= f
                delta[k, j] += f
                vmax = max(vmax, abs(w))
    if 4 * vmax * dt / h > 0.95:
        raise ArithmeticError("Advective CFL exceeded")
    return vmax


@njit(cache=True)
def graph_curvature(left, middle, right, h):
    """Negative gradient of polygon length per projected width (depth positive)."""
    before = (middle - left) / h
    after = (right - middle) / h
    return (after / sqrt(1 + after**2) - before / sqrt(1 + before**2)) / h


@njit(cache=True)
def project_pool(height, velocity, first, stop, floor, dt):
    """Least-change projection onto zero net flow and one-sided speed limits."""
    free = np.ones(stop - first, np.bool_)
    fixed_sum = 0.0
    count = stop - first
    while count:
        total = fixed_sum
        for j in range(first, stop):
            if free[j - first]:
                total += velocity[j]
        shift = total / count
        changed = False
        for j in range(first, stop):
            if free[j - first]:
                bound = (floor[j] - height[j]) / dt
                if velocity[j] - shift > bound:
                    velocity[j] = bound
                    fixed_sum += bound
                    free[j - first] = False
                    count -= 1
                    changed = True
        if not changed:
            for j in range(first, stop):
                if free[j - first]:
                    velocity[j] -= shift
            break
    for j in range(first, stop):
        height[j] += dt * velocity[j]
    return stop - first - count


@njit(cache=True)
def deform(height, velocity, skin, h, dt, inertia, geometric=False, floor=None):
    """Pinned damped capillary membrane with volume projection on mobile nodes."""
    n = len(skin)
    active = np.zeros(n + 1, np.bool_)
    total = 0.0
    count = 0
    for j in range(1, n):
        temp = (skin[j - 1] + skin[j]) * 0.5
        if temp < TS:
            velocity[j] = 0.0
            continue
        active[j] = True
        recoil = (
            0.54
            * 101325
            * exp(6465000 * 0.0622 / 8.314462618 * (1 / 3000.0 - 1 / temp))
        )
        if geometric:
            curvature = graph_curvature(height[j - 1], height[j], height[j + 1], h)
        else:
            curvature = (height[j + 1] + height[j - 1] - 2 * height[j]) / (h * h)
        # Linear viscous and quadratic form drag per projected area.
        trial = velocity[j] + dt * (recoil + GAMMA * curvature) / (RHO * inertia)
        linear = 1 + dt * 4 * MU / (RHO * inertia**2)
        velocity[j] = (
            2 * trial / (linear + sqrt(linear**2 + 4 * dt * abs(trial) / inertia))
        )
        total += velocity[j]
        count += 1
    if floor is not None:
        contacts = 0
        j = 1
        while j < n:
            if not active[j]:
                j += 1
                continue
            first = j
            while j < n and active[j]:
                j += 1
            contacts += project_pool(height, velocity, first, j, floor, dt)
        return contacts
    if count:
        for j in range(1, n):
            if active[j]:
                velocity[j] -= total / count
                height[j] += dt * velocity[j]
    return 0


@njit(cache=True, nogil=True)
def evolve(
    incident,
    h,
    dt,
    enthalpy,
    temp,
    phi,
    flow,
    motion,
    budget,
    inertia,
    nz,
    frames,
    geometric,
    constrained,
    moving,
):
    steps, n = incident.shape
    U = np.zeros((nz, n))
    T = np.full_like(U, 298.15)
    P = np.zeros_like(U)
    delta = np.zeros_like(U)
    height = np.zeros(n + 1)
    velocity = np.zeros(n + 1)
    skin = np.full(n, 298.15)
    peak = skin.copy()
    envelope = T.copy()
    snapshots = np.empty((len(frames), nz, n))
    circulation = np.zeros((len(frames), nz + 1, n + 1))
    surfaces = np.empty((len(frames), n + 1))
    history = np.zeros((steps, 6))
    captured = escaped = remaining = evaporated = radiated = 0.0
    vmax = slope = drift = edge = 0.0
    frame = 0
    floor = np.zeros(n + 1)
    contact_steps = 0
    dz = np.full(n, h)
    substeps = 0
    penetration = 0.0
    melted = np.zeros(n, np.bool_)
    for it in range(steps):
        old = height.copy()
        if moving and dz.min() < 0.5 * h:
            raise ArithmeticError("Compressed grid exceeds diffusion limit")
        absorbed, out, rest = trace(height, incident[it], h, 0.30, budget)
        captured += absorbed.sum()
        escaped += out
        remaining += rest
        for j in range(n):
            # Solve half-cell resistance and nonlinear losses using a bracket.
            area = sqrt(1 + ((height[j + 1] - height[j]) / h) ** 2)
            upper = T[0, j] + absorbed[j] / (2 * K * area) * (dz[j] / h)
            lo = 298.15
            hi = upper
            if upper > 500:
                for _ in range(26):
                    mid = 0.5 * (lo + hi)
                    vap, rad = losses(mid)
                    if mid + (vap + rad) * dz[j] / (2 * K) > upper:
                        hi = mid
                    else:
                        lo = mid
            skin[j] = hi
            peak[j] = max(peak[j], hi)
            vap, rad = losses(hi)
            vap *= area
            rad *= area
            evaporated += vap * h
            radiated += rad * h
            delta[0, j] = dt * (absorbed[j] / h - vap - rad) / (h * RHO)
        if flow:
            vmax = max(vmax, advect(U, stream(T, skin, h), h, dt, delta))
        if motion:
            if constrained:
                # Maximum contiguous molten thickness seen so far on both sides.
                for j in range(1, n):
                    depth = 0.0
                    for k in range(nz):
                        local = min(T[k, j - 1], T[k, j])
                        if local <= TS:
                            break
                        depth += min(dz[j - 1], dz[j]) * min(
                            1.0, (local - TS) / (TL - TS)
                        )
                    floor[j] = max(floor[j], depth)
                if deform(height, velocity, skin, h, dt, inertia, geometric, floor):
                    contact_steps += 1
            else:
                deform(height, velocity, skin, h, dt, inertia, geometric)
        drift = max(drift, abs(height.sum()))
        for j in range(n):
            slope = max(slope, abs(height[j + 1] - height[j]) / h)
        if moving:
            diffuse(P, dz, h, dt / (RHO * h * h), delta)
            for k in range(nz):
                for j in range(n):
                    U[k, j] += delta[k, j] * h / dz[j]
                    delta[k, j] = 0.0
            substeps = max(substeps, move(U, old, height, h))
            dz = thickness(height, h, nz)
        else:
            for k in range(nz):
                for j in range(n):
                    lap = (
                        P[max(k - 1, 0), j]
                        + P[min(k + 1, nz - 1), j]
                        + P[k, max(0, j - 1)]
                        + P[k, min(n - 1, j + 1)]
                        - 4 * P[k, j]
                    )
                    U[k, j] += delta[k, j] + dt / (RHO * h * h) * lap
                    delta[k, j] = 0.0
        for k in range(nz):
            for j in range(n):
                u = U[k, j]
                if not 0 <= u < enthalpy[-1]:
                    raise ArithmeticError("Outside enthalpy table")
                idx = np.searchsorted(enthalpy, u, side="right") - 1
                f = (u - enthalpy[idx]) / (enthalpy[idx + 1] - enthalpy[idx])
                T[k, j] = temp[idx] + f * (temp[idx + 1] - temp[idx])
                P[k, j] = phi[idx] + f * (phi[idx + 1] - phi[idx])
                if moving and T[k, j] >= TS:
                    melted[j] = True
                    # Lower face of the deepest solidus cell in the plate frame.
                    penetration = max(penetration, nz * h - (nz - k - 1) * dz[j])
                envelope[k, j] = max(envelope[k, j], T[k, j])
        edge = max(edge, T[-1].max(), T[:, 0].max(), T[:, -1].max())
        history[it, 0] = height.max()
        history[it, 1] = skin.max()
        history[it, 2] = absorbed.sum()
        history[it, 3] = incident[it].sum()
        history[it, 4] = out
        history[it, 5] = rest
        if frame < len(frames) and frames[frame] == it:
            if flow:
                circulation[frame] = stream(T, skin, h)
            snapshots[frame] = T
            surfaces[frame] = height
            frame += 1
    return (
        history,
        snapshots,
        surfaces,
        circulation,
        envelope,
        peak,
        (U * dz).sum() * RHO * h if moving else U.sum() * RHO * h * h,
        np.array([captured, escaped, remaining, evaporated, radiated]) * dt,
        vmax,
        slope,
        drift,
        edge,
        contact_steps,
        substeps,
        penetration,
        melted,
    )


@lru_cache(maxsize=1)
def material():
    path = Path(__file__).with_name("in718.json")
    if not path.exists():
        path = Path(__file__).resolve().parents[2] / "configs/in718.json"
    cfg = json.loads(path.read_text())
    if (
        cfg["density_kg_m3"],
        cfg["solidus_K"],
        cfg["liquidus_K"],
        cfg["initial_K"],
        cfg["k_W_mK"][-1],
    ) != (RHO, TS, TL, 298.15, K):
        raise ValueError("Thermal table disagrees with slice constants")
    return tabulated_in718_properties(cfg)


def simulate(
    power,
    speed,
    diameter,
    *,
    h_um=5.0,
    step_us=0.04,
    flow=True,
    motion=True,
    budget=32,
    inertia_um=30.0,
    margin_um=300.0,
    geometric=False,
    constrained=False,
    moving=False,
):
    if (
        not all(
            np.isfinite(x) and x > 0
            for x in (power, speed, diameter, h_um, step_us, inertia_um, margin_um)
        )
        or not isinstance(budget, int)
        or isinstance(budget, bool)
        or not 1 <= budget <= 256
    ):
        raise ValueError("Invalid slice parameters")
    if moving and not (motion and geometric and constrained):
        raise ValueError("Moving grid requires constrained geometric motion")
    props = material()
    h = h_um * 1e-6
    w = diameter * 0.5e-6
    inertia = inertia_um * 1e-6
    duration = 6 * w / speed
    if min(h, w, inertia, step_us * 1e-6, duration) <= 0 or not np.isfinite(duration):
        raise ValueError("Unrepresentable slice parameters")
    count = duration / (step_us * 1e-6)
    if not 1 < count <= 1e6 or margin_um / h_um > 1000:
        raise ValueError("Slice exceeds time or memory limits")
    steps = ceil(count)
    dt = duration / steps
    if (
        h > w / 5
        or margin_um < 2 * diameter
        or dt > min(h * sqrt(RHO * inertia / GAMMA) * 0.5, h * h / (8 * 7e-6))
    ):
        raise ValueError("Insufficient resolution or stability")
    nz = ceil(margin_um / h_um)
    n = 2 * nz
    if n * nz * steps > 5e8 or n * nz * min(61, steps) > 16_000_000:
        raise ValueError("Slice exceeds CPU budget")
    t = (np.arange(steps) + 0.5) * dt - duration / 2
    edges = (np.arange(n + 1) - nz) * h
    incident = (
        power
        * sqrt(2 / pi)
        / w
        * np.exp(-2 * (speed * t / w) ** 2)[:, None]
        * np.diff(erf(sqrt(2) * edges / w))[None, :]
        / 2
    )
    frames = np.unique(np.linspace(0, steps - 1, 61, dtype=int))
    (
        hist,
        snap,
        shapes,
        psi,
        envelope,
        peak,
        stored,
        energy,
        vmax,
        slope,
        drift,
        edge,
        contact_steps,
        substeps,
        penetration,
        melted,
    ) = evolve(
        incident,
        h,
        dt,
        props["H"],
        props["t"],
        props["P"],
        flow,
        motion,
        budget,
        inertia,
        nz,
        frames,
        geometric,
        constrained,
        moving,
    )
    incoming = incident.sum() * dt
    capture, escape, trapped, vap, rad = energy
    residual = (stored + vap + rad - capture) / incoming
    optical = (capture + escape + trapped) / incoming - 1
    if (
        not np.all(np.isfinite([residual, optical, drift, slope, edge, vmax]))
        or max(abs(residual), abs(optical)) > 1e-8
    ):
        raise ArithmeticError("Energy balance failed")
    if drift * h > 1e-10 * n * nz * h * h:
        raise ArithmeticError("Volume balance failed")
    warnings = []
    if contact_steps:
        warnings.append("melt_limit_active")
    if slope > 1:
        warnings.append("steep_wall")
    if hist[:, 0].max() > margin_um * 1e-6:
        warnings.append("displacement_exceeds_domain")
    if peak.max() > 3186.15:
        warnings.append("above_boiling_proxy")
    if edge - 298.15 > 0.01 * (peak.max() - 298.15):
        warnings.append("boundary_heating")
    if trapped / incoming > 1e-4:
        warnings.append("bounce_limit")
    row = {
        "warnings": warnings,
        "contact_steps": contact_steps,
        "steps": steps,
        "coupling": capture / incoming,
        "escape": escape / incoming,
        "unresolved": trapped / incoming,
        "input_J_m": incoming,
        "stored_J_m": stored,
        "vapor_J_m": vap,
        "radiation_J_m": rad,
        "thermal_residual": residual,
        "optical_residual": optical,
        "speed_max_m_s": vmax,
        "peak_K": peak.max(),
        "max_slope": slope,
        "max_displacement_um": hist[:, 0].max() * 1e6,
        "volume_drift_m2": drift * h,
        "edge_K": edge,
        "width_um": (peak >= TS).sum() * h_um,
        "relative_depth_um": (envelope >= TS).any(axis=1).sum() * h_um,
    }
    if moving:
        row["max_remap_substeps"] = substeps
        row["fusion_depth_um"] = penetration * 1e6
        row["fusion_width_um"] = melted.sum().item() * h_um
        del row["relative_depth_um"]
    return row, {
        "time_s": t,
        "history": hist,
        "frames": frames,
        "T_K": snap,
        "stream_m2_s": psi,
        "height_m": shapes,
        "edges_m": edges,
    }
