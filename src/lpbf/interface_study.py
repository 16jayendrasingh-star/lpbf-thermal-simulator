"""Manufactured neck closure and translation checks for geometric volume transport."""

from hashlib import sha256
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from .flow3d import Grid
from .plic import GeometricGrid, cavities
from .ray_study import save


def throat(n):
    """Air over a liquid with a narrow connected neck and a bulb below."""
    z, y, x = np.indices((n, n, n), dtype=float)
    r = np.hypot(x + 0.5 - n / 2, y + 0.5 - n / 2)
    gas = (
        (z < n * 0.21)
        | ((r < n * 0.0625) & (z < n * 0.62))
        | (np.hypot(z + 0.5 - n * 0.62, r) < n * 0.17)
    )
    return 1.0 - gas.astype(float)


def strain(n):
    """Inward radial strain at the throat, compensated by axial extension."""
    z, y, x = np.indices((n, n, n), dtype=float)
    envelope = np.exp(-(((z + 0.5 - 0.33 * n) / (0.09 * n)) ** 2))
    envelope -= envelope.mean(axis=0)
    u = -np.sin(2 * np.pi * (x + 1 - n / 2) / n) * envelope
    v = -np.sin(2 * np.pi * (y + 1 - n / 2) / n) * envelope
    w = -np.cumsum(u - np.roll(u, 1, axis=2) + v - np.roll(v, 1, axis=1), axis=0)
    w[-1] = 0.0
    return [w, v, u]


def closure(cls, n=24):
    a = throat(n)
    grid = cls(a.shape, 1.0)
    v = strain(n)
    dt = 0.42 / max(sum(np.abs(x) for x in v).max(), 1.0e-8)
    m = a.copy()
    e = a * 3.4
    fields = []
    history = []
    for step in range(101):
        if step % 5 == 0:
            pockets = cavities(m)
            history.append(
                {
                    "step": step,
                    "pockets": pockets,
                    "mixed": int(((m > 1.0e-3) & (m < 1 - 1.0e-3)).sum()),
                }
            )
            fields.append(m[:, n // 2].copy())
        if step < 100:
            (m, e), _ = grid.transport([m, e], v, dt)
    return {
        "history": history,
        "dt": dt,
        "div_dt": float(abs(grid.divergence(v)).max() * dt),
        "volume_error": float(m.sum() / a.sum() - 1),
        "energy_error": float(e.sum() / (3.4 * a.sum()) - 1),
    }, fields


def translate(cls, n):
    a = throat(n)
    g = cls(a.shape, 1.0)
    v = [np.zeros_like(a), np.zeros_like(a), np.full_like(a, 0.25)]
    m = a.copy()
    e = a * 5.0
    for _ in range(n):
        (m, e), _ = g.transport([m, e], v, 1.0)
    return {
        "mean_abs_error": float(np.mean(abs(m - np.roll(a, n // 4, axis=2)))),
        "energy_error": float(e.sum() / (5 * a.sum()) - 1),
        "volume_error": float(m.sum() / a.sum() - 1),
    }


def digest():
    root = Path(__file__).parent
    return sha256(
        b"".join(
            (root / f"{n}.py").read_bytes()
            for n in ("flow3d", "interface_study", "plic")
        )
    ).hexdigest()


if __name__ == "__main__":
    fig = Figure(figsize=(10, 5), layout="constrained")
    axes = fig.subplots(2, 5)
    output = {"signature": digest()}
    for i, cls in enumerate([Grid, GeometricGrid]):
        name = "Donor" if i == 0 else "PLIC"
        row, fields = closure(cls)
        output[name] = {
            "neck": row,
            "translation": {str(n): translate(cls, n) for n in (16, 24, 32)},
        }
        for ax, k in zip(axes[i], [0, 3, 6, 10, 20], strict=True):
            ax.imshow(
                fields[k], cmap="cividis", vmin=0, vmax=1, interpolation="nearest"
            )
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(f"Step {k * 5}")
            if k == 0:
                ax.set_ylabel(name)
    fig.suptitle("Prescribed neck compression  ·  dark gas, light metal", weight="bold")
    fig.savefig("docs/v4-interface.png", dpi=145)
    save(Path("docs/v4-interface.json"), output)
