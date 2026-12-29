"""Compact temperature, flow and incident flux history for the coupled solver."""

from hashlib import sha256
from pathlib import Path

from ..pass_history import History, save_arrays
from ..ray_study import save
from .solver import simulate
from .study import signature


def record():
    inputs = (285.0, 0.96, 67.0)
    settings = {"span_um": 320.0, "cool_us": 16.0, "gas_limit": 0.5, "sections": True}
    end = (settings["span_um"] / inputs[1] + settings["cool_us"]) * 1.0e-6
    history = History(10.0, end, 81)

    def observe(time, dt, track, spot, m, t, v, flux, levels):
        if (
            len(history.frames) == len(history.schedule)
            or time + dt + 1.0e-15 < history.schedule[len(history.frames)]
        ):
            return
        history(
            time,
            dt,
            None if spot is None else spot[1],
            len(m) - m.sum(axis=0),
            flux,
            0.0,
            0.0,
            m,
            t,
            v,
        )

    result = simulate(*inputs, observer=observe, **settings)
    path = Path("docs/v4-bounded.npz")
    save_arrays(path, **history.playback())
    save(
        path.with_suffix(".playback.json"),
        {
            "inputs": inputs,
            "settings": settings,
            "result": result,
            "solver": signature(),
            "sha256": sha256(path.read_bytes()).hexdigest(),
        },
    )


if __name__ == "__main__":
    record()
