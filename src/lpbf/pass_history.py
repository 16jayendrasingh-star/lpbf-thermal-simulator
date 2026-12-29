"""Record the reference V4 surface at every accepted step, including cooldown."""

import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np

from .sharp import historical_simulation
from .sharp_study import digest

CASES = [(d, dt) for d in (49, 67) for dt in (0.2, 0.1)]


def save_arrays(path, **arrays):
    temp = path.with_suffix(f".{uuid4().hex}.npz")
    np.savez_compressed(temp, **arrays)
    temp.replace(path)


class History:
    """Store every incident surface and selected post-heat sections for playback."""

    def __init__(self, h_um, end_s, frames=0):
        self.h_um = h_um
        self.air = round(220 / h_um)
        self.schedule = np.linspace(0, end_s, frames)
        self.frames = []
        self.steps = []
        self.height = []

    def __call__(self, time, dt, spot, height, flux, out, rest, metal, temp, faces):
        self.steps.append(
            (
                time,
                dt,
                np.nan if spot is None else spot,
                flux.sum(),
                out,
                rest,
                temp.max(),
            )
        )
        self.height.append(height.copy())
        if (
            len(self.frames) == len(self.schedule)
            or time + dt + 1e-15 < self.schedule[len(self.frames)]
        ):
            return
        # The thermal observer samples before material transport. Keep the
        # matching post-evaporation surface, not the incident optical surface.
        nz, ny, nx = temp.shape
        top = nz - metal.sum(axis=0)
        weights = np.minimum(metal, np.maximum(0, 1.0 + metal - metal.cumsum(axis=0)))
        skin = (weights * temp).sum(axis=0)
        i = nx // 2
        j = ny // 2
        self.frames.append(
            {
                "time_us": (time + dt) * 1e6,
                "beam_um": np.nan if spot is None else spot * 1e6,
                "power_fraction": flux.copy(),
                "surface_um": (self.air - top) * self.h_um,
                "surface_K": skin,
                "along_K": np.where(metal[:, j, :] >= 0.5, temp[:, j, :], np.nan),
                "across_K": np.where(metal[:, :, i] >= 0.5, temp[:, :, i], np.nan),
                "vx": 0.5 * (faces[2, :, j, :] + np.roll(faces[2, :, j, :], 1, axis=1)),
                "vz": 0.5 * (faces[0, :, j, :] + np.roll(faces[0, :, j, :], 1, axis=0)),
            }
        )

    def playback(self):
        if not self.frames or len(self.frames) != len(self.schedule):
            raise ValueError("Incomplete frame sequence")
        frames = {
            key: np.asarray([row[key] for row in self.frames], dtype=np.float32)
            for key in self.frames[0]
        }
        _, ny, nx = frames["surface_um"].shape
        nz = frames["along_K"].shape[1]
        for name, n, origin in (
            ("x_um", nx, nx / 2),
            ("y_um", ny, ny / 2),
            ("z_um", nz, self.air),
        ):
            frames[name] = (np.arange(n) + 0.5 - origin) * self.h_um
        return frames


def record(diameter, step_us):
    inputs = [285.0, 0.96, diameter]
    opts = {
        "step_us": step_us,
        "h_um": 10.0,
        "samples": 1,
        "integrated_beam": True,
        "pad_um": 60.0,
        "span_um": 160.0,
        "cool_us": 16.0,
    }
    settings = {
        "inputs": inputs,
        "settings": opts,
        "solver": digest(),
        "recorder": sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    key = sha256(json.dumps(settings).encode()).hexdigest()
    folder = Path("results/history")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{key}.npz"
    if not path.exists():
        end_s = (opts["span_um"] / inputs[1] + opts["cool_us"]) * 1e-6
        observer = History(
            opts["h_um"], end_s, 73 if (diameter, step_us) == (49, 0.2) else 0
        )
        start = perf_counter()
        output = historical_simulation(*inputs, **opts, observer=observer)
        meta = {**settings, "seconds": perf_counter() - start, "output": output}
        arrays = observer.playback() if observer.frames else {}
        save_arrays(
            path,
            metadata=json.dumps(meta, allow_nan=False),
            steps=np.array(observer.steps),
            height=np.array(observer.height),
            **arrays,
        )
    return path


if __name__ == "__main__":
    for case in CASES:
        print(case, record(*case), flush=True)
