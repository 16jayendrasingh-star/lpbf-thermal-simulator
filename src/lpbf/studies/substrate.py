"""Isolate the contribution of uplift to the projected fusion width."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from ..flow.materials import ROOM
from ..flow.solver import FlowSettings, Scan, Simulation
from ..flow_cases import run
from ..ray_study import save
from . import flow, stability

OUTPUT = Path("docs/joint-substrate.json")


def substrate(planes):
    """Keep the original depth coordinate and mask the initially empty rows."""
    peak = planes.middle.copy()
    peak[: planes.air] = ROOM
    return planes.measure(peak)


def engine(inputs, settings):
    simulation = Simulation(Scan(*inputs), FlowSettings(**settings), None)
    row = simulation.run()
    return dict(row, substrate=substrate(simulation.planes))


def signature():
    return sha256(flow.signature().encode() + Path(__file__).read_bytes()).hexdigest()


def controls():
    for group in ("resolution", "finest"):
        for row in stability.candidate(group):
            opts = row["settings"]
            if (
                row["case"] in ("section3", "section5")
                and opts["h_um"] in (4, 3.5)
                and opts["step_us"] == 0.1
            ):
                yield row


def validate(data):
    if data["signature"] != signature():
        raise ValueError("Stale substrate comparison")
    for ref, row in zip(controls(), data["attempts"], strict=True):
        for key in ("case", "inputs", "settings"):
            if ref[key] != row[key]:
                raise ValueError("Mismatched substrate comparison")
        if "error" in row:
            continue
        flow.verify_flow(row)
        for key in ("interpolated", "midpoint"):
            for axis in ("width_um", "depth_um"):
                if not np.isclose(ref[key][axis], row[key][axis], rtol=0, atol=1e-6):
                    raise ValueError("Original geometry changed")
    return data["attempts"]


if __name__ == "__main__":
    key = signature()
    tasks = [(engine, key, r["case"], r["inputs"], r["settings"]) for r in controls()]
    with ProcessPoolExecutor(2) as pool:
        study = {"signature": key, "attempts": list(pool.map(run, tasks))}
    validate(study)
    save(OUTPUT, study)
