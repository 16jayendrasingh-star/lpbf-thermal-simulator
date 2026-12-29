"""Repeat the moving-window controls with delayed translation."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

from .. import window
from ..flow.settings import FlowSettings, Scan
from ..flow_cases import conditions, run
from ..quality import verify_flow
from ..ray_study import save
from . import benchmark, flow

OUTPUT = Path("docs/joint-window.json")


def signature():
    key = sha256(flow.signature().encode())
    for path in (Path(window.__file__), Path(__file__)):
        key.update(path.read_bytes())
    return key.hexdigest()


def engine(inputs, settings):
    return window.solve(Scan(*inputs), FlowSettings(**settings))


def jobs():
    model = benchmark.load(Path("configs/flow-joint.json"))
    points = conditions()
    for case in ("section2", "section3"):
        for pad in (60.0, 100.0):
            yield (
                case,
                points[case],
                dict(model, sections=True, pad_um=pad, **flow.TESTS["window"]),
            )


def validate(record):
    if record["signature"] != signature():
        raise ValueError("Stale window results")
    for (name, inputs, settings), row in zip(jobs(), record["attempts"], strict=True):
        if (row["case"], row["inputs"], row["settings"]) != (name, inputs, settings):
            raise ValueError("Unmatched window setting")
        if "error" not in row:
            verify_flow(row)
            if row["window_scheme"] != "centered":
                raise ValueError("Wrong translation scheme")
    return record["attempts"]


if __name__ == "__main__":
    key = signature()
    tasks = [(engine, key, *job) for job in jobs()]
    with ProcessPoolExecutor(4) as pool:
        data = {"signature": key, "attempts": list(pool.map(run, tasks))}
    validate(data)
    save(OUTPUT, data)
