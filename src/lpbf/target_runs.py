"""Paired V4 sensitivity experiment. Keep archived controls immutable."""

import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from .ray_study import save
from .section_study import dimensions
from .sharp import historical_simulation
from .sharp_study import digest


def jobs():
    baseline = json.loads(Path("docs/confined.json").read_text())["runs"][:14]
    for r in baseline:
        geometry = r["case"].startswith("section")
        for absorption in (0.45, 0.30):
            for step in (0.2, 0.1) if geometry else (0.2,):
                yield (
                    r["case"],
                    r["inputs"],
                    {
                        **r["settings"],
                        "integrated_beam": True,
                        "absorption": absorption,
                        "step_us": step,
                    },
                )


def run(job):
    name, inputs, opts = job
    row = {"case": name, "inputs": inputs, "settings": opts}
    key = digest() + signature() + json.dumps(row)
    folder = Path("results/targets")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (sha256(key.encode()).hexdigest() + ".json")
    if path.exists():
        return json.loads(path.read_text())
    start = perf_counter()
    fields = {}
    try:
        data = historical_simulation(*inputs, **opts, section=fields)
        row.update(data)
        row["interpolated"] = dimensions(
            fields["peak_K"], fields["air_cells"], fields["h_um"]
        )
    except (ArithmeticError, ValueError) as exc:
        row["error"] = str(exc)
    row["seconds"] = perf_counter() - start
    print(
        name,
        opts["absorption"],
        opts["step_us"],
        opts["pad_um"],
        row.get("interpolated"),
        row.get("coupling"),
        row.get("warnings", row.get("error")),
        flush=True,
    )
    if "error" not in row:
        save(path, row)
    return row


def signature():
    return sha256(
        Path(__file__).read_bytes()
        + Path(__file__).with_name("section_study.py").read_bytes()
    ).hexdigest()


def resolve(pool, tasks):
    """Expand both members of a time-step pair together. Retain every attempt."""
    tasks = list(tasks)
    history = []
    for pad in (60, 100, 140, 160):
        batch = list(
            pool.map(
                run, [(name, x, {**opts, "pad_um": pad}) for name, x, opts in tasks]
            )
        )
        history.extend(batch)
        flagged = {
            (r["case"], r["settings"]["absorption"])
            for r in batch
            if "boundary_heating" in r.get("warnings", [])
        }
        if not flagged:
            break
        tasks = [job for job in tasks if (job[0], job[2]["absorption"]) in flagged]
    return history


def main():
    with ProcessPoolExecutor(8) as pool:
        runs = resolve(pool, jobs())
    save(
        Path("docs/v4-target-runs.json"),
        {"solver": digest(), "driver": signature(), "runs": runs},
    )


if __name__ == "__main__":
    main()
