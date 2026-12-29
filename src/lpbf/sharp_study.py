"""Compare all existing settings and resolve the sensitivity of the central case."""

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path

import numpy as np

from .ray_study import save
from .sharp import historical_simulation
from .study_keys import archive_key


def digest():
    root = Path(__file__).parent
    files = [
        root / f"{name}.py"
        for name in ("sharp", "confined", "optics3d", "track3d", "sharp_study")
    ]
    files.extend([Path("configs/in718.json"), Path("uv.lock")])
    current = sha256(b"".join(p.read_bytes() for p in files)).hexdigest()
    return archive_key(current)


def run(job):
    name, inputs, options = job
    data = {"case": name, "inputs": inputs, "settings": options}
    capture = {} if name == "section3" else None
    try:
        row = historical_simulation(*inputs, **options, capture=capture)
    except (ArithmeticError, ValueError) as exc:
        return {**data, "error": str(exc)}
    if capture is not None:
        np.savez_compressed(
            "docs/confined.npz",
            **{k: np.asarray(v, dtype=np.float32) for k, v in capture.items()},
        )
    return {**data, **row}


def main():
    original = json.loads(Path("docs/rays10.json").read_text())
    transfer = json.loads(Path("docs/v4-transfer.json").read_text())
    settings = {"h_um": 10.0, "pad_um": 60.0, "step_us": 0.2, "samples": 1}
    jobs = [(r["case"], r["inputs"], settings) for r in original]
    jobs.append(("transfer", transfer["inputs"], settings))
    for label, change in [
        ("fine", {"h_um": 8.0}),
        ("coarse", {"h_um": 12.0}),
        ("half_dt", {"step_us": 0.1}),
        ("four_rays", {"samples": 2}),
        ("wide", {"pad_um": 100.0}),
        ("narrow", {"pad_um": 0.0}),
    ]:
        jobs.append((label, original[3]["inputs"], {**settings, **change}))
    signature = digest()
    folder = Path("results/sharp") / signature
    folder.mkdir(parents=True, exist_ok=True)
    rows = {}
    with ProcessPoolExecutor(3) as pool:
        tasks = {}
        for job in jobs:
            path = folder / (sha256(json.dumps(job).encode()).hexdigest() + ".json")
            if path.exists() and (
                job[0] != "section3" or Path("docs/confined.npz").exists()
            ):
                rows[job[0]] = json.loads(path.read_text())
            else:
                tasks[pool.submit(run, job)] = path
        for f in as_completed(tasks):
            r = f.result()
            rows[r["case"]] = r
            print(
                *(
                    r.get(k)
                    for k in (
                        "case",
                        "width_um",
                        "depth_um",
                        "boundary_K",
                        "coupling",
                        "error",
                    )
                ),
                flush=True,
            )
            if "error" not in r:
                save(tasks[f], r)
    save(
        Path("docs/confined.json"),
        {"sha256": signature, "runs": [rows[j[0]] for j in jobs]},
    )


if __name__ == "__main__":
    main()
