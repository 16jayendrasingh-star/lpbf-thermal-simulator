"""Frozen mesh, physics and supplemental spot-size comparisons."""

import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from .resolved import run


def design():
    jobs = {}
    for label, p, v in [("A", 137.9, 0.4), ("B", 179.2, 0.8), ("C", 179.2, 1.2)]:
        for h in (10, 7.5, 5, 4.2):
            jobs[f"{label}_mesh{h}"] = (p, v, 170, h, 0.5, "loss", 450)
        for model in ("control", "liquid"):
            jobs[f"{label}_{model}"] = (p, v, 170, 5, 0.5, model, 450)
        jobs[f"{label}_time"] = (p, v, 170, 5, 0.25, "loss", 450)
        jobs[f"{label}_large"] = (p, v, 170, 5, 0.5, "loss", 600)
    for i, d in json.loads(Path("configs/spot-sizes.json").read_text()).items():
        for model in ("control", "loss"):
            jobs[f"row{i}_{model}"] = (195, 0.8, d, 5, 0.5, model, 450)
    return jobs


def execute(item):
    key, args = item
    folder = Path("results/resolution")
    folder.mkdir(exist_ok=True, parents=True)
    fingerprint = sha256(repr(args).encode())
    for file in ("resolved.py", "material.py", "research.py", "solver.py"):
        fingerprint.update(Path(__file__).with_name(file).read_bytes())
    fingerprint.update(Path("uv.lock").read_bytes())
    digest = fingerprint.hexdigest()
    target = folder / (digest + ".json")
    if target.exists():
        try:
            saved = json.loads(target.read_text())
            if (
                saved["digest"] == digest
                and saved["checksum"]
                == sha256(
                    json.dumps(saved["result"], sort_keys=True).encode()
                ).hexdigest()
            ):
                return saved["result"]
        except (ValueError, TypeError, KeyError):
            pass
    start = perf_counter()
    try:
        result = run(*args)
    except (ArithmeticError, ValueError) as e:
        print(key, str(e), flush=True)
        return {"error": str(e), "settings": args}
    result["seconds"] = perf_counter() - start
    tmp = folder / uuid4().hex
    checksum = sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
    tmp.write_text(
        json.dumps(
            {"digest": digest, "checksum": checksum, "result": result}, allow_nan=False
        )
    )
    tmp.replace(target)
    print(key, round(result["seconds"], 1), flush=True)
    return result


if __name__ == "__main__":
    jobs = design()
    with ThreadPoolExecutor(9) as pool:
        rows = dict(zip(jobs, pool.map(execute, jobs.items())))
    Path("docs/resolution.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )
