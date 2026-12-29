"""Post-protocol reflection experiment with input- and source-keyed checkpoints."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from .track3d import solve


def run(job):
    name, inputs, h, pad = job
    result = {"case": name, "inputs": inputs}
    try:
        return {**result, **solve(*inputs, h_um=h, pad_um=pad, reflections=True)}
    except (ArithmeticError, ValueError) as exc:
        return {**result, "error": str(exc)}


def digest():
    source = Path(__file__).parent
    files = [
        source / name
        for name in (
            "flow3d.py",
            "track3d.py",
            "reflections.py",
            "meltflow.py",
            "ray_study.py",
        )
    ]
    files.extend([Path("configs/in718.json"), Path("uv.lock")])
    return sha256(b"".join(p.read_bytes() for p in files)).hexdigest()


def save(path, data):
    temp = path.with_suffix("." + uuid4().hex + ".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def study(fine=False):
    geometry = json.loads(Path("docs/sections.json").read_text())["rows"]
    optical = json.loads(Path("docs/v3.json").read_text())["observations"]
    h, pad = (8.0, 80.0) if fine else (10.0, 0.0)
    jobs = [("section" + str(i), r["inputs"], h, pad) for i, r in enumerate(geometry)]
    jobs.extend((k, v["inputs"], h, pad) for k, v in optical.items())
    folder = Path("results/ray-checkpoints") / digest()
    folder.mkdir(parents=True, exist_ok=True)
    rows = {}
    with ProcessPoolExecutor(3) as pool:
        todo = {}
        for job in jobs:
            path = folder / (sha256(json.dumps(job).encode()).hexdigest() + ".json")
            if path.exists():
                rows[job[0]] = json.loads(path.read_text())
            else:
                todo[pool.submit(run, job)] = path
        for future in as_completed(todo):
            row = future.result()
            print(row["case"], row.get("steps"), row.get("error"), flush=True)
            rows[row["case"]] = row
            if "error" not in row:
                save(todo[future], row)
    save(
        Path("docs/rays3d.json" if fine else "docs/rays10.json"),
        [rows[j[0]] for j in jobs],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fine", action="store_true")
    study(parser.parse_args().fine)
