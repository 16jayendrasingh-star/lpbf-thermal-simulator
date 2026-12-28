"""IN718 optical challenge. No parameter fitting."""

import csv
import io
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

from .meltflow import simulate

FILES = {
    "dynamic_laser_coupling_data.zip": "8c4278eb621c1638465e13e87339fe0daba1dcae138f24b9c1d86c186cd74f66",
    "summary_of_data_files.csv": "abf339b8a2b36b69bc11a31e4600a3cc845dd4f705b6a96a7a543e990824f3b4",
}


def acquire(name):
    target = Path("data/raw") / name
    if target.exists():
        content = target.read_bytes()
    else:
        with urlopen("https://data.nist.gov/od/ds/mds2-3842/" + name, timeout=30) as r:
            content = r.read()
    if sha256(content).hexdigest() != FILES[name]:
        raise ValueError("Unexpected NIST file digest: " + name)
    if not target.exists():
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_bytes(content)
    return content


def measurements():
    table = csv.reader(
        acquire("summary_of_data_files.csv").decode("utf-8-sig").splitlines()
    )
    next(table)
    results = {}
    with ZipFile(io.BytesIO(acquire("dynamic_laser_coupling_data.zip"))) as archive:
        for case, p, v, d, *names in table:
            if case == "3.2" and names[-1] == names[-2]:
                names[-1] = "3_2_3sv.txt"
            if len(set(names)) != 3:
                raise ValueError("Duplicate track")
            means = []
            for name in names:
                time, signal = np.loadtxt(io.BytesIO(archive.read(name)), unpack=True)
                if not np.all(np.diff(time) > 0) or not np.isfinite(signal).all():
                    raise ValueError(name)
                fraction = (time - time[0]) / (time[-1] - time[0])
                means.append(
                    float(signal[(fraction >= 0.2) & (fraction <= 0.8)].mean())
                )
            results[case] = {
                "inputs": [float(p), float(v) / 1000, float(d)],
                "tracks": names,
                "means": means,
                "measured": float(np.mean(means)),
                "sd": float(np.std(means, ddof=1)),
            }
    return results


def task(args):
    key, inputs, kwargs = args
    try:
        row, f = simulate(*inputs, **kwargs)
    except (ValueError, ArithmeticError) as exc:
        return {"error": str(exc), "parameters": kwargs}
    if key == "0":
        np.savez_compressed("docs/v3-demo.npz", **f)
    return dict(**row, parameters=kwargs)


def main():
    obs = measurements()
    jobs = [(k, r["inputs"], {}) for k, r in obs.items()]
    variants = {
        "fixed": {"flow": False, "motion": False},
        "flow_only": {"motion": False},
        "no_flow": {"flow": False},
        "single_hit": {"budget": 1},
        "64_hits": {"budget": 64},
        "half_dt": {"step_us": 0.02},
        "fine": {"h_um": 4.0, "step_us": 0.04},
        "inertia15": {"inertia_um": 15.0},
        "inertia60": {"inertia_um": 60.0},
    }
    jobs.extend((key, obs["0"]["inputs"], kw) for key, kw in variants.items())
    with ThreadPoolExecutor(6) as pool:
        results = dict(zip((j[0] for j in jobs), pool.map(task, jobs)))
    data = {"observations": obs, "results": results, "digests": FILES}
    Path("docs/v3.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
