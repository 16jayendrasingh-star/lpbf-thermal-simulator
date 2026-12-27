"""Fixed B-only calibration and transfer study."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

from .experiment import base, fingerprint
from .research import evaluate

# Lane et al., Tables 4–7. Expanded uncertainties k=2, cooling for comparison only.
OBS = {
    "A": [148, 42, 300, 1.16, 6.42, 4.49, 11.91],
    "B": [123, 36, 359, 1.08, 6.30, 3.97, 21.26],
    "C": [106, 30, 370, 1.90, 4.48, 3.26, 32.57],
}


def objective(row):
    w, d, _, _, uw, ud, _ = OBS["B"]
    return ((row["width_um"] - w) / uw) ** 2 + ((row["depth_um"] - d) / ud) ** 2


def job(spec):
    case, a, sigma, variant = spec
    power, speed = {"A": (137.9, 0.4), "B": (179.2, 0.8), "C": (179.2, 1.2)}[case]
    c = replace(base(), cooldown_s=0, power_W=power, speed_m_s=speed, absorptivity=a)
    settings = {
        "standard": {},
        "coarse": {"dx_m": 15e-6, "dt_s": 1e-6},
        "time": {"dt_s": 1e-6},
        "fine": {"dx_m": 7.5e-6, "dt_s": 1e-6},
        "large": {"depth_m": 0.00045, "half_width_m": 0.00045, "padding_m": 0.00045},
        "long": {"track_m": 0.0016},
    }
    c = replace(c, **settings[variant])
    out, _, _ = evaluate(c, sigma)
    return dict(
        case=case, a=a, sigma_um=sigma, variant=variant, inputs=asdict(c), **out
    )


def main():
    with ThreadPoolExecutor(5) as pool:
        grid = list(
            pool.map(
                job,
                [
                    ("B", a / 100, s, "standard")
                    for s in range(0, 25, 4)
                    for a in range(24, 41, 2)
                ],
            )
        )
        surface = min((r for r in grid if r["sigma_um"] == 0), key=objective)
        best = min(grid, key=objective)
        models = {
            "original": (0.35, 0),
            "surface": (surface["a"], 0),
            "distributed": (best["a"], best["sigma_um"]),
        }
        print(models, flush=True)
        specs = [
            (case, a, s, variant)
            for name, (a, s) in models.items()
            for case in "ABC"
            for variant in (
                ["standard", "time", "fine", "large", "long", "coarse"]
                if name == "distributed"
                else ["standard"]
            )
        ]
        results = list(pool.map(job, specs))
    record = {
        "models": models,
        "observations": OBS,
        "grid": grid,
        "results": results,
        "solver": fingerprint(),
        "source": {
            f: sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
            for f in ("research.py", "protocol.py")
        },
    }
    Path("docs/transfer.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
