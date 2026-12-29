"""Supplemental V4 geometry checks for fixed integrated-beam variants."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .ray_study import save
from .sharp_scores import load
from .sharp_study import digest
from .target_runs import resolve, signature


def jobs():
    study = load("in718-supplement.json")
    extra = [r["observed"] for r in study["rows"]]
    extra.append({"case": "transfer", "inputs": load("v4-transfer.json")["inputs"]})
    for row in extra:
        yield (
            row["case"],
            row["inputs"],
            {
                "h_um": 10.0,
                "step_us": 0.2,
                "samples": 1,
                "integrated_beam": True,
                "pad_um": 60.0,
                "absorption": 0.30,
            },
        )


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        rows = resolve(pool, jobs())
    save(
        Path("docs/v4-target-transfer.json"),
        {"solver": digest(), "driver": signature(), "runs": rows},
    )
