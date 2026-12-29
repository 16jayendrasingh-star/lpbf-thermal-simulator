"""Additional temporal check of the seven nominal integrated geometry cases."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .ray_study import save
from .sharp_study import digest
from .target_runs import jobs as primary_jobs
from .target_runs import resolve, signature


def jobs():
    for name, inputs, opts in primary_jobs():
        if opts["step_us"] == 0.1 and opts["absorption"] == 0.30:
            yield name, inputs, {**opts, "step_us": 0.05}


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool:
        rows = resolve(pool, jobs())
    save(
        Path("docs/v4-target-refinement.json"),
        {"solver": digest(), "driver": signature(), "runs": rows},
    )
