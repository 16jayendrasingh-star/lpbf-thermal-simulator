"""Post-observation effective property sensitivity. No fitting against transfer."""

from pathlib import Path

from ..flow_cases import evaluate
from ..ray_study import save
from .experiments import jobs as experiment_jobs
from .study import engine, signature


def jobs():
    for name, x, options in experiment_jobs("long"):
        yield name, x, dict(options, liquid_k=2.0, liquid_absorption=0.45)


if __name__ == "__main__":
    save(Path("docs/v4-effective.json"), evaluate(engine, signature(), list(jobs()), 3))
