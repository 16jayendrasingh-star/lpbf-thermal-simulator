"""Test 640 µm travel without changing the base material parameters."""

from pathlib import Path

from ..flow_cases import conditions, evaluate
from ..ray_study import save
from .study import engine, signature


def jobs():
    for name, x in conditions().items():
        if name.startswith("section") or name[0].isdigit():
            yield (
                name,
                x,
                {
                    "gas_limit": 0.5,
                    "sections": True,
                    "angle_deg": 8.0 if name[0].isdigit() else 0.0,
                    "span_um": 640.0,
                    "window_um": 240.0,
                },
            )


if __name__ == "__main__":
    save(Path("docs/v4-window.json"), evaluate(engine, signature(), list(jobs()), 4))
