"""Additional 4 µm, fine time and matched adaptive checks."""

from pathlib import Path

from ..flow_cases import conditions, evaluate
from ..ray_study import save
from .study import engine, signature


def jobs():
    inputs = conditions()
    for name in ["section2", "section3"]:
        for h, dt, adaptive in [
            (4.0, 0.1, False),
            (5.0, 0.05, False),
            (5.0, 0.1, True),
            (5.0, 0.1, False),
        ]:
            yield (
                name,
                inputs[name],
                {
                    "gas_limit": 0.5,
                    "sections": True,
                    "angle_deg": 0.0,
                    "h_um": h,
                    "step_us": dt,
                    **({"adaptive": True} if adaptive else {}),
                },
            )


if __name__ == "__main__":
    save(Path("docs/v4-fine.json"), evaluate(engine, signature(), list(jobs()), 3))
