"""Secondary checks after observing failures of the initial numerical tolerances."""

from pathlib import Path

from ..flow_cases import conditions, evaluate
from ..ray_study import save
from .study import engine, signature


def jobs():
    inputs = conditions()
    opts = {"gas_limit": 0.5, "sections": True, "angle_deg": 0.0}
    for h, step in [(4.0, 0.05), (5.0, 0.025), (5.0, 0.05), (4.0, 0.1)]:
        yield "section2", inputs["section2"], dict(opts, h_um=h, step_us=step)
    for q in (0.5, 0.25, 0.125, 0.1):
        yield "section3", inputs["section3"], dict(opts, gas_limit=q)
    for n in (320.0, 400.0, 480.0, 560.0, 640.0):
        yield (
            "section3",
            inputs["section3"],
            dict(opts, span_um=n, window_um=240.0, gas_limit=0.125),
        )


if __name__ == "__main__":
    save(Path("docs/v4-followup.json"), evaluate(engine, signature(), list(jobs()), 3))
