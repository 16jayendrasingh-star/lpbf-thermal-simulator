"""Forecast EOS single tracks before extracting any numerical outcome."""

import json
from hashlib import sha256
from pathlib import Path

import pandas as pd

from ..flow_cases import evaluate
from ..ray_study import save
from ..target_models import Observation, Setting, fit, predict
from .eos_integrity import verify
from .results import check, usable
from .study import engine, signature

PROTOCOL = Path("docs/v4-eos-protocol.md")
FORECAST = Path("docs/v4-eos-forecast.json")


def jobs():
    for case, v in zip("ABC", (0.4, 0.8, 1.2), strict=True):
        for beam in (100.0, 90.0, 110.0):
            yield (
                case,
                [195.0, v, beam],
                {"gas_limit": 0.5, "sections": True, "span_um": 320.0},
            )


def provenance():
    return {
        p.as_posix(): sha256(p.read_bytes()).hexdigest()
        for p in (
            PROTOCOL,
            Path("src/lpbf/coupled/eos.py"),
            Path("src/lpbf/target_models.py"),
            Path("docs/v4-targets.csv"),
        )
    }


def forecast():
    if FORECAST.exists():
        raise FileExistsError("Preserve the existing transfer forecast")
    rows = pd.read_csv("docs/v4-targets.csv", dtype={"campaign": str})
    study = evaluate(engine, signature(), list(jobs()), 3)
    data = check(study, signature(), jobs())
    predictions = []
    for r in data:
        point = Setting(*r["inputs"])
        for metric in ("width_um", "depth_um"):
            train = [
                Observation(
                    Setting(x.power_W, x.speed_m_s, x.beam_um),
                    x.measured,
                    {},
                    metric,
                    "2022",
                )
                for x in rows.itertuples()
                if x.campaign == "2022" and x.metric == metric
            ]
            scale = fit(train, metric, hybrid=False, exclude=point)
            predictions.append(
                {
                    "case": r["case"],
                    "beam_um": point.beam_um,
                    "metric": metric,
                    "raw": r["interpolated"][metric] if usable(r) else None,
                    "scaling": predict(scale, metric, point),
                }
            )
    save(
        FORECAST,
        {"study": study, "provenance": provenance(), "predictions": predictions},
    )


def read():
    data = json.loads(FORECAST.read_text())
    verify(data["provenance"], provenance())
    check(data["study"], signature(), jobs())
    return pd.DataFrame(data["predictions"])


if __name__ == "__main__":
    forecast()
