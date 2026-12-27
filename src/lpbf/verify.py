"""Fixed-coordinate refinement with isolated time, space and domain changes."""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from scipy.interpolate import interpn

from .solver import Case, solve
from .study import reference


def check(pair):
    name, c = pair
    s, f = solve(c)
    point = [30e-6, 30e-6, 0.00036]
    probe = float(
        interpn(tuple(f[k] for k in ("z_m", "y_m", "x_m")), f["final_K"], point)[0]
    )
    if not c.latent_J_kg:
        exact = reference(c, c.track_m / c.speed_m_s, *point[::-1])
        s["error_K"] = probe - exact
    return dict(name=name, probe_K=probe, **s)


if __name__ == "__main__":
    cases = []
    for model, file in [("constant", "ammt-b"), ("phase", "in625")]:
        base = replace(
            Case(**json.loads(Path(f"configs/{file}.json").read_text())), cooldown_s=0
        )
        for label, updates in [
            ("20um", {"dx_m": 20e-6, "dt_s": 1e-6}),
            ("10um", {"dt_s": 1e-6}),
            ("7um", {"dx_m": 7e-6, "dt_s": 1e-6}),
            ("base", {}),
            ("half", {"dt_s": 0.5e-6}),
            ("long", {"track_m": 0.0016}),
            (
                "wide",
                {"padding_m": 0.00045, "depth_m": 0.00045, "half_width_m": 0.00045},
            ),
        ]:
            cases.append((model + "_" + label, replace(base, **updates)))
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(check, cases))
    Path("docs/refinement.json").write_text(json.dumps(rows, indent=2) + "\n")
