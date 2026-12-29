"""Heated carrier controls and optional device timing without compilation."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from .flow3d import Grid
from .layered import simulate
from .ray_study import save
from .resident import DeviceGrid
from .study_keys import archive_key
from .track3d import forcing


def signature():
    root = Path(__file__).parent
    current = sha256(
        b"".join(
            (root / f"{k}.py").read_bytes()
            for k in ("layered", "flow3d", "plic", "resident", "track3d", "layer_study")
        )
        + Path("configs/in718.json").read_bytes()
        + Path("uv.lock").read_bytes()
    ).hexdigest()
    return archive_key(current)


def verify(cp):
    rng = np.random.default_rng(410)
    shape = (13, 21, 32)
    m, t, k = rng.random((3, *shape))
    v = rng.normal(size=(3, *shape))
    v[0, -1] = 0

    def operators(xp, cls):
        g = cls(shape, 1.0e-5, xp)
        a, temp, c, velocity = map(xp.asarray, (m, t, k, v))
        if cls is DeviceGrid:
            q = g.conduction(a, c, temp)
        else:
            q = 0
            for d in range(3):
                f = (
                    xp.minimum(a, g.shift(a, d, -1))
                    * 0.5
                    * (c + g.shift(c, d, -1))
                    * (g.shift(temp, d, -1) - temp)
                )
                q = q + g.diff(f, d)
        projected = g.momentum(velocity, [a] * 3, 1.0e-6, 1.0e-7, [c] * 3)
        fields, _ = g.transport([a, temp], projected, 1.0e-7)
        f, d = (
            g.forcing(a, temp * 3000, c)
            if cls is DeviceGrid
            else forcing(g, a, temp * 3000, c)
        )
        return [q, *projected, *fields, *f, *d]

    errors = []
    for cpu, gpu in zip(operators(np, Grid), operators(cp, DeviceGrid), strict=True):
        actual = gpu.get()
        np.testing.assert_allclose(cpu, actual, atol=1.0e-9, rtol=1.0e-11)
        errors.append(float(abs(cpu - actual).max()))
    return errors


def benchmark():
    import cupy as cp

    result = {
        "signature": signature(),
        "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
        "cupy": cp.__version__,
        "field_errors": verify(cp),
        "comparisons": [],
    }
    for h in (12.0, 8.0):
        settings = {
            "h_um": h,
            "span_um": 24.0,
            "layers": 2,
            "thickness_um": 24.0,
            "dwell_us": 2.0,
        }
        row = {"settings": settings, "inputs": [180.0, 0.96, 90.0]}
        for name, xp in (("cpu", np), ("gpu", cp)):

            def run(xp=xp, row=row, settings=settings):
                return simulate(*row["inputs"], xp=xp, **settings)

            run()
            times = []
            for _ in range(3):
                cp.cuda.Stream.null.synchronize()
                start = perf_counter()
                output = run()
                cp.cuda.Stream.null.synchronize()
                times.append(perf_counter() - start)
            row[name] = output
            row[name + "_seconds"] = times
        for key in ["peak_K", "absorbed_J", "evaporated_kg", "max_cfl", "boundary_K"]:
            np.testing.assert_allclose(
                row["cpu"][key], row["gpu"][key], rtol=1.0e-6, atol=1.0e-18
            )
        for a, b in zip(row["cpu"]["layers"], row["gpu"]["layers"], strict=True):
            np.testing.assert_allclose(
                list(a.values()), list(b.values()), rtol=1.0e-6, atol=1.0e-18
            )
        row["speedup"] = float(
            np.median(row["cpu_seconds"]) / np.median(row["gpu_seconds"])
        )
        result["comparisons"].append(row)
        print(h, row["speedup"], flush=True)
    return result


def study():
    results = []
    for layers in (1, 2, 3):
        for geometric in (False, True):
            options = {
                "layers": layers,
                "geometric": geometric,
                "thickness_um": 24 if layers > 1 else 0,
                "span_um": 24.0,
                "dwell_us": 2.0,
            }
            inputs = [180.0, 0.96, 90.0]
            record = {"inputs": inputs, "settings": options}
            try:
                record.update(simulate(*inputs, **options))
            except ArithmeticError as exc:
                record["error"] = str(exc)
            results.append(record)
            print(layers, geometric, record.get("error", "ok"), flush=True)
    return {"signature": signature(), "attempts": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    if parser.parse_args().gpu:
        save(Path("docs/v4-device.json"), benchmark())
    else:
        save(Path("docs/v4-recoat.json"), study())
