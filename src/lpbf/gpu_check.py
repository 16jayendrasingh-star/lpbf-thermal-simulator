"""Optional CUDA verification. Exclude compilation and initial plan creation."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .flow3d import Grid
from .track3d import solve


def benchmark(xp, values):
    g = Grid(values.shape[1:], 8e-6, xp)
    data = xp.asarray(values)

    def run():
        return g.project([x.copy() for x in data])

    run()
    times = []
    for _ in range(9):
        if xp is not np:
            xp.cuda.Stream.null.synchronize()
        start = perf_counter()
        v = run()
        if xp is not np:
            xp.cuda.Stream.null.synchronize()
        times.append(perf_counter() - start)
    return float(np.median(times)), np.array(
        [np.asarray(u) if xp is np else u.get() for u in v]
    )


def main():
    import cupy as cp

    values = np.random.default_rng(15).normal(size=(3, 48, 64, 80))
    cpu, a = benchmark(np, values)
    gpu, b = benchmark(cp, values)
    np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-10)
    rows = {}
    for backend, xp in (("cpu", np), ("cuda", cp)):
        settings = {"h_um": 10.0, "span_um": 32.0, "cool_us": 2.0}
        solve(285, 0.96, 67, xp=xp, **settings)
        start = perf_counter()
        row = solve(285, 0.96, 67, xp=xp, **settings)
        rows[backend] = {"elapsed_s": perf_counter() - start, "result": row}
    for k in ("width_um", "depth_um", "mass_loss_kg", "absorbed_J", "peak_K"):
        np.testing.assert_allclose(
            rows["cpu"]["result"][k], rows["cuda"]["result"][k], rtol=1e-6, atol=1e-18
        )
    record = {
        "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
        "cupy": cp.__version__,
        "projection_cpu_s": cpu,
        "projection_cuda_s": gpu,
        "projection_speedup": cpu / gpu,
        "max_difference": float(abs(a - b).max()),
        "short_track": rows,
    }
    Path("docs/gpu-check.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n"
    )
    print(cpu / gpu, rows["cpu"]["elapsed_s"] / rows["cuda"]["elapsed_s"])


if __name__ == "__main__":
    main()
