"""Optional CuPy implementation of V4 single and batched optical passes."""

from functools import cache
from pathlib import Path
from time import perf_counter

import numpy as np

from .pass_history import record
from .pass_replay import inputs, trace
from .ray_study import save
from .sharp import simulate
from .sharp_study import digest


@cache
def _kernel():
    import cupy as cp

    # Preserve the CPU intersection branch at nearly tangent contacts.
    return cp.RawKernel(
        Path(__file__).with_name("optics3d.cu").read_text(),
        "reflect",
        options=("--fmad=false",),
    )


def batch(nodes, wy=None, wx=None, *, beam=None, absorption=0.30, budget=32, samples=1):
    """Host arrays in and out. Include transfers and synchronization in timings."""
    if nodes.ndim != 3 or min(nodes.shape) < 1 or min(nodes.shape[1:]) < 2:
        raise ValueError("Expected nonempty surface patches")
    n, nr, nc = nodes.shape
    ny, nx = nr - 1, nc - 1
    if not (0 < absorption <= 1 and isinstance(budget, int) and 1 <= budget <= 256):
        raise ValueError("Invalid optical properties")
    if beam is None:
        if wy is None or wx is None or wy.ndim != 3:
            raise ValueError("Missing axis weights")
        samples = wy.shape[-1]
        if wy.shape != (n, ny, samples) or wx.shape != (n, nx, samples):
            raise ValueError("Incorrect axis weights")
    elif beam.shape != (n, ny, nx) or wy is not None or wx is not None:
        raise ValueError("Incompatible cell beam")
    rays = n * nx * ny * samples**2
    if not isinstance(samples, int) or not 1 <= samples <= 8 or rays > 100_000_000:
        raise ValueError("Invalid subcell count or batch size")
    import cupy as cp

    def device(a):
        if a is None:
            return cp.empty(1, dtype=cp.float64)
        return cp.asarray(a, dtype=cp.float64, order="C")

    flux = cp.zeros((n, ny * nx + 2), dtype=cp.float64)
    _kernel()(
        ((rays + 127) // 128,),
        (128,),
        (
            device(nodes),
            device(wy),
            device(wx),
            device(beam),
            np.int32(n),
            np.int32(ny),
            np.int32(nx),
            np.int32(samples),
            np.int32(budget),
            np.int32(beam is None),
            np.float64(absorption),
            flux,
        ),
    )
    result = flux.get()
    return result[:, :-2].reshape(n, ny, nx), result[:, -2], result[:, -1]


def bundle(nodes, beam, absorption, budget=32, samples=1, weights=None):
    """Opt-in ray_solver for sharp.simulate. Keep the CPU pressure and thermal steps."""
    kwargs = {"absorption": absorption, "budget": budget, "samples": samples}
    if beam is None:
        if weights is None or weights[0].shape[-1] != samples:
            raise ValueError("Missing or inconsistent weights")
        maps, out, rest = batch(
            nodes[None], weights[0][None], weights[1][None], **kwargs
        )
    else:
        if weights is not None:
            raise ValueError("Supply a beam or axis weights")
        maps, out, rest = batch(nodes[None], beam=beam[None], **kwargs)
    return maps[0], float(out[0]), float(rest[0])


def benchmark():
    import cupy as cp

    with np.load(record(49, 0.2)) as f:
        arrays = inputs(f, 4)
    # Include launch overhead and transfers. Use the same evenly spaced
    # real surfaces for both, outside data preparation and JIT compilation.
    arrays = tuple(
        np.ascontiguousarray(a[np.linspace(0, len(a) - 1, 128, dtype=int)])
        for a in arrays
    )

    def timed(fn):
        fn(*arrays)
        timings = []
        for _ in range(5):
            start = perf_counter()
            result = fn(*arrays)
            timings.append(perf_counter() - start)
        return float(np.median(timings)), result

    cpu, x = timed(trace)
    cuda, y = timed(batch)
    errors = [float(np.max(abs(a - b))) for a, b in zip(x, y, strict=True)]
    if max(errors) > 1e-10:
        raise ArithmeticError(f"CUDA replay disagreement {errors}")
    settings = {"span_um": 40.0, "cool_us": 2.0, "samples": 2, "integrated_beam": True}
    short = {}
    for name, kw in (("cpu", {}), ("cuda", {"ray_solver": bundle})):
        simulate(285.0, 0.96, 67.0, **settings, **kw)
        start = perf_counter()
        row = simulate(285.0, 0.96, 67.0, **settings, **kw)
        short[name] = {"seconds": perf_counter() - start, "output": row}
    return {
        "solver": digest(),
        "cupy": cp.__version__,
        "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
        "replay": {
            "frames": len(arrays[0]),
            "samples": 4,
            "cpu_s": cpu,
            "cuda_s": cuda,
            "speedup": cpu / cuda,
            "max_abs_errors": errors,
        },
        "short_inputs": [285.0, 0.96, 67.0],
        "short_settings": settings,
        "short": short,
    }


if __name__ == "__main__":
    report = benchmark()
    save(Path("docs/v4-cuda.json"), report)
    print(report["replay"])
    for name, r in report["short"].items():
        print(name, r["seconds"], r["output"]["coupling"])
