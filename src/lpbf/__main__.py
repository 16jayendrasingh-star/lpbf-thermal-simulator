import argparse
import json
import platform
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

import numpy as np
import scipy
from matplotlib.figure import Figure

from .experiment import fingerprint
from .solver import Case, solve


def plot(c, f, path):
    fig = Figure(figsize=(10, 4), layout="constrained")
    a, b = fig.subplots(1, 2)
    section = f["section_max_K"]
    full = np.hstack((section[:, ::-1], section))
    y = np.r_[-f["y_m"][::-1], f["y_m"]] * 1e6
    z = f["z_m"] * 1e6
    im = a.pcolormesh(y, z, full, cmap="inferno", shading="nearest")
    if full.max() > c.solidus_K > full.min():
        a.contour(y, z, full, [c.solidus_K], colors="cyan")
    a.invert_yaxis()
    a.set(
        aspect="equal",
        xlabel="Transverse position (µm)",
        ylabel="Depth (µm)",
        title="Mid-track maximum temperature",
    )
    fig.colorbar(im, ax=a, label="K", shrink=0.7)
    b.plot(f["time_s"] * 1e3, f["probe_K"], color="#166484")
    b.axhline(c.solidus_K, ls="--", label="Solidus", color="#008da9")
    b.axhline(c.warning_K, ls=":", label="Warning threshold", color="#bb3820")
    b.set(
        xlabel="Time (ms)",
        ylabel="Temperature (K)",
        title="Mid-track cell nearest the surface",
    )
    b.legend()
    fig.suptitle(
        "IN625 enthalpy model"
        if c.latent_J_kg
        else "Constant-property conduction  /  Preliminary estimate"
    )
    fig.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    folder = args.output / uuid4().hex
    folder.mkdir(parents=True)
    manifest = {
        "run_id": folder.name,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "solver_sha256": fingerprint(),
    }
    try:
        c = Case(**json.loads(args.config.read_text()))
        manifest["inputs"] = asdict(c)
        summary, fields = solve(c)
        manifest["outputs"] = summary
        np.savez_compressed(folder / "fields.npz", **fields)
        plot(c, fields, folder / "section.png")
        manifest["status"] = "completed"
    except Exception as exc:
        manifest.update(status="failed", error=str(exc))
        raise
    finally:
        report = folder / "manifest.json"
        report.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        print(report)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
