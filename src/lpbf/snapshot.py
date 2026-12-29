"""Save a reproducible CPU snapshot of the padded case for offline playback."""

import json
from pathlib import Path

import numpy as np

from .track3d import solve

if __name__ == "__main__":
    fields = {}
    result = solve(285, 0.96, 67, h_um=8.0, pad_um=80.0, capture=fields)
    reference = json.loads(Path("docs/grid-checks.json").read_text())[1]["result"]
    for metric in ("depth_um", "width_um", "peak_K", "mass_loss_kg"):
        np.testing.assert_allclose(
            result[metric], reference[metric], rtol=1e-7, atol=1e-18
        )
    np.savez_compressed("docs/v4-snapshot.npz", **fields)
