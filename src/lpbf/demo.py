"""Export a lightweight case B playback."""

import numpy as np

from .experiment import base, fingerprint
from .solver import solve

if __name__ == "__main__":
    _, f = solve(base())
    del f["final_K"]
    np.savez_compressed("docs/demo.npz", solver_sha256=fingerprint(), **f)
