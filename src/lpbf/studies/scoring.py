"""Paired absolute-error comparisons. Preserve missing simulations in coverage."""

import numpy as np


def paired_metrics(actual, baseline, new):
    """Compare geometry on shared successes and on each model's own support."""
    actual, a, b = (np.asarray(x, dtype=float) for x in (actual, baseline, new))
    if (
        actual.ndim != 1
        or not actual.size
        or a.shape != actual.shape
        or b.shape != actual.shape
        or not np.isfinite(actual).all()
        or np.isinf(a).any()
        or np.isinf(b).any()
    ):
        raise ValueError("Unpaired data or invalid observations")
    paired = np.isfinite(a) & np.isfinite(b)
    result = {"total": len(actual), "paired": int(paired.sum())}
    for label, values in [("v2", a), ("v4", b)]:
        good = np.isfinite(values)
        err = np.abs(values - actual)
        result[label] = {
            "completed": int(good.sum()),
            "mae_um": float(err[good].mean()) if good.any() else None,
            "paired_mae_um": float(err[paired].mean()) if paired.any() else None,
        }
    result["v4_wins"] = int(
        np.sum(np.abs(b[paired] - actual[paired]) < np.abs(a[paired] - actual[paired]))
    )
    return result
