"""Score the frozen 2025 Yang et al. section transfer (CC BY 4.0)."""

from hashlib import sha256
from pathlib import Path

from .eos import FORECAST, read

# Section 3.3 numerical text. Approximate EBSD outlines from representative
# tracks. No per-speed distribution given for these geometry measurements.
OBSERVED = {
    "A": {"depth_um": 250.0, "width_um": 89.0},
    "B": {"depth_um": 136.0, "width_um": 74.0},
    "C": {"depth_um": 84.0, "width_um": 56.0},
}
EXPECTED = "1eca194e29bf71dcdcce92722fbfeadad47a23db193d76b41d628ee07ce6a42a"


def results():
    if sha256(FORECAST.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError("Changed EOS forecast")
    df = read()
    if len(df) != 18 or df.duplicated(["beam_um", "case", "metric"]).any():
        raise ValueError("Missing or duplicate sensitivity case")
    df["reported"] = [OBSERVED[r.case][r.metric] for r in df.itertuples()]
    for model in ("raw", "scaling"):
        df[model + "_error"] = df[model] - df.reported
    return df


if __name__ == "__main__":
    df = results()
    df.to_csv(Path("docs/v4-eos.csv"), index=False)
    print(
        df.groupby(["beam_um", "metric"])[["raw_error", "scaling_error"]].agg(
            lambda x: x.abs().mean()
        )
    )
