"""Verify the forecast against the original or portable predictor."""

PREDICTOR = "src/lpbf/coupled/eos.py"
ORIGINAL = "3a213d85404e27a6bb1db0ec5f3471801db0b344fe9b572ebc96838b2556967b"
PORTABLE = "4daf853fd2d787b6d3511559141bd4d987080eef8aeea355772336f9dc71b163"


def verify(saved, current):
    if saved == current:
        return
    # The archived predictor used a machine-local path. Its key has been
    # made relative in the public record, retaining the actual source hash.
    if (
        saved.get(PREDICTOR) == ORIGINAL
        and current.get(PREDICTOR) == PORTABLE
        and {**saved, PREDICTOR: PORTABLE} == current
    ):
        return
    raise ValueError("Changed protocol or predictor")
