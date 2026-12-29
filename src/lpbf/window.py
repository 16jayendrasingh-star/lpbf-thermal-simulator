"""Keep the laser near the middle of a translating single-track domain."""

from .flow.solver import Simulation


class CenteredWindow(Simulation):
    """Keep the full wake until the beam reaches the initial window centre."""

    def move(self, elapsed):
        # Rounding the number of shifts can move the initial centre by up to
        # half a cell. Use that actual position rather than the nominal width.
        offset_um = 0.5 * self.options.span_um - self.start * self.options.h_um
        delay = offset_um * 1e-6 / self.scan.speed_m_s
        super().move(max(0.0, elapsed - delay))


def solve(scan, options, *, observer=None):
    if not options.window_um:
        raise ValueError("Expected a translating window")
    result = CenteredWindow(scan, options, observer).run()
    result["window_scheme"] = "centered"
    return result
