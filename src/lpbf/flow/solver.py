"""Transactional steps for moving, irradiated metal. All internal units are SI."""

import numpy as np

from ..coupled import mesh
from ..coupled.diagnostics import translate
from . import light, momentum, thermal
from .accounting import Ledger, warnings
from .materials import ROOM, properties
from .sections import Measurements
from .settings import FlowSettings, Scan


class Simulation:
    def __init__(self, scan, options, observer):
        self.scan = scan
        self.options = options
        self.observer = observer
        shape, self.air, self.ceiling = options.domain(scan)
        self.h = options.h_um * 1.0e-6
        self.table = properties(scan.alloy, options.liquid_k)
        self.m = np.zeros(shape)
        self.m[self.air :] = 1.0
        self.e = np.zeros_like(self.m)
        self.v = np.zeros((3, *shape))
        self.gas = np.zeros((4, *shape[1:]))
        self.skin = np.full(shape[1:], ROOM)
        self.level = np.ones(shape[1:], np.int8)
        self.ledger = Ledger(
            float(self.m.sum()),
            scan.material.rho * self.h**3,
            options.tracks * scan.power_W * options.span_um * 1.0e-6 / scan.speed_m_s,
        )
        self.planes = Measurements(shape, self.air, scan, options)
        self.passes = []
        self.time = 0.0
        self.dt = self.ceiling
        self.start = (
            round((options.span_um - options.window_um) / (2 * options.h_um))
            if options.window_um
            else 0
        )
        self.shift = self.steps = self.rejected = 0
        self.peak = self.wall = ROOM
        self.div = self.cfl = self.speed = self.lowering = self.fine = self.box = 0.0

    def move(self, elapsed):
        target = min(2 * self.start, int(elapsed * self.scan.speed_m_s / self.h))
        if target > self.shift:
            dm, de, vent = translate(
                self.m,
                self.e,
                self.v,
                self.gas,
                self.skin,
                self.air,
                target - self.shift,
            )
            self.ledger.net_out += dm
            self.ledger.discarded += de
            self.ledger.exhaust += vent
            self.shift = target

    def step(self, track, spot, central):
        scan, opt, h, dt = self.scan, self.options, self.h, self.dt
        balance = self.ledger
        depth = len(self.m) - self.m.sum(axis=0)
        if depth.min() < 2 or depth.max() > len(self.m) - 3:
            raise ArithmeticError("Surface outside computational domain")
        if spot is None:
            flux = np.zeros_like(depth)
            out = rest = miss = 0.0
        else:
            flux, out, rest, miss = light.illuminate(
                depth, self.skin, spot, self.air, scan, opt
            )
        level = self.level
        if opt.adaptive:
            y, x = spot or (0.0, 0.0)
            level = mesh.mark(
                self.m,
                self.e,
                self.air,
                h,
                y,
                x,
                scan.beam_um * 1e-6 if spot else 0.0,
                1.2e5,
            )
        m, e = self.m.copy(), self.e.copy()
        power_step = scan.power_W * dt
        try:
            p, source, inc, dm, de, dr = thermal.advance(
                m,
                e,
                depth,
                self.gas,
                flux * (power_step / balance.scale),
                dt,
                h,
                level,
                self.table,
                scan.material,
                opt,
            )
            t, peak, wall, bounds = thermal.temperature(
                m, e, self.table, level, scan.material.solidus
            )
            if not self.start:
                wall = max(wall, float(t[:, :, 0].max()))
            index = m.shape[2] // 2 + self.start - self.shift
            samples = self.planes.sample(m, t, index)
            if self.observer is not None:
                post = m.copy()
            # Both operators mutate their inputs. Commit only after vapor
            # subcycling succeeds, including when it exhausts its step budget.
            velocity = self.v.copy()
            vapor = self.gas.copy()
            cfl, speed, div, share = momentum.advance(
                m, e, t, p, depth, velocity, h, dt, bounds, scan.material, opt
            )
            if not div < 1.0e-8:
                raise ArithmeticError("Projection failed")
            balance.emit(vapor, source, depth, dt, h, scan.material, opt)
        except ArithmeticError:
            if dt <= 1.0e-10:
                raise
            self.dt *= 0.5
            self.rejected += 1
            return
        self.v, self.gas = velocity, vapor
        if self.observer is not None:
            self.observer(self.time, dt, track, spot, post, t, self.v, flux, level)
        self.planes.accept(samples)
        self.m, self.e = m, e
        self.skin = mesh.surface(m, e, self.table)
        self.wall = max(wall, self.wall)
        self.peak = max(peak, self.peak)
        self.cfl = max(cfl, self.cfl)
        self.speed = max(speed, self.speed)
        self.div = max(div, self.div)
        self.lowering = max(self.lowering, float((depth.max() - self.air) * opt.h_um))
        self.box += share
        self.fine += float(np.mean(level == 1))
        balance.removed += dm
        balance.loss += de
        balance.radiation += dr
        balance.absorbed += inc
        balance.central += inc * central
        balance.escaped += out * power_step
        balance.unresolved += rest * power_step
        balance.missed += miss * power_step
        self.steps += 1
        self.time += dt
        self.dt = min(self.ceiling, dt * min(1.2, 0.45 / max(0.01, cfl)))

    def phase(self, track, y, on, duration):
        start = self.time
        before = self.ledger.absorbed
        initial = float(self.skin.max())
        while start + duration - self.time > 1.0e-16:
            if self.steps + self.rejected >= 50000:
                raise ArithmeticError("Step budget exhausted")
            elapsed = self.time - start
            self.dt = min(self.dt, duration - elapsed)
            spot = None
            central = 0.0
            if on:
                if self.start:
                    self.move(elapsed)
                x = (
                    (elapsed + 0.5 * (self.dt - duration))
                    * self.scan.speed_m_s
                    * (-1) ** track
                )
                spot = (y, x + (self.start - self.shift) * self.h)
                overlap = min(elapsed + self.dt, 0.8 * duration) - max(
                    elapsed, 0.2 * duration
                )
                central = max(0.0, overlap) / self.dt
            self.step(track, spot, central)
        self.time = start + duration
        if on:
            self.passes.append(
                {
                    "start_us": start * 1e6,
                    "skin_start_K": initial,
                    "y_um": y * 1e6,
                    "coupling": (self.ledger.absorbed - before)
                    * self.ledger.scale
                    / (self.scan.power_W * duration),
                }
            )
        idle = (
            self.options.cool_us
            if track == self.options.tracks - 1
            else self.options.dwell_us
        )
        if not on or idle == 0:
            self.passes[-1]["section"] = self.planes.finish()

    def run(self):
        for args in self.options.schedule(self.scan.speed_m_s):
            self.phase(*args)
        row = {
            **self.ledger.report(self.m, self.e, self.gas, self.h),
            **self.planes.report(),
            "steps": self.steps,
            "rejected": self.rejected,
            "passes": self.passes,
            "peak_K": self.peak,
            "boundary_K": self.wall,
            "max_displacement_um": self.lowering,
            "max_component_m_s": self.speed,
            "cfl": self.cfl,
            "div_dt": self.div,
            "window_shifts": self.shift,
            "mean_fine_fraction": self.fine / self.steps,
            "mean_flow_fraction": self.box / self.steps,
            "ceiling_us": self.ceiling * 1e6,
        }
        row["warnings"] = warnings(row, self.scan.material, self.options)
        return row


def solve(scan: Scan, options: FlowSettings | None = None, *, observer=None):
    """Simulate one scan plan. Each observer call sees one accepted heated state."""
    return Simulation(scan, options or FlowSettings(), observer).run()
