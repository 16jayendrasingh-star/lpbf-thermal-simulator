"""Project and transport metal on the active liquid box plus a stencil halo."""

import numpy as np

from ..confined import constrain, predictor, transfer


def advance(m, e, t, recoil, depth, v, h, dt, box, alloy, options):
    low, high, left, right, front, back = box
    if high < 0:
        v.fill(0)
        return 0.0, 0.0, 0.0, 0.0
    if options.local_flow:
        region = np.s_[
            max(0, min(low, int(depth.min())) - 2) : max(
                high + 3, int(depth.max()) + 4
            ),
            max(0, left - 2) : right + 3,
            max(0, front - 2) : back + 3,
        ]
    else:
        region = np.s_[:, :, :]
    face = (slice(None), *region)
    metal = np.ascontiguousarray(m[region])
    temp = np.ascontiguousarray(t[region])
    predicted = predictor(
        metal,
        temp,
        np.ascontiguousarray(recoil[region]),
        np.ascontiguousarray(depth[region[1:]]),
        np.ascontiguousarray(v[face]),
        alloy.solidus,
        alloy.liquidus,
        h,
        dt,
        alloy.rho,
        False,
        alloy.tension,
        alloy.tension_slope * options.tension_scale,
        alloy.viscosity * options.viscosity_scale,
        alloy.activation,
    )
    residual = constrain(predicted, metal, temp, alloy.solidus)
    after, energy, cfl, speed = transfer(
        metal, np.ascontiguousarray(e[region]), predicted, dt / h
    )
    m[region], e[region] = after, energy
    v.fill(0.0)
    v[face] = predicted
    return cfl, speed, residual * dt / h, metal.size / m.size
