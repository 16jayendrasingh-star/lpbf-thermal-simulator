# V4 model boundaries

Use the three modes through [the public API](../src/lpbf/simulation.py) or the installed `lpbf-simulate` command. Power is in W, scan speed in m/s and D4σ diameter in µm. The input alloy names are IN718, IN625 and Ti64. Use [the reliability report](v4-reliability.md) for the comparisons. The older V4 dashboard experiments use different solvers.

| Mode | Estimate | Main limitations |
|---|---|---|
| thermal | Transient enthalpy conduction with a surface Gaussian | Fixed absorption, no fluid transport. The defaults reproduce the seven V2 IN718 attempts. |
| balanced | Quasi-steady solidus envelope from a half-space heat kernel | Effective absorption, constant effective diffusivity and a submerged segment. No moving surface, finite-pass history or resolved powder. |
| flow | Short transient pass with moving liquid and reflected rays | Single height per column, effective mixing, reduced vapor transport and unresolved mesh dependence. |

## Reduced calculation

[balanced.py](../src/lpbf/balanced.py) splits absorbed power between the surface and a vertical line. A reflected image enforces the insulated half-space condition. The liquidus enthalpy and conductivity set the effective diffusivity. The implementation uses a scale motivated by [Gan et al.](https://doi.org/10.1038/s41467-021-22704-0). The depth fraction, capture and partition rule are modelling choices. The line length cannot be interpreted as a measured cavity. Quadrature in square root of age and logarithmic downstream sampling approximate the wake. The reported geometry uses the outermost solidus envelope over that wake. Tests compare against independent Gaussian and image-source integrals.

## Flow calculation

- [Inputs and domain](../src/lpbf/flow/settings.py) bound the grid, time ceiling and track schedule. The flow grid accepts beams up to 250 µm. The other modes accept up to 350 µm subject to their solver limits.
- [Optics](../src/lpbf/flow/light.py) integrates Gaussian footprints, traces reflections and distributes energy between adjacent columns. The recorded coupling is the share of incident energy captured during illumination. It excludes gas absorption.
- [Thermal update](../src/lpbf/flow/thermal.py) exchanges energy across shared faces, distributes heating over equivalent metal thickness and solves radiation and latent loss. [Momentum](../src/lpbf/flow/momentum.py) applies pressure projection and conservative transfer on the active liquid region. Gas columns carry mass, energy and lateral impulse. A failed trial discards the proposed fields and retries at half the step. Exhausting the retry bounds remains a failure.
- [Accounting](../src/lpbf/flow/accounting.py) tracks accepted steps only. The section comparison uses the original downstream cell plane at +h/2, before transport of the heated state. Upstream and interpolated midpoint diagnostics remain separate. A changing h moves the sampled plane.
- [The study scenario](../configs/flow.json) sets liquid capture to 0.45, transverse liquid conductivity to 3.5 times its base value, film thickness to 10 µm, lateral spread to 6 µm and plume and recoil scales to 12 µm. These effective parameters were explored with 2022 measurements visible. The CLI requires an explicit settings file to select this scenario.

## Property provenance and exclusions

The [IN718 record](stage3-in718-protocol.md), [IN625 baseline](baseline.md) and [Ti64 record](stage2-protocol.md) describe the earlier thermal inputs. The [flow tables](../src/lpbf/flow/materials.py) and [IN718 extension](../src/lpbf/coupled/material.py) add high-temperature continuations and scalar proxies for viscosity, surface tension, evaporation and capture. Treat these constants as scenario inputs. The reduced vapor transport uses a common carrier and nickel-based vent speed even where the metal tables differ. The 3D IN718 comparisons do not verify multialloy gas dynamics.

Neither small balance residuals nor stable reduced-model quadrature establish experimental accuracy. Use this software to reproduce research calculations. It cannot certify print settings, predict porosity or establish keyhole stability.

## Stability study

[Flow stability](flow-stability.md) evaluates a shared Gaussian stencil for mass, energy and pressure. The 10 µm grid is retained as a sensitivity control. Use [the 5 µm example](../configs/flow-fine.json) to reproduce the finer 0.05 µs calculation. This scenario is opt-in. The public simulation entry point uses [centered window motion](../src/lpbf/window.py) when a window is requested. The earlier flow study driver keeps its original window timing so the archived comparison remains reproducible.
