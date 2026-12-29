# V4 performance targets · IN718

**The calibrated V4 estimator meets the four numerical targets on the original retrospective comparison. The raw 3D fields remain sensitive to time step.** A simpler fitted scaling law has lower error on all three original responses. The best evidence for retaining the simulated energy term is the supplemental depth comparison, where it beats that law by 0.79 µm on average. This small difference is inconclusive.

[Evaluation protocol](v4-targets-protocol.md) · [35 predictions and coefficients](v4-targets.csv) · [Primary runs](v4-target-runs.json) · [Further refinement](v4-target-refinement.json) · [Transfer runs](v4-target-transfer.json)

![V4 original setting errors and time sensitivity by method](v4-targets.png)

| Method | Depth MAE (µm) | Width MAE (µm) | Coupling MAE (pp) | Width change at 49 µm (µm) |
|---|---:|---:|---:|---:|
| Target | <10 | <15 | <10 | <5 |
| Integrated 3D, 30% capture per hit | 13.71 | 33.05 | 22.53 | 41.64 |
| Integrated 3D, 45% capture per hit | 60.36 | 32.21 | 3.23 | 8.30 |
| Calibrated V4 | 6.23 | 9.06 | 3.22 | 1.11 |
| Scaling only | 4.12 | 7.59 | 1.09 | No time step |

The earlier 22.35 pp optical benchmark used [centre sampling](confined.md). This study runs the integrated Gaussian for every output. It compares [seven 2022 geometry settings](https://doi.org/10.18434/mds2-2718) and [seven different optical settings](https://doi.org/10.18434/mds2-3842). Each setting gets equal weight within an output. Geometry uses the downstream [interpolated section](section-study.md). The time target is the absolute width change at 285 W, 0.96 m/s and 49 µm when the time-step ceiling falls from 0.2 to 0.1 µs.

Increasing the per-hit capture fraction improves raw optical agreement but severely worsens depth. The 45% run at 325 W, 0.96 m/s and 67 µm triggered boundary heating at 0.1 µs. We repeated both step sizes with 100 µm padding and retained both original attempts. One 45% result at 285 W and 0.8 m/s had a one-cell internal gap in the width projection. Width spans that gap. No default changed.

## How to interpret the fitted results

Both methods use one coefficient per response. For each original setting the coefficient uses only the other six settings. The equation forms were explored using the known 2022 results. These errors describe retrospective development, with potential selection bias even though the coefficient fits are disjoint. Neither model adjusts the temperature, flow, surface, or the absorbed power used for heating.

Let P be power in W, v speed in m/s, D beam diameter in µm and A the raw integrated 30% run's absorbed fraction after all reflections. Define Q = (P/v) A (1 − vapor_J/absorbed_J). Q is energy per scan length after evaporation and before deducting radiation. The vapor term includes both latent and carried enthalpy. Using totals over the pass makes this estimate less dependent on the location of a single solidus crossing.

| Response | Calibrated V4 factor | Scaling-only factor |
|---|---|---|
| Depth | Q/D | P/(v D^1.5) |
| Width | √(Q D) | √(P D/v) |
| Optical thickness | −ln(1 − A) | √P / (v^0.25 D^0.75) |

Multiply each factor by the training mean of observed response divided by its factor. Optical observations use −ln(1 − measured percentage/100). Convert predicted thickness t back to 100(1 − exp(−t)). Coefficients depend on the stated units. The CSV stores coefficients and predictions for every fold. A small average can mask a large miss. At 49 µm the calibrated width is 124.87 µm against 106.20 µm measured.

## Further checks

Largest absolute changes over **all seven geometry settings** are in µm. Use the original fold coefficients at every time step. The finer 0.05 µs runs are a follow-up check.

| Step ceilings (µs) | Raw 30% width | Raw 30% depth | Calibrated width | Calibrated depth |
|---|---:|---:|---:|---:|
| 0.2 → 0.1 | 41.64 | 29.23 | 2.35 | 4.16 |
| 0.1 → 0.05 | 10.31 | 19.09 | 3.11 | 7.24 |

At 0.05 µs the calibrated width and depth MAEs are 9.39 and 7.18 µm. The 7.24 µm depth change means a stricter 5 µm criterion across both dimensions and both halvings remains open. Across 58 attempts, including the domain retries, absolute normalized residuals stayed below 3.4 × 10⁻¹⁵ for energy, 2.0 × 10⁻¹⁶ for mass and 2.4 × 10⁻¹⁴ for optics. Peak temperature reached 5309 K with extrapolated properties.

For [six supplemental settings](https://doi.org/10.18434/mds2-2923) and [one 2024 setting](v4.md), fit on all seven original settings. These measurements had already been inspected in earlier V4 work. No supplemental or 2024 outcomes entered the fit.

| Campaign and metric (µm) | Raw 30% | Calibrated V4 | Scaling only |
|---|---:|---:|---:|
| Supplemental depth MAE | 17.40 | 9.77 | 10.56 |
| Supplemental width MAE | 34.95 | 4.29 | 1.50 |
| 2024 depth absolute error | 16.99 | 2.62 | 1.39 |
| 2024 width absolute error | 41.22 | 3.35 | 1.16 |

These additional settings vary spot size at one power and speed. Independent optical transfer, other laboratories, cavity geometry and prediction at new powers and speeds remain unverified. These research estimates cannot establish machine settings.

## Reproduce or run a new comparison

From the source root, the dashboard and score calculation use bundled records. Run the first three commands to regenerate the CPU studies with checkpoints under results/targets. The remaining commands score, plot and test.

```sh
uv run --locked python -m lpbf.target_runs
uv run --locked python -m lpbf.target_transfer
uv run --locked python -m lpbf.target_refinement
uv run --locked python -m lpbf.target_scores
uv run --locked python -m lpbf.target_view
uv run --locked pytest -q
```

Open **3D flow (v4) → Liquid-only flow → V4 targets**. For a single calculation run `uv run --locked python -m lpbf.target_predict 285 0.96 49`. Arguments are W, m/s and µm. The JSON keeps raw whole-cell solver outputs in attempts, including boundary retries, and reports calibrated estimates separately. It omits calibrated outputs outside each response's training ranges or after unresolved edge alarms. Being inside each separate range does not establish coverage of the joint inputs. An exact training setting is excluded from its own fit.
