# V4 · What limits the predicted fusion width?

Whole-cell counting explains little of the width error. On the seven previously examined [NIST 2022 microscopy settings](https://doi.org/10.18434/mds2-2718), interpolation reduced mean absolute width error by only 0.17 µm. Integrating the Gaussian over individual ray footprints improved the average depth result. The smallest beam is particularly sensitive to the calculation. Keep the [original V4 model](confined.md) as the default.

![Widths and depths by setting for the three calculations and NIST measurements](section-study.png)

| Method | Width MAE (µm) | Depth MAE (µm) |
|---|---:|---:|
| Original V4 liquid-only flow, whole cells | 33.85 | 20.77 |
| Same temperature fields, interpolated | 33.68 | 20.01 |
| Integrated Gaussian, interpolated | 33.05 | 13.71 |

Each setting has equal weight. These are raw retrospective comparisons with no parameter fitting. The earlier transverse-ray experiment still had lower depth MAE (10.03 µm) and higher width MAE (48.13 µm), with boundary alarms. No optical measurements were used in this comparison. Coupling in the [37-run record](section-study.json) refers to simulated absorption at the microscopy inputs.

## What changed

* **Section measurement.** On each accepted step, record the maximum temperature seen at each location after heating and before transport, counting cells with at least half metal. Project the peak field onto each axis by taking the maximum along the other axis. Interpolate linearly between the outer hot centre and the neighbouring cold centre at 1533.15 K. Width spans the two lateral crossings. Depth is measured down from the original plate surface. The record flags internal gaps in the projected width. These are spatial envelopes, so the two edges can occur at different times and elevations.
* **Location.** Keep the original plane half a cell downstream from the scan midpoint. Record the corresponding upstream plane separately. For the original seven cases the maximum difference between these planes is 14.09 µm in width. This is sensitivity to section location, not a measurement uncertainty interval.
* **Beam.** The original model samples the Gaussian at each cell centre, normalizes over the domain and splits power equally among rays in a cell. The optional model uses differences of normal cumulative probabilities along each axis with standard deviation D4σ/4. Their product gives the incident fraction in each subcell. Power outside the domain escapes. Rays still originate at subcell centres at the midpoint of the time step. Reflection, pressure, material parameters and the 30% capture fraction per hit are unchanged.

## Sensitivity at 285 W and 0.96 m/s

Each row changes one setting from the 67 µm reference. All values below use interpolated sections. The final column uses the integrated beam.

| Control | Original width / depth (µm) | Integrated width / depth (µm) |
|---|---:|---:|
| 10 µm, 0.2 µs ceiling, one ray, 160 µm scan, 16 µs cooling | 96.19 / 155.46 | 99.22 / 151.37 |
| 8 µm grid | 95.78 / 161.89 | 94.11 / 165.08 |
| 0.1 µs ceiling | 100.92 / 151.15 | 100.45 / 135.66 |
| 0.05 µs ceiling | 107.43 / 142.69 | 99.41 / 138.10 |
| Four rays per cell | 93.91 / 156.89 | 105.30 / 155.13 |
| Nine rays per cell | 94.00 / 151.84 | 98.34 / 145.86 |
| Sixteen rays per cell | 96.75 / 152.51 | 94.40 / 152.15 |

With the original beam, extending cooling from 16 to 160 µs changes width by about 0.04 µm and depth by 0.02 µm. At the last sample 65 downstream cells are still at or above solidus. A nearly stationary envelope does not establish complete solidification. Doubling the scan length changes width to 104.71 µm and depth to 153.39 µm. This also changes the time since the beam crossed the section.

### Smallest beam, 49 µm

The large shift at setting 2 prompted these follow-up checks after the initial comparison. The power and speed match the 67 µm controls.

| Control | Original width / depth (µm) | Integrated width / depth (µm) |
|---|---:|---:|
| 0.2 µs ceiling, one ray | 79.12 / 184.78 | 117.97 / 206.66 |
| 0.1 µs ceiling, one ray | 81.01 / 184.28 | 76.34 / 177.43 |
| 0.2 µs ceiling, four rays | 80.57 / 195.01 | 99.46 / 214.33 |

Halving the step ceiling shifts the integrated width by 41.64 µm. The direction of the change relative to the original beam reverses. The model is too sensitive to promote the integrated option based on the seven-case average.

All 37 calculations completed without boundary alarms. Absolute normalized residuals stayed below 2.4 × 10⁻¹⁵ for energy, 2.0 × 10⁻¹⁶ for metal mass and 2.3 × 10⁻¹⁴ for optics. The surface remains single-valued and all runs extrapolate material properties. These balance checks establish neither numerical convergence nor independent experimental validation.

## Frozen-surface optical check

For the 49 µm beam, [four additional runs](beam-replay.json) saved a surface for analysis at the first accepted step reaching the midpoint (83.35–83.42 µs). Each surface comes from a different combination of beam model and step ceiling. Capture occurs after heating and before transport. Hold each graph fixed and centre the beam at the origin. Compare the two power distributions with 1, 4, 9 and 16 rays per cell.

Across the 16 paired comparisons, switching the beam weights on the same graph changes instantaneous absorption by at most **0.63 percentage points**. The sum of absolute cellwise changes reaches **3.33% of incident power**. Keeping the integrated weights and one ray per cell while switching between the four graphs gives **78.28–83.47%** absorption. Local energy deposition and surface history both matter. The snapshots differ slightly in time and cannot identify the cause of the width shift. The next check is replay over the full pass, especially during cavity formation.

## Reproduction

From the project root with the locked environment, use the bundled microscopy summary and original settings. Cached section arrays are under `results/sections` by solver digest and case inputs. The saved JSON includes per-case runtime, settings, warnings, both planes, and analysis and solver hashes. Use **3D flow (v4) → Liquid-only flow → Fusion sections** for the table and downloads.

```sh
uv run --locked python -m lpbf.section_study
uv run --locked python -m lpbf.section_view
uv run --locked python -m lpbf.beam_replay
uv run --locked pytest -q
```

For a single run use `lpbf.sharp.simulate(285, 0.96, 67, pad_um=60, integrated_beam=True, section=fields)` with an empty dictionary named `fields`. The regular return value retains whole-cell geometry. Pass `fields["peak_K"]`, `fields["air_cells"]` and `fields["h_um"]` to `lpbf.section_study.dimensions` for interpolated geometry.
