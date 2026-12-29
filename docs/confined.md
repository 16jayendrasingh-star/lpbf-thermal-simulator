# V4 · Liquid-only flow and three-dimensional reflections

**Which predictions improved?** Restricting motion to liquid metal stopped measured solid leakage and narrowed the interface. On the seven original microscopy settings, the revised solver predicted width better and depth worse than the earlier reflected-ray experiment. Raw coupling improved at the seven separate optical settings. All V4 solvers remain experimental.

[Methods fixed for this comparison](confined-protocol.md) · [Predictions by setting](confined-scores.csv) · [Simulation diagnostics](confined.json) · [Additional microscopy](in718-supplement.json)

![Comparison of original reflected rays, the new solver and fitted corrections against measurements](confined.png)

## Original settings

Entries are mean absolute errors with equal weight per setting. The [microscopy](https://doi.org/10.18434/mds2-2718) and [optical](https://doi.org/10.18434/mds2-3842) measurements used different beam sizes. Each comparison matches power, speed and diameter within the correct experiment. All 14 original settings completed. The original V4 column uses the [10 µm reflection experiment](ray-comparison.csv). The 8 µm fixed-absorption model is a separate control with 37.50 µm depth error and 46.42 µm width error.

| Output | V4 transverse rays | V4 liquid-only flow | V4 plus fitted correction | Empirical regression |
|---|---:|---:|---:|---:|
| Fusion depth (µm) | 10.03 | 20.77 | 14.84 | 19.53 |
| Fusion width (µm) | 48.13 | 33.85 | 6.73 | 8.77 |
| Coupling (percentage points) | 29.07 | 22.35 | 2.88 | 2.16 |

The raw solver still predicts 100 µm width at six of seven settings. The energy-per-area baseline scores 11.85 µm on depth. The original V3 optical model still has a lower raw coupling error of 10.73 percentage points. Neither the fitted table nor the separate empirical baseline alters the simulated temperature, shape or energy budget. The optical score uses the original domain for a consistent comparison. After the one necessary domain retry it becomes 22.49 percentage points.

## Additional measurements

[Weaver et al., NIST mds2-2923](https://doi.org/10.18434/mds2-2923) report six additional IN718 settings at 285 W and 0.96 m/s. Five AMMT settings cover 42 measurements and one EOS M290 setting covers 18. Estimated beam diameters range from 48.25 to 80 µm. We used all six published condition means. The workbook also contains other alloys that are excluded here. None of these six settings or the additional [2024 setting](v4.md) entered regression training. These are supplemental experiments within the NIST program. They do not establish independent-lab replication.

| Output | V3 moving | New physics | Fitted correction | Empirical regression |
|---|---:|---:|---:|---:|
| Supplemental depth MAE (µm) | 122.77 | 12.13 | 8.94 | 13.36 |
| Supplemental width MAE (µm) | 4.11 | 34.00 | 6.29 | 1.54 |
| 2024 depth absolute error (µm) | 83.57 | 14.90 | 0.17 | 3.74 |
| 2024 width absolute error (µm) | 9.80 | 37.80 | 2.02 | 1.62 |

On the supplemental settings, 4/6 raw depths and 0/6 raw widths fall inside the published expanded measurement intervals. After correction the counts are 5/6 and 3/6. These intervals quantify measurement uncertainty only. The unusually small corrected 2024 depth miss concerns one previously inspected setting. Do not use it as a general accuracy claim.

For every 2022 setting, we withheld the whole setting and trained on the other six. For supplemental and 2024 estimates we trained on the seven 2022 settings. For geometry, fit log measurements or log measured-to-simulated ratios against log power, speed and diameter. For coupling, use log odds and differences of log odds. The intercept is unpenalized. The squared slopes have a 0.03 ridge penalty. The earlier data were already known during development, so cross-validation measures retrospective performance. The additional settings test changes in beam size at one power and speed only.

## What changed in the solver

1. The pressure correction solves a sparse liquid-cell graph with conjugate gradients. Faces touching solid metal or the outer domain are closed. Gas has zero pressure impulse. Pressure projects only liquid fluxes. The original FFT solver is preserved for comparisons.
2. Volume and enthalpy share donor fluxes. Vertical reconstruction stacks the remaining material from the base upward in material order. Very thin surface cells below 15% occupancy exchange energy with the supporting cell to limit unstable film heating. The interface cannot represent detached droplets, overhangs or internal pores. Contact with an immobile solid can still redistribute heat.
3. Each incident ray follows both horizontal coordinates through bilinear surface patches. An analytic intersection selects the entering root. At each hit 30% is captured, and remaining power is reflected along the local normal. A 32-interaction budget retains unresolved power. The code accounts for absorbed, escaped and unresolved energy separately.
4. Conductive exchange uses shared wetted faces and insulated outer boundaries. Vaporization and radiation are solved implicitly for hot surface material. Evaporation removes mass, sensible enthalpy and latent heat. The pressure law, tension coefficient and high-temperature extrapolation retain the [earlier limitations](v4.md). The new solver is CPU-only. The previous GPU mode remains available for the original single-hit solver.

In the archived reference snapshots the maximum cell-centre speed in cold metal (fraction >99%, temperature below 1500 K) fell from 0.331 m/s to zero. The maximum count of mixed cells (0.1–99.9% metal) along a vertical column dropped from 26 to 2. Frame data are taken after heating and before transport. The earlier frame uses 8 µm cells and fixed absorption, the new one 10 µm cells and reflected rays. This comparison illustrates the behaviour of two configurations. A separate numerical test checks impermeable solid faces directly.

## Resolution and boundaries

At 285 W, 0.96 m/s, 67 µm spot, the reference uses a 160 µm scan and 16 µs cooling with 60 µm extra clearance and 220 µm overhead. The edge alarm compares the largest temperature rise on any of six outer faces to 1% of the largest rise anywhere. A [bounded domain retry](clearance.json) preserved the original 15 primary runs and repeated the one flagged setting with 100 µm extra clearance. Its edge temperature fell from 342.0 to 305.8 K. All 15 passed the edge check after that retry. The six supplemental settings passed initially.

| Change from reference | Depth (µm) | Width (µm) | Coupling (%) |
|---|---:|---:|---:|
| 10 µm, 0.2 µs ceiling | 160 | 100 | 61.58 |
| 8 µm | 160 | 96 | 66.77 |
| 12 µm | 132 | 96 | 57.55 |
| 0.1 µs ceiling | 150 | 100 | 62.19 |
| Four rays per cell | 160 | 90 | 62.20 |
| Extra clearance 100 µm | 160 | 100 | 61.43 |
| No extra clearance | 140 | 100 | 60.27 |

Across the 21 original and control runs the maximum absolute normalized residuals were below 2.4 × 10⁻¹⁵ for thermal energy, 2.0 × 10⁻¹⁶ for metal mass and 2.1 × 10⁻¹⁴ for optics. The peak temperature reached 5261 K, beyond measured property coverage. Changing the time step, ray density or mesh changes the predictions materially. Numerical convergence and live cavity geometry remain unresolved. The separate runs and diagnostic flags are retained. Avoid using this model to authorize machine settings.

## Reproduction

Run from the source root. The dashboard and test suite work with bundled summaries and snapshots. Only regeneration of the supplemental comparison needs the external digest-checked NIST workbook. The CPU studies use per-setting checkpoints under results. Leave the archived original V4 runs intact for comparison.

```sh
uv sync --locked
uv run --locked python -m lpbf.sharp_study
uv run --locked python -m lpbf.in718_check
uv run --locked python -m lpbf.clearance
uv run --locked python -m lpbf.sharp_scores
uv run --locked python -m lpbf.confined_view
uv run --locked pytest -q
uv run --locked streamlit run app/main.py
```

Choose **3D flow (v4) → Liquid-only flow**. Rotate the model, inspect the sections, download the scores or check sensitivity to grid, time step and domain. To run a new case with automatic edge checks, use `from lpbf.clearance import resolve` and `result = resolve([285, 0.96, 67])`. Inspect `result["passed"]` and each entry in `result["attempts"]` before interpreting the final result.
