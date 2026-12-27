# How much of the prediction error comes from the mesh?

The finer meshes agree closely on melt geometry. They also agree on cooling measured over time at fixed points, but those rates are several times higher than experimental means. An evaporation model reduced peak temperatures and made depth predictions worse. **Keep the loss model as a sensitivity experiment.** The original controls remain available in the app.

![Independent spot-size comparisons](replication.png)

[Vector figure](replication.pdf) · [Per-setting signed errors in CSV](errors.csv) · [Frozen protocol](replication-protocol.md) · [Numerical runs](resolution.json)

## Supplemental measurements

Weaver, Deisenroth, Mekhontsev, Heigel and Lane (2023) provide [single-track microscopy and measurement summaries](https://doi.org/10.18434/mds2-2923). Their [README](https://data.nist.gov/od/ds/mds2-2923/2923_README.txt) describes measured AMMT and estimated commercial beam sizes. The [public metadata](https://data.nist.gov/od/id/mds2-2923) links to [NIST data terms](https://www.nist.gov/open/license). The import checks the workbook SHA-256 and the 31 selected settings before extracting means and expanded uncertainties. The [measurement extract](supplement.json) uses original Summary row numbers as keys. The original file stays outside source control.

We fixed absorption at 0.30 from the earlier B-only surface fit. Settings and outcomes are separated in the [protocol](replication-protocol.md), written after inspecting the input columns and before reading the IN625 measurement results. Both models use the same geometry, beam and reconstruction. No fitting was performed on these observations. These supplemental runs offer an out-of-sample check with overlapping research teams. Independent laboratory reproduction remains open.

| Machine | Model | Width MAE (µm) | Width inside U | Depth MAE (µm) | Depth inside U |
|---|---|---:|---:|---:|---:|
| AMMT | Insulated |11.92|4/7|25.64|4/7|
| AMMT | Liquid properties + losses |17.57|3/7|36.91|2/7|
| EOS M270 | Insulated |9.11|15/24|7.90|7/24|
| EOS M270 | Liquid properties + losses |9.10|15/24|11.52|1/24|

Each setting carries equal weight. U denotes the workbook's expanded uncertainty at k = 2. Coverage counts omit no cases and measure agreement with microscopy intervals only. The commercial subset excludes beams below 120 µm by design, so the two groups span different conditions.

The 50 µm AMMT beam produced a measured depth of 154.3 µm. Predictions were 47.7 µm insulated and 21.3 µm with losses. The latter removes 67.8% of absorbed energy through evaporation. A fixed surface cannot capture vapor-cavity geometry, multiple reflections or melt circulation. Treat this case as evidence of breakdown. In contrast, the 256 µm beam produced 28.2 µm measured depth versus approximately 23 µm in both models. These comparisons cannot identify a unique missing mechanism.

## Numerical experiment

![Mesh and thermal comparison](resolution.png)

The original [transfer experiment](transfer.md) used the first cell below the surface. The new solver reconstructs the surface at a common physical location. It uses a 3D explicit finite-volume grid with a uniform core and 18% expansion per cell outside the core. Centre-to-centre potential differences give equal and opposite face energy transfers. The computational pass is 0.8 mm long with at least 450 µm of padding, half-width and depth. Geometry uses the 1563.15 K envelope in the central section. Depth uses even quadratic extrapolation to the symmetry plane. Each run retains cell and reconstructed dimensions. All thermal peaks are face estimates sampled during heating.

For each top face solve Φ(Tsurface) = Φ(Tcell) + h(qbeam − qvap − qrad)/2, where Φ integrates conductivity. Safeguarded Newton iteration falls back to bisection. The explicit bulk update uses the resulting net flux. Source quadrature, latent heat over 1563.15–1623.15 K and fixed density follow the prior model. The timestep is checked against the maximum slope of Φ versus enthalpy. Residuals include both surface losses and the omitted Gaussian tail. The largest absolute relative residual across 86 campaign runs was 1.90 × 10⁻⁹ or less.

### Nonlinear refinement

Matched runs at 10, 7.5, 5 and 4.2 µm use a step of at most 0.5 µs. Halving the step at 5 µm changes dimensions by less than 0.03 µm. Increasing the margin from 450 to 600 µm leaves dimensions unchanged to two decimals in µm. The final [paired check](fine.json) uses 0.35 µs for both meshes. All values below use the loss variant on the original three AMMT conditions.

| Case | Width 4.2 → 3.5 µm | Depth 4.2 → 3.5 µm | Measurement U, width / depth (µm) |
|---|---:|---:|---:|
| A |154.30 → 154.57|34.63 → 34.66|6.42 / 4.49|
| B |145.85 → 146.14|26.89 → 26.80|6.30 / 3.97|
| C |132.74 → 132.71|20.57 → 20.66|4.48 / 3.26|

This passes the geometry change criterion on A–C. Nonmonotone changes preclude claiming a universal convergence order. The supplemental 31 settings used the frozen 5 µm protocol and did not each undergo the full refinement study.

### Cooling accuracy

[Lane et al., equations 6–7 and Table 4](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=927485) use a spatial 100 K interval and caution against calibrating with this measurement. We retain the spatial estimate at approximately 0.6, 0.7 and 0.8 mm of travel. Independently, [temperature histories](cooling.json) use the last downward crossings of 1563.15 and 1463.15 K at columns nearest 250, 300 and 350 µm from the start. The two estimates need not coincide during a transient. Values below are three-location means in MK/s.

| Case | Temporal 4.2 µm | Temporal 3.5 µm | Spatial 3.5 µm | Experiment |
|---|---:|---:|---:|---:|
| A |3.69|3.65|3.44|1.16|
| B |6.47|6.48|6.18|1.08|
| C |9.33|9.43|8.98|1.90|

Temporal changes are under 2% for the finest pair at all probes and under 1% when halving the time step at 5 µm. The spatial estimate still varies by more than 5% at individual locations. For example C near 0.7 mm changes from 8.40 to 9.22 MK/s. The numerical result for fixed-point cooling cannot establish agreement with camera-derived cooling. A temperature-calibrated imaging sequence with known integration time and spatial response would allow a direct instrument comparison.

### High-temperature physics

[Lin et al., equations 16–17 and IN625 property table](https://yan.cee.illinois.edu/files/2021/08/LinAM.pdf#page=15) supply a published model sensitivity. Blend specific heat and conductivity through the melting range to 500 J/(kg K) and 23.2 W/(m K) respectively. Keep the prior 290 kJ/kg fusion heat to isolate changes. The vapor loss uses Lᵥ = 6.465 MJ/kg, M = 0.0622 kg/mol, reference temperature 3000 K and pressure 101325 Pa. Saturation pressure follows Clausius–Clapeyron. Multiply by √(M/(2πRT)) and Lᵥ to obtain energy flux. Radiation uses emissivity 0.4 and ambient 298.15 K. Losses vanish at the initial temperature. The 3186.15 K nickel diagnostic remains separate from the vapor pressure reference.

| Case | Insulated peak K | Liquid properties only K | With losses K | Evaporation / absorbed |
|---|---:|---:|---:|---:|
| A |4202|4565|3287|11.21%|
| B |4130|4516|3328|9.68%|
| C |3517|3814|3222|4.45%|

All three peaks still exceed the nickel proxy. These are model inputs and predictions, without direct peak thermometry. The energy sink assumes a stationary surface with no mass removal from the geometry. It omits recoil, vapor backpressure and species-dependent evaporation. The larger depth errors argue against replacing the baseline with this variant. The most useful next experimental evidence would be simultaneous absorptance, cavity depth and calibrated temperature histories on the same tracks.
