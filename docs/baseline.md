# First CPU study • 2026-12-27

## Experiment and assumptions

[Lane et al., Fig. 2 and Tables 3, 4, 6 and 7](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=927485) report conduction-mode cross sections for AMMT. Their commercial machine showed signs of keyholing or humping, making it a poorer match. Use AMMT B as the development case and reserve A and C for future evaluation. Use the corrected AMMT power of 179.2 W at 0.8 m/s and D4σ diameter of 170 µm. For an ideal Gaussian the 1/e² radius is 85 µm. The microscopy means combine both camera exposure groups. Expanded uncertainties below use coverage factor 2.

The bare IN625 substrate measures 24.5 × 4.5 × 3.2 mm. [NIST describes ambient starts](https://www.nist.gov/ambench/amb2018-02-description). We assume 298.15 K and absorptivity 0.35 without fitting. The simulation uses a shortened 0.8 mm pass on a local insulated block. The midpoint is a proxy for the metallographic section. Check longer passes and section location before validation.

[Special Metals, Tables 1–3](https://www.specialmetals.com/documents/technical-bulletins/inconel/inconel-alloy-625.pdf) give nominal alloy limits (Ni ≥58%, Cr 20–23%, Mo 8–10% by mass), density 8440 kg/m³ and melting range 1290–1350 °C. Actual coupon chemistry remains unverified. Freeze conductivity and specific heat at their 760 °C values of 20.8 W/(m K) and 590 J/(kg K) for this numerical baseline. This extrapolates across the entire temperature range. The 3000 K alarm is an assumed diagnostic threshold, with no claim that it represents a measured boiling point.

Only individual numerical facts from the published paper were used. The [microscopy archive](https://doi.org/10.18434/mds2-3830) remains external. Verify its files and redistribution terms before importing any images or tables.

## Method

Integrate the Gaussian analytically over each top face at the midpoint of each step. The half-domain starts at the scan symmetry plane. Reflect the energy integral across that plane and report the omitted beam fraction without renormalization. Explicit finite volumes on a uniform mesh share the seven-point stencil with centred finite differences here. Face fluxes allow later extension to variable conductivity. The step limit is h²/(6α), about 3.99 µs at 10 µm. The measured cost supports explicit stepping for this short pass. An implicit solve, moving frame or compiled custom kernel would add complexity before a need has been measured.

Compute width and depth from the outermost 1563.15 K crossing of the maximum temperature over time in the central section. Interpolate between cell centres on the top row and innermost column. Their half-cell offsets change with refinement. Report boundary heating above 1% of peak rise as a diagnostic. Zero flux excludes convection and radiation.

## Reproducible checks

Run `uv run python -m lpbf.study`. Columns after the label are step count, solver seconds, cumulative process peak RSS in KiB on Linux, signed temperature-rise error in percent, width and depth in µm, peak cell temperature in K and warnings. Every row triggered high_temperature.

| Mesh and requested step | Steps | s | KiB | Error % | Width | Depth | Peak |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20 µm, 2 µs |501|0.067|107836|2.142|138.52|40.51|3705|
| 10 µm, 2 µs |501|0.385|107836|0.598|148.36|39.80|4557|
| 10 µm, 1 µs |1001|0.787|107836|0.290|148.34|39.74|4553|
| 10 µm, 2 µs, margins ×1.5 |501|1.227|109444|0.598|148.36|39.80|4557|
| 6.25 µm, 1 µs |1001|7.400|121392|0.245|151.54|39.54|4913|

The independent reference integrates the half-space heat kernel over source history. Each impulse has lateral Gaussian variance w²/4 + 2ατ and depth density exp(−z²/(4ατ))/√(πατ) for age τ. Substitution τ = u² removes the surface singularity. Compare at shutoff at the nearest cell centre under the beam. This checks one point per mesh. The coordinates vary by mesh, so a formal convergence order needs fixed physical probes.

The 10 µm baseline resolves the radius with 8.5 cells and stores 0.06272 J with relative residual −1.68 × 10⁻¹². Use a provisional development budget of 10 s and 256 MiB per short solver run on this host. Timings exclude plotting and disk writes. Refinement changes peak temperature substantially. Latent heat, temperature-dependent properties, fluid flow and evaporation are absent.

| Preliminary comparison | Microscopy (µm) | Baseline (µm) | Difference (µm) | Relative |
|---|---:|---:|---:|---:|
| Width |123 ± 6.30|148.36|+25.36|+20.6%|
| Depth |36 ± 3.97|39.80|+3.80|+10.6%|

No parameter was fitted. Width exceeds the reported uncertainty interval. Depth falls just inside it, which alone cannot establish predictive accuracy.
