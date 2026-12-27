# Does a better fit predict other tracks?

**Fitting just the absorbed fraction reduced mean absolute width error from 18.01 to 5.48 µm on the two transfer conditions.** Allowing an additional depth spread matched the calibration geometry more closely but increased that transfer error to 9.05 µm. Cooling and peak temperature remain substantially less reliable than geometry.

![Verification, case B parameter sweep and predictions](evidence.png)

[Vector figure for presentations](evidence.pdf) · [Methods and baseline](report.md) · [Run records](transfer.json) · [Cross-validation](folds.json)

## Study design

We used the AMMT measurements from [Lane et al., Tables 4–7 and equations 6–7](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=927485). The 0.8 mm computational pass is a local approximation to the longer experimental track. B at 179.2 W and 0.8 m/s supplies the fit. A at 137.9 W and 0.4 m/s and C at 179.2 W and 1.2 m/s test transfer. Their outcomes were already visible in the original study. This is a retrospective comparison with no independent replication.

The original source deposits heat at the top face. The alternative distributes the same absorbed energy over depth z ≥ 0 with a half-normal density proportional to exp(−z² / (2σ²)). Each cell receives the integral between its faces. The width parameter σ represents effective redistribution inside the model. It cannot identify optical penetration or the mechanism of melt flow. Both models keep the measured lateral beam size. The compiled implementation records the maximum transverse section and the last heated state before cooldown.

The 63-point grid spans absorbed fractions 0.24–0.40 every 0.02 and σ from 0 to 24 µm every 4 µm. These are exploratory ranges around the original assumption and below the depth scale of B. Zero selects surface flux. Minimize the sum of squared width and depth differences divided individually by their squared expanded uncertainties (6.30 and 3.97 µm). The weights put errors on comparable scales. We make no distributional or independence assumption. The surface model searches the nine zero-spread points. The distributed model searches all 63. Reported optima depend on the grid and mesh.

## Prediction errors

The following mean absolute errors use A and C only. Length was excluded from fitting.

| Model | Absorbed fraction | σ (µm) | Width (µm) | Depth (µm) | Length (µm) |
|---|---:|---:|---:|---:|---:|
| Original |0.35|0|18.01|4.54|73.63|
| Surface fit |0.30|0|5.48|3.40|33.84|
| Distributed fit |0.32|16|9.05|4.18|47.06|

For B, the distributed fit predicts 121.52 × 35.34 µm against 123 × 36 µm measured. The surface fit predicts 133.97 × 32.26 µm. The second parameter brings both dimensions inside the B measurement intervals. That alone gives little evidence of generalization with two fitted parameters and two measurements.

**Five distinct grid pairs** fall inside both B intervals. Applying these five pairs to A gives depths of 42.82–51.35 µm and peak cell temperatures of 3049–3277 K. This range crosses the 3186.15 K nickel boiling proxy. These are scenario ranges, not confidence intervals. The fitted surface model still exceeds the proxy on A and B. All cases extend thermal properties above their tabulated range.

| Surface fit | Width model / measured (µm) | Depth (µm) | Length (µm) | Cooling (MK/s) | Peak cell (K) |
|---|---:|---:|---:|---:|---:|
| A |150.05 / 148|41.87 / 42|339.90 / 300|2.65 / 1.16|3609|
| B |133.97 / 123|32.26 / 36|392.40 / 359|4.17 / 1.08|3421|
| C |114.91 / 106|23.32 / 30|342.23 / 370|5.94 / 1.90|2816|

The axial profile uses the first cell below the surface next to the symmetry plane. Length spans linearly interpolated solidus crossings. The rear solidus location approximates the experimental inflection point. Cooling is 100 K times speed divided by the trailing distance between 1563.15 and 1463.15 K. A clipped or disconnected profile yields a missing metric. This spatial comparison at shutoff differs from the dashboard baseline's local one-step slope and the experimental camera's spatial and temporal averaging. Lane et al. caution against calibration using cooling. All three predictions exceed the measured mean. No fitted geometry resolves that discrepancy.

## Cross-validation and model choice

For a separate exploratory check, each fold fits two cases and evaluates the third. The held-out observation contributes nothing to that fold's parameter selection. Each condition appears once as the test case. Shared cases across folds limit precision.

| Held out | Surface fraction | Distributed fraction | σ (µm) |
|---|---:|---:|---:|
| A |0.30|0.36|16|
| B |0.30|0.32|12|
| C |0.30|0.30|12|

Across folds, distributed versus surface mean absolute errors are 5.06 versus 7.31 µm for width, 5.19 versus 3.52 µm for depth and 63.63 versus 33.69 µm for length. The extra freedom helps width here at the expense of depth and length. The stable 0.30 surface fit is the more useful candidate for further testing. The original map and optimizer retain 0.35 to preserve the original experiment.

## Numerical evidence

[Aligned probes](aligned.json) separate interpolation error from grid error. With constant properties and a common 0.5 µs requested step, 15 locations coincide with cell centres on every mesh. At shutoff compare the transient half-space integral to cells at x = 180, 240, 300, 360 and 420 µm with (y,z) = (30,30), (30,90), (90,30) µm. Samples store x, y, z in µm followed by reference and simulated kelvin. Observed order is log(error ratio) divided by log(mesh ratio).

| Cell size (µm) | RMS error (K) | Observed order |
|---:|---:|---:|
|20.00|21.13|—|
|12.00|7.81|1.95|
|8.57|3.91|2.06|
|6.67|2.29|2.12|

These probes support approximately second-order behavior in this linear test. The earlier interpolated probe remains documented. Neither establishes the nonlinear model's convergence. The compiled insulated solver also agrees with the NumPy implementation on whole fields and the melt envelope within 10⁻⁸ K in the regression case. The largest absolute relative energy imbalance across the 189 calibration-grid runs was below 2 × 10⁻¹².

[Surface fit checks](surface-checks.json) and distributed checks in transfer.json keep fit parameters fixed. At 1 µs, refining 10 to 7.5 µm changes surface-fit C width from 114.88 to 120.97 µm, depth from 23.25 to 22.79 µm, and cooling from 5.87 to 7.48 MK/s. Width shifts by 6.09 µm, exceeding the experimental expanded uncertainty of 4.48 µm. This limits claims about the exact model ranking. Case A's outer temperature decreases from 335.10 to 298.48 K when margins grow from 0.30 to 0.45 mm. The width and depth stay unchanged to 0.01 µm. Doubling track length also leaves the printed A dimensions unchanged but warms the outer faces. Boundary warnings remain visible.

The highest-value follow-up is a new single-track dataset with independently measured absorption and time-resolved temperature. Freeze the parameters and extraction rules before examining those results. Improve near-surface resolution and check cooling over multiple positions before interpreting absolute thermal histories.
