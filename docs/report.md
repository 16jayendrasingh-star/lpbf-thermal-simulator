# Single-track heat conduction in alloy 625

> This report describes the original 0.35 surface model. The [follow-up study](transfer.md) evaluates calibration, convergence and transfer separately.

The simulator predicts wider tracks than microscopy in all three AMMT cases. It reproduces the development case depth within 1.0%, but misses the two held-out depths by about 12–13%. All three runs exceed the high-temperature proxy. The comparison supports using the model for numerical experiments and highlights limits on its predictive accuracy.

![Experimental comparisons, depth map and search performance](comparison.png)

## Experimental evidence

[Lane et al., Fig. 2 and Tables 3, 4, 6 and 7](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=927485) report corrected powers and D4σ spot size for NIST AMMT. [The baseline study](baseline.md) explains selecting this bare plate, its dimensions, nominal composition and measurement methods. The 170 µm diameter corresponds to an 85 µm Gaussian radius. B guided development. A and C were held out from development of the baseline. No parameter was fitted to measurements. Dimensions below are in µm. Experimental intervals use expanded uncertainty with coverage factor 2. Differences are model minus measurement.

| Case | Power W | Speed m/s | Width measured | Model | Difference | Depth measured | Model | Difference |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A |137.9|0.4|148 ± 6.42|160.40|+12.40 (+8.4%)|42 ± 4.49|47.37|+5.37 (+12.8%)|
| B |179.2|0.8|123 ± 6.30|146.63|+23.63 (+19.2%)|36 ± 3.97|36.37|+0.37 (+1.0%)|
| C |179.2|1.2|106 ± 4.48|129.61|+23.61 (+22.3%)|30 ± 3.26|26.29|−3.71 (−12.4%)|

At the same power, moving from B to C narrows and shallows the melt region in both experiment and simulation. The predicted depth reduction is 10.08 µm versus 6 µm measured. A also triggers a boundary warning. A larger domain should be checked before using its cooling history.

## Model and numerical checks

On a uniform Cartesian half plate, solve ρ ∂H/∂t = ∇²Φ with Φ = ∫k(T) dT and H = ∫cₚ(T) dT + L f(T). Liquid fraction f rises linearly from zero at 1563.15 K to one at 1623.15 K. Density stays at 8440 kg/m³. Explicit face fluxes use differences of Φ. Each step updates H and inverts the monotone table, accounting for latent heat even when a step crosses both thresholds. Bound the step by ρ Δx² / (6 max ΔΦ/ΔH). The zero-latent configuration selects the original constant-property control.

Use [Special Metals tables 2–3](https://www.specialmetals.com/documents/technical-bulletins/inconel/inconel-alloy-625.pdf) with piecewise linear interpolation. Hold conductivity above 982 °C and heat capacity above 1093 °C at their endpoints. Inputs k and cₚ scale the respective curves relative to their values at 760 °C. [The NIST energy study](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=929538) supplies a conservative L of 290 kJ/kg and uses nickel's 3186.15 K boiling point. This proxy cannot resolve alloy vaporization. Extrapolation and high temperatures are flagged separately.

The top receives 2AP exp(−2r²/w²)/(πw²), integrated over each face at mid-step. Assume A = 0.35, ambient start at 298.15 K and insulated faces except the source. The optional top convection term uses the top cell and initial temperature as ambient. The local pass is 0.8 mm with 0.3 mm margins, half-width and depth. Continue for at least 0.8 ms after laser shutoff. Estimate the width and depth by interpolating the solidus envelope at mid-track as in the baseline. Cooling is the positive magnitude of the last downward solidus crossing slope of the nearest surface cell. The crossing can straddle a change in effective heat capacity. Its slope is sensitive to sampling and differs from the NIST interval average.

[Refinement records](refinement.json) end at shutoff to isolate the pass. A fixed probe at (360, 30, 30) µm uses trilinear interpolation. At a requested 1 µs step, constant-property errors against the half-space integral were +37.54, +39.77 and +15.52 K at 20, 10 and 7 µm. The sequence is nonmonotone. At 10 µm, halving the step twice from 2 µs gives an observed temporal order of about 1.02 from successive probe differences. A cosine decay test independently checks the insulated Laplacian stencil.

For phase change at 1 µs the same meshes give widths 137.22, 146.60 and 148.34 µm and depths 36.76, 36.33 and 36.72 µm. The finest pair differs by 1.2% and 1.1%, small compared with the held-out discrepancies. Doubling track length or increasing margins by 50% changes B dimensions by less than 0.01 µm at printed precision. The 10 µm, 2 µs setting is a practical screening resolution. A formal spatial order, converged peak and cooling rate remain unresolved. Over the 39 production runs the largest absolute relative energy residual including top loss was below 1.4 × 10⁻¹⁰.

## Sensitivity and process map

[Run records](runs.json) include one-at-a-time ±10% perturbations around B. These equal fractional changes compare local sensitivity, without assigning probability distributions. The low initial temperature extends below the property table.

| Input varied | Width at −10% / +10% (µm) | Depth at −10% / +10% (µm) |
|---|---:|---:|
| Absorptivity |138.4 / 151.4|33.8 / 39.6|
| Heat capacity |150.4 / 142.6|38.8 / 34.8|
| Conductivity |148.9 / 144.5|36.7 / 36.1|
| Beam radius |140.5 / 150.6|38.6 / 34.8|
| Initial temperature (K) |145.7 / 147.6|36.0 / 36.7|

Absorptivity produced the widest depth range here. Using liquidus instead of solidus gives B width 142.83 µm and depth 34.43 µm. A deliberately strong convection perturbation of 100 W/(m² K) removed 27 µJ and changed the dimensions by less than 0.01 µm. Neither test accounts for omitted fluid motion or vaporization.

The 5 × 5 grid brackets the benchmark powers and extends down to 90 W to sample lower peaks. At fixed speed the predicted depth increases with power. At fixed power it falls with speed. All 25 cells completed, 15 triggered high-temperature or boundary alarms, and every cell extrapolated material properties. No defect classification is inferred.

## Simulation-guided search

Each strategy reveals nine distinct cells from the saved grid. Score = |depth − 36| + 2 max(0, width − 123) in µm, based on B with a deliberately stronger width penalty. A failed solve, boiling alarm, heated outer face or incomplete cooling receives 100 points. Extrapolation is disclosed for every cell. A fixed 3 × 3 grid competes with uniform sampling without replacement and a Gaussian process using expected improvement. Random and GP runs share the first three draws per seed, 0 through 9. The fixed GP uses normalized inputs, RBF length 0.32, prior mean and standard deviation 40 and diagonal jitter 10⁻⁶.

| Strategy | Mean best score | Mean summed solver seconds | Mean replay overhead ms |
|---|---:|---:|---:|
| GP |12.70|55.61|0.82|
| Random |13.35|58.44|0.46|
| Grid |15.13|59.77|0.70|

Times sum original per-cell elapsed times under concurrent load. Replay overhead is measured separately. The full map was computed once. The small difference across ten seeds gives limited evidence for a GP advantage. [Search records](search.json) include sequences and 18 reevaluations of six distinct winners at a halved time step and three absorptivities. At 165 W and 1.2 m/s the score changes from 11.09 at 0.35 absorption to the 100-point alarm at 0.385. The ranking depends on uncertain absorption.

## Intended use and provenance

Use this model to explore conduction, verification and search algorithms. The shortened straight pass, assumed starting temperature, nominal alloy properties and absence of powder, surface deformation, radiation, melt flow, evaporation and recoil limit physical interpretation. The model cannot qualify a machine setting or establish defect risk.

Levine, Ricker and Weaver's [microscopy record](https://doi.org/10.18434/mds2-3830) is public. Its [metadata](https://data.nist.gov/od/id/mds2-3830) links to [NIST data terms](https://www.nist.gov/open/license). The [archive README](https://data.nist.gov/od/ds/mds2-3830/3830_README.txt) describes ten JPEGs. Follow the metadata download URLs for exact filenames. The calculations use published numerical summaries. No third-party micrographs are bundled. Original project code and documentation are released under the [MIT License](../LICENSE); third-party data and publications retain their own terms (see [notices.md](notices.md)).
