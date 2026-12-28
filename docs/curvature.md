# V3 surface mechanics experiment

All seven IN718 cases in the initial V3 model developed slopes beyond the small-slope approximation. We kept the thermal inputs and the NIST comparison fixed and changed the surface mechanics. The original alpha remains the dashboard default.

![Optical capture and calculated surface movement](curvature.png)

| Variant | Coupling mean absolute error | Case 0 maximum displacement |
|---|---:|---:|
| Alpha, linearized capillarity |10.73 percentage points|196.26 µm|
| Geometric curvature |13.94 percentage points|613.93 µm|
| Geometric curvature with a melt limit |28.31 percentage points|28.03 µm|

These are uncorrected comparisons with the [same NIST optical measurements](https://doi.org/10.18434/mds2-3842) as the [alpha study](v3.md). No new measurement was fitted. The data contain no independent displacement target. A lower optical error does not establish a more accurate cavity shape.

## What changed

For segment slope s, the vertical component of the unit tangent is s/√(1+s²). The new capillary pressure takes the right minus left difference of that quantity, divided by projected node spacing and multiplied by surface tension. This equals the negative derivative of the polygon's surface energy per projected width. Unlike the original linear term, the force stays bounded as the slope increases. Tests check the energy derivative and convergence to the curvature of a circular arc.

Replacing the linear term alone exposes a failure. Every case exceeds the 300 µm computational depth, reaching 506–704 µm. The code retains those runs as diagnostics. The simulation's fixed thermal columns do not move material out of the way of the surface, so the apparent cavities cannot be interpreted physically.

A second variant calculates the historical maximum vertically connected liquid-equivalent thickness shared by the two columns adjoining each node. It projects the trial velocities onto zero net area change in each mobile interval with a one-sided limit on downward displacement. Pinned segments separate the intervals. The projection minimizes squared velocity changes and reports how often a constraint binds. This is an experimental bound, not a moving-mesh solution. It changes both the volume projection and the displacement limit. Previous melting does not guarantee that material remains liquid.

## Checks and decision

Case 0 hit the limit in 2,490 of 8,594 steps. Refining from 5 to 3.125 µm changed constrained capture from 35.27% to 34.76%, while maximum slope increased from 7.02 to 10.49. All constrained runs still flag steep walls. The largest absolute normalized thermal residual over 27 calculations was below 1.3 × 10⁻¹³. Conservation checks do not resolve the geometric discrepancy.

Keep the earlier alpha and both variants available for comparison. The next test should move enthalpy consistently with the interface and verify conservation on prescribed moving shapes before adding recoil. A separate cavity-depth measurement is needed to assess shape. Do not tune capillarity to these optical residuals.

## Reproduction

Run from the project root with the locked V3 environment and the bundled alpha study. The first command performs 27 solves. The second builds the figure and CSV.

```sh
uv run --locked python -m lpbf.curvature
uv run --locked python -m lpbf.curvature_view
```

[All results and source digests](curvature.json) · [Per-condition table](curvature.csv). In the app, choose **Melt flow (v3)** and then **Curvature study**.
