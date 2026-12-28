# V3 moving interface and experimental checks

**Keep the original alpha as the control.** The moving calculation conserves enthalpy during displacement but underpredicts laser coupling and fusion depth at every tested setting. A direct cavity-depth comparison remains open.

![Predictions versus NIST observations for two separate experiments](moving.png)

Each panel contains seven settings. The diagonal marks agreement. Horizontal bars on microscopy means show one sample standard deviation across six sections. Optical and microscopy measurements use different beam diameters. No fitting or offset correction was applied.

## 1. Conservative enthalpy transport

For positive downward nodal displacement, column thickness equals the fixed bottom depth minus the average of the two surface nodes. Divide it into equal layers. Across each lateral face, transfer the cumulative volume displaced by all columns to the left. A balanced surface therefore has zero flux at both boundaries. The reduced model puts this transfer in the surface layer. At internal horizontal faces the swept fraction decreases linearly to zero at the bottom. Upwind specific enthalpy times swept volume leaves one cell and enters its neighbour. Divide the updated inventory by the new volume at fixed density.

With no heat input, tests check individual transfers, total energy over a closed deformation, bounds and a uniform state. A sinusoidal displacement over a stationary quadratic depth profile reduces mean absolute error by a factor above 1.7 per doubling on 16, 32 and 64 cells per side. The upper profile is constant to isolate vertical remapping. This test does not establish convergence of nonlinear melt dynamics.

## 2. Heated interface

Use `simulate(..., geometric=True, constrained=True, moving=True)`. Heating and circulation act on the old grid, then motion remaps the updated inventory. Conduction uses vertical spacing and lateral face overlaps. The grid is a staircase approximation to the sloped optical surface. Circulation still uses the reference-grid stream function. The melt limit bounds displacement by historical liquid-equivalent thickness. Adding present displacement to that bound led to excessive compression in a trial. The solver rejects compressed or collapsed grids, unbalanced motion and excessive fluxes. Evaporation removes energy only. There is no mass-loss model, full momentum solution or overhanging wall.

[Ten runs](moving.json) use [NIST optical data](https://doi.org/10.18434/mds2-3842) as processed in the [alpha protocol](v3-protocol.md). Maximum absolute thermal residual was below 3.2 × 10⁻¹⁴ of incident energy. Seven-setting coupling MAE reached 29.73 percentage points versus 28.31 with the fixed thermal mesh and melt bound and 10.73 for the original alpha. All moving runs triggered the melt limit, steep-wall and boiling-proxy flags.

| Case 0 spacing (µm) | Maximum step (µs) | Peak displacement (µm) | Coupling error (pp) |
|---:|---:|---:|---:|
|5|0.04|19.32|−29.63|
|5|0.02|19.55|−29.62|
|4|0.02|19.48|−29.83|
|3|0.02|19.63|−30.21|

The fixed-step spatial sequence is nonmonotonic in displacement. No extrapolated cavity depth is justified.

## 3. Geometry evidence

The [NIST benchmark description](https://www.nist.gov/system/files/documents/2022/05/26/AMB2022-03%20Measurement%20and%20Challenge%20Descriptions_1.01.pdf) distinguishes optical measurements from cross sections. The [microscopy comparison](sections.json) reruns each [BP1 setting](https://doi.org/10.18434/mds2-2718) with its own power, speed and 49, 67 or 82 µm diameter, following the [V2 beam convention](stage3-in718-protocol.md). These 42 measurements were previously used in V2. This is a retrospective comparison.

At 4 µm spacing and maximum 0.02 µs steps, width counts columns reaching the solidus in any cell. Depth uses the deepest lower face reaching the solidus over all time steps, measured from the original plate plane. These cell-scale proxies omit subsequent cooling beyond the simulated pass. Mean absolute errors across condition means were 10.76 µm for width and 108.19 µm for depth. At 285 W, 0.96 m/s and 49 µm, the predicted fusion depth was 36.83 µm against 227.22 µm measured. Peak surface displacement was 15.62 µm. Comparing that displacement to the fusion boundary would mix distinct observables.

### Direct cavity data needed

No matched, time-resolved transverse IN718 cavity traces were located. For future measurements, use calibrated bare-plate transverse sections at a fixed station, with time zero at beam-centre passage and positive maximum depression relative to the original surface. Verify imaging orientation, spatial calibration, exposure, uncertainty and independent provenance before scoring. A longitudinal projection can span multiple stations. Keep each track separate. The CSV header is

```csv
source,track,material,surface,observable,power_W,speed_m_s,d4sigma_um,time_us,depth_um
```

Use a source identifier, unique track within source, IN718, bare and transverse_cavity_depth. Supply at least two strictly increasing observations per track. The scorer runs the specified settings, samples step-end deformation at measured times without extrapolation or lag fitting and reports frame-weighted MAE, bias, RMSE and sampled peak difference per track. Synthetic tests exercise the scorer only.

## Reproduce

Run from the repository root after locked setup. The optical study uses the digest-checked NIST inputs, downloading if absent. The microscopy study uses frozen means in docs/v2_stage3.json. The final command requires external measurements.

```sh
uv run --locked python -m lpbf.moving_study
uv run --locked python -m lpbf.geometry > docs/sections.json
uv run --locked python scripts/moving_plot.py
uv run --locked pytest tests/test_moving.py tests/test_geometry.py
uv run --locked python -m lpbf.geometry --traces data/raw/cavity.csv
```
