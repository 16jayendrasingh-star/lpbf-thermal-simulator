# Stage 3a preregistered protocol — bare-plate IN718 (`AMB2022-03`) · 2026-12-27

Frozen **before computing group means or inspecting all rows** of `AMB2022-718-SH1-MeltPool_Cross-Section_Measurement_Results.xlsx` (`AMB2022-718-SH1-BP1` single tracks). Only column headers, unique `(v, P, d)` input combinations (7 conditions × 6 replicates = 42 measurements), and the first 3 rows were viewed during dataset discovery.

## 1. Data source & digest (raw file stays gitignored)

- **NIST `AMB2022-03` (`10.18434/mds2-2718`):** `AMB2022-718-SH1-MeltPool_Cross-Section_Measurement_Results.xlsx`, SHA-256 `2cfaac96aaca3dabb77b7029f842cdcc7e75c5a2cf3577d0734823246364a931` (verified against NIST `.sha256` sidecar). Public domain / NIST open data terms.
- Single-track bare-plate subset: `Sample == 'AMB2022-718-SH1-BP1'` (`42` measurements across `7` conditions, `v ∈ {800, 960, 1200} mm/s`, `P ∈ {245, 285, 325} W`, `D ∈ {49, 67, 82} µm`).

## 2. Frozen IN718 material model (`configs/in718.json`)

- Sources: Mills (2002), Special Metals / VDM datasheets (tabulated knots up to `700 °C`, held flat above `700 °C` with explicit `properties_extrapolated` flag).
- Constant solid density: $\rho = 8190\text{ kg/m}^3$.
- Solidus / liquidus / boiling proxy: $T_s = 1533.15\text{ K}$, $T_l = 1609.15\text{ K}$, $T_v = 3186.15\text{ K}$ (nickel boiling proxy).
- Latent heat of fusion: $L = 227\,000\text{ J/kg}$ (linear across $[T_s, T_l]$).
- Reference scaling at $700\text{ }^\circ\text{C}$ ($973.15\text{ K}$): $k = 23.8\text{ W/(m}\cdot\text{K)}$, $c_p = 580\text{ J/(kg}\cdot\text{K)}$, $h_s = \rho c_p (T_s - T_0) = 5.866\text{ GJ/m}^3$.
- Effective absorptivity: **$A = 0.30$** (frozen from IN625 Stage 1 bare-plate conduction baseline; **zero fitting** to IN718). Note that NIST also publishes separate dynamic laser coupling data (`AMB2022-03`) — elevated coupling inside vapor depressions is expected to cause large negative depth bias in any fixed-$A$ conduction model.
- Beam convention: `Beam diameter (gauss, avg) (µm)` treated as $D_{4\sigma} = 2 w_0 = 4 \sigma$.

## 3. Frozen evaluation settings

- Insulated nonuniform surface-reconstructed enthalpy FVM (`h_um = 5.0 µm`, `step_us = 0.35 µs`, `margin_um = 400 µm`, `track = 0.8 mm`, `A = 0.30`).
- Report per-condition measured mean ± sample SD ($n = 6$), predicted width/depth, signed errors, MAE, `ΔH/h_s` (`king_sigma`), `D/W`, energy residuals, and every solver failure/table-limit exceedance transparently.
