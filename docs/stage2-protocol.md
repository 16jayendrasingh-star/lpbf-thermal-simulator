# Stage 2 preregistered protocol — Ti-6Al-4V · 2026-12-27

Frozen **before inspecting any Ti-6Al-4V outcome column** (`depth of meltpool`, `width of melt pool`, `length of melt pool`, or `meltpool shape`) in `meltpoolnet_regression.csv` or `meltpoolnet_classification.csv`. Only input columns (`Material`, `Sub-process`, `Power`, `Velocity`, `beam D`, `layer thickness`, `paper ID`, and non-null counts) were inspected prior to writing this protocol.

## 1. Data sources & SHA-256 hashes (raw files remain gitignored)

- **`meltpoolnet_regression.csv`** (Akbari et al., 2022, *Addit. Manuf.* 55, 102817; `BaratiLab/MeltpoolNet`):
  `sha256 = 197b111bcb3c531d38c8dd7ea0d4e1f78c8b6b03e0fd900a5505c2b18414a4f6`
- **`meltpoolnet_classification.csv`** (same repository):
  `sha256 = 5c2a2a719af790acd5f948f7f17c22c806b41f48283ca31e7cdf439c63a2bf80`
- Because the upstream GitHub repository has no explicit license file, raw CSVs stay excluded under `data/raw/` (gitignored) and are not redistributed; only acquisition URLs, digests, model predictions, and aggregate evaluation metrics are recorded.

## 2. Frozen Ti-6Al-4V material model (`configs/ti64.json`)

- Source: **Mills (2002)**, *Recommended Values of Thermophysical Properties for Selected Commercial Alloys* (Woodhead Publishing), and **Boivineau et al. (2006)** liquid-state compilation.
- Constant solid density: $\rho = 4420\text{ kg/m}^3$ (density-variation expansion omitted and flagged).
- Phase thresholds: $T_s = 1877\text{ K}$, $T_l = 1923\text{ K}$, $T_v = 3533\text{ K}$ (vaporization diagnostic proxy; peak temperatures are never clamped).
- Latent heat of fusion: $L = 286\,000\text{ J/kg}$ (linear across $[T_s, T_l]$).
- Thermal conductivity $k(T)$ [W/(m·K)]:
  - $T \le 1268\text{ K}$: $1.2595 + 0.0157\,T$
  - $1268 < T \le 1923\text{ K}$: $3.5127 + 0.0127\,T$
  - $T > 1923\text{ K}$: held flat at liquidus value $33.4\text{ W/(m}\cdot\text{K)}$ (`-12.752 + 0.0240 * 1923 ≈ 33.40`); flag `properties_extrapolated` when $T > 1923\text{ K}$ or $T < 298.15\text{ K}$.
- Specific heat capacity $c_p(T)$ [J/(kg·K)]:
  - $T \le 1268\text{ K}$: $483.04 + 0.2150\,T$
  - $1268 < T \le 1923\text{ K}$: $412.70 + 0.1801\,T$
  - $T > 1923\text{ K}$: $831.0$
- Reference scaling properties (evaluated at solid midpoint $T_{\text{mid}} = \tfrac{1}{2}(T_0 + T_s) = 1087.575\text{ K}$):
  - $k_{\text{ref}} = 18.334\text{ W/(m}\cdot\text{K)}$, $c_{p,\text{ref}} = 716.87\text{ J/(kg}\cdot\text{K)}$, $\alpha_{\text{ref}} = 5.786\times 10^{-6}\text{ m}^2/\text{s}$, $h_s = \rho c_{p,\text{ref}}(T_s - T_0) = 5.003\text{ GJ/m}^3$.
  - Report RT-property normalized enthalpy ($k = 6.7$, $c_p = 546$, $h_s = 3.811\text{ GJ/m}^3$) alongside as a sensitivity column without selecting by outcomes.
- Initial temperature: $T_0 = 298.15\text{ K}$.
- Effective absorptivity: **$A = 0.35$** (fixed conduction-mode bare-plate near-IR literature baseline from Trapp/Matthews/Ye; **zero fitting** to any Stage 2 outcome).
- Beam convention: `beam D` treated as $D_{4\sigma} = 2 w_0 = 4 \sigma$. Any mismatch in upstream papers' beam definition is explicitly disclosed.

## 3. Frozen evaluation sets & metrics

1. **Primary (bare plate, zero powder mismatch) — Cunningham et al. (2019), *Science* (`paper ID = '34'`, $n = 70$, $D = 95, 140\text{ µm}$):**
   - Insulated nonuniform surface-reconstructed enthalpy FVM (`h_um = 5.0 µm`, `step_us = 0.35 µs`, `margin_um = 450 µm`, `track = 0.8 mm`, `A = 0.35`; note explicit Ti-6Al-4V CFL at `5.0 µm` is `~0.46 µs`, set purely from material properties before inspecting outcomes).
   - Compare predicted conduction solidus depth against reported depth **explicitly noting** that Cunningham et al. (2019) report X-ray **vapor-depression depth**, not the full conduction melt-pool bottom.
   - Report all signed depth residuals, split by measured `meltpool shape` and by `ΔH/h_s` relative to King et al.'s 316L threshold (`30.0`, `king_sigma`).
2. **Secondary (powder-bed mismatch disclosed) — Dilip et al. (2017), *Prog. Addit. Manuf.* (`paper ID = '2'`, $n = 16$, $D = 30\text{ µm}$, $30\text{ µm}$ powder layer):**
   - Same frozen physics (`A = 0.35`, `h_um = 5.0 µm`, `step_us = 0.35 µs`, `margin_um = 400 µm`).
   - Report all 16 signed width/depth residuals, MAE, and `D/W`. Do not tune `A` for powder or drop failing runs.
3. **Tertiary (defect-mode classification) — `meltpoolnet_classification.csv`, all Ti-6Al-4V SLM rows:**
   - Evaluate frozen `ΔH/h_s` (`king_sigma`, `T_mid` baseline) and report class counts, median/IQR per class, and **unfitted** ROC-AUC + confusion counts for `keyhole` at the fixed King et al. `30.0` threshold. Also report RT-property sensitivity.
4. **Dense 121-cell Ti-6Al-4V printability & `G–R` solidification maps:**
   - $P \in [60, 460]\text{ W}$ (11 values, step 40 W) $\times v \in [0.2, 2.0]\text{ m/s}$ (11 values matching Stage 1), $D_{4\sigma} = 95\text{ µm}$, $A = 0.35$, `h_um = 7.5 µm`, `step_us = 0.4 µs`, `margin_um = 400 µm`.
   - Overlay Cunningham et al. (2019) $95\text{ µm}$ bare-plate points directly on the $(v, P)$ printability map.
   - Extract trailing-solidus $(G, R)$ from 3D shutoff fields at $(200\text{ W}, 0.4 / 0.8 / 1.2\text{ m/s})$ (`95 µm`, `h_um = 7.5 µm`, `step_us = 0.35 µs`). Do not plot unverified CET polynomial constants.

## 4. Reporting rules

Retain every failure, out-of-bounds table error, missing metric, and negative result. Do **not** adjust `A`, `k(T)`, `c_p(T)`, thresholds, or inclusion rules after inspecting outcomes.

---

*Post-release clarification:* `configs/ti64.json` originally carried an unused `ref_T_rt_K: 298.15` field while `ti64_study.py` used the tabulated Mills (2002) room-temperature pair `(6.7 W/(m·K), 546.0 J/(kg·K))` (whereas the piecewise-linear correlation evaluates to `(5.94, 547.1)` at `298.15 K`). The config now declares `ref_k_rt_tab_W_mK` and `ref_cp_rt_tab_J_kgK` explicitly without changing any numerical values. Cunningham et al. (2019) and Dilip et al. (2017) rows were loaded from `MeltpoolNet` and not cross-checked directly against the *Science* supplementary table.
