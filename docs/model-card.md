# Model card — LPBF thermal simulator

## Version 4.0.0 · Research scope

Use [the local resolution checks](flow-stability.md) to assess depth and width separately. Original full width includes raised liquid. The additional substrate projection measures the region below the original plate surface at the scan midpoint. It passed 14/14 adjacent mesh comparisons and 5/7 initial time comparisons, with 30.27 µm width MAE at 4 µm and 0.1 µs. Both flagged substrate widths passed a further halving to 0.025 µs. The other five settings were not evaluated at that ceiling. Do not substitute either width for a validated prediction of the finished track.

[Shared-source tests](flow-stability.md) improved numerical stability on the original controls. The 10 µm grid is unsuitable as a substitute for finer geometry. Width error remains substantial even when successive meshes agree. The joint distribution of gas mass, heat and pressure is an effective closure.

The [current V4 review](v4-reliability.md) compares the analytical and 3D models separately with V2. Use [the model guide](v4-physics.md) for the assumptions of each mode. Single-run success records completion only. The flow geometry remains sensitive to mesh and time discretization. The reduced model performs poorly on the observed Ti64 powder cohort.

The [liquid-only flow option](confined.md) excludes solid faces from pressure correction and reconstructs one surface per column. It cannot represent overhangs, bubbles or flying droplets. Its raw width, depth and optical errors differ substantially from its fitted estimates. Treat all results as research diagnostics.


[3D flow](v4.md) adds a short IN718 pass, diffuse metal fraction, recoil and mass loss. Strong timestep sensitivity, spurious solid motion, boundary heating and assumed gas inertia limit its use to research and numerical comparisons. The one-setting 2024 transfer and grouped statistical corrections cannot certify process accuracy.

## V3 research release

The [moving-grid study](moving.md) underpredicts fusion depth at all seven settings. The [statistical comparison](v3-release.md) uses the same measurement campaign and has no independent validation. Use V3 for solver evaluation and teaching.

The [V3 experiment](v3.md) estimates optical capture for a transverse IN718 slice. It is a reduced physics study with IN625 transport proxies. It does not validate melt depth, surface morphology, fluid velocity or process safety. Steep slopes exceed the capillary approximation in every condition. The one-point correction is post hoc and affects comparison tables only. Independent replication remains open.

## Version 2 scope

Version 2 adds Ti-6Al-4V and IN718, analytical references, screening indicators and uncertainty and optimization studies. The live baseline remains IN625. Use the v2 studies to compare trends, assess model assumptions and reproduce research analyses. The indicators do not establish safe operating conditions or predict certified part quality.

The controlled titanium keyhole ranking (ROC-AUC 0.985) falls to 0.526 on pooled SLM labels. In the titanium map 19 of 121 cases fail (`Enthalpy outside table`). Six of seven IN718 cases solved, with 79.9 µm depth MAE on completed cases; the seventh (`49 µm` beam) hit `Surface potential outside table`. Retain failures in comparisons. The optimizer uses simulated conditions and its feasibility changes with assumed absorption. See the [v2 brief](v2.md) for scope and the [source notices](notices.md) for attribution.

Known v2 property and provenance caveats: Ti-6Al-4V density is fixed at 4420 kg/m³ and IN718 at 8190 kg/m³; the piecewise Mills (2002) Ti-6Al-4V correlation jumps downward at the 1268 K α→β transus (`k`: 21.17→19.62 W/(m·K), `c_p`: 755.7→641.1 J/(kg·K)) and omits α→β latent heat; IN718 properties are held flat above 700 °C. Cunningham et al. (2019) and Dilip et al. (2017) rows were loaded via `MeltpoolNet` (no upstream repository license file; Cunningham includes 2 `LOF` rows in addition to 40 `keyhole`, 5 `desirable`, and 23 unlabeled rows) and were not cross-checked against the *Science* supplementary table directly. Cross-alloy `ΔH/h_s` plots use three distinct `T_ref/T_s` ratios (IN625 `0.661`, Ti-6Al-4V `0.579`, IN718 `0.635`).

## Version 1 overview

A reproducible CPU-based 3D transient heat-conduction suite for single straight laser scans on bare Inconel 625 (IN625) plate. Three solver variants are preserved side-by-side so baselines remain comparable:

| Variant | Module | Discretization & physics | Role |
|---|---|---|---|
| Reference / app control | `src/lpbf/solver.py` + `material.py` | Uniform explicit FVM half-domain, enthalpy inversion, `k(T)`/`c_p(T)` held flat above datasheet limits, latent heat 290 kJ/kg (constant-property mode when `latent_J_kg = 0`), optional top convection, cooldown | Baseline study, CLI, process map, discrete search replay, Streamlit live solve |
| Compiled transfer variant | `src/lpbf/research.py` | Numba-compiled insulated half-domain, no cooldown, surface or half-normal depth-distributed Gaussian source | B-only calibration, 63/189-point transfer grid and three-fold check (agrees with reference surface solver within `10^-8` K) |
| Nonuniform surface-loss variant | `src/lpbf/resolved.py` | Nonuniform explicit FVM (uniform core + 18% expansion), reconstructed face temperatures, optional liquid `c_p`/`k` blend, coupled radiative + Clausius–Clapeyron evaporative flux | Mesh-refinement check, temporal vs. spatial cooling, 31-setting supplemental comparison, virtual camera study |

## Intended use

- Research and educational exploration of 3D transient conduction, enthalpy phase-change numerics, mesh/time convergence, energy accounting, calibration transfer, and equal-budget search comparison.
- Demonstrating failure-visible scientific workflows: explicit energy residuals, warning flags, cached manifests, and separation of calibration from evaluation.

## Out-of-scope uses (do not use for)

- Qualifying LPBF machine parameters, certifying parts, or recommending production laser settings.
- Predicting defect-free printing, keyhole formation/stability, lack-of-fusion porosity, spatter, denudation, or residual stress.
- Replacing thermography, metallography, or multiphysics CFD/free-surface models.

## Omitted physics

The V1 and V2 thermal variants omit melt-pool fluid flow (Marangoni/buoyancy convection), free-surface deformation, recoil pressure, keyhole multiple reflections, plume/plasma attenuation, vapor mass removal from geometry, powder-bed dynamics and porosity, solid-state phase transformations, alloy composition variation, and mechanical stress/distortion. Density is fixed per alloy (`8440 kg/m³` for IN625 v1/v2, `4420 kg/m³` for Ti-6Al-4V v2, `8190 kg/m³` for IN718 v2).

## Evaluation data and calibration status

- **NIST AMB2018-02 AMMT A, B, C** ([Lane et al., pub_id 927485](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=927485)): bare IN625, corrected powers (137.9 / 179.2 W), 170 µm D4σ beam. Originally B guided development; in the transfer study, absorptivity `A` (and optional depth spread `σ`) were fitted on B only, with A and C already observed in earlier work. **Retrospective, not blind validation.**
- **NIST mds2-2923 supplemental tracks** ([Weaver et al., 2023](https://doi.org/10.18434/mds2-2923)): 7 AMMT and 24 EOS M270 IN625 settings at 195 W and 800 mm/s (`D4σ ≥ 120 µm` for EOS M270), evaluated with frozen `A = 0.30` and protocol written before reading outcome columns. Now observed; cannot serve as blind evidence for future fits.
- **Independent laboratory replication** and **matched raw AMMT camera frames** remain open external future work. No synthetic or retrospective dataset is substituted for blind validation. Any future evaluation should freeze the model, extraction rules, and comparison protocol before inspecting the new dataset (following the template of [replication-protocol.md](replication-protocol.md)).

## Key quantitative behavior and known failures

- **Baseline (`A = 0.35`, insulated, 10 µm):** width overpredicted by +12 to +24 µm across A–C; B depth within 1.0%, A/C depths off by +12.8% and −12.4%.
- **Surface fit (`A = 0.30`, insulated, 10 µm):** cut A/C mean absolute width error from 18.01 to 5.48 µm and depth error from 4.54 to 3.40 µm; adding depth spread `σ` improved B but worsened A/C transfer.
- **Supplemental 31-setting check (`A = 0.30`, 5 µm core):** insulated width/depth MAE of 11.92/25.64 µm (AMMT, 7 settings) and 9.11/7.90 µm (EOS M270, 24 settings). Adding surface vaporization and radiation lowered peak temperatures yet worsened depth MAE to 36.91 µm (AMMT) and 11.52 µm (EOS M270). Extreme narrow-beam AMMT track (50 µm, measured 154.3 µm deep) collapsed to 47.7 µm insulated / 21.3 µm with losses — clear conduction-model breakdown.
- **Cooling rates:** temporal fixed-point cooling stabilized within <2% between 4.2 and 3.5 µm meshes, and virtual camera exposure/blur lowered estimates, yet blurred rates (3.16–6.40 MK/s) remained 2.7–4.7× the reported AMMT means (1.08–1.90 MK/s).
- **High-temperature & extrapolation flags:** all A–C runs exceed the 3186.15 K nickel boiling proxy (a diagnostic, not measured alloy boiling) and extrapolate Special Metals `k(T)`/`c_p(T)` above 982/1093 °C. Peak temperatures are never silently clamped.

## Uncertainty and warnings

Runs report explicit warning flags (`high_temperature`, `properties_extrapolated`, `outer_boundary_heating`, `section_still_hot`) and discrete energy residuals (`< 2 × 10^-9` across campaign runs, `< 1.4 × 10^-10` across the 39 baseline runs). Geometry agreement never implies thermal peak or cooling accuracy; five B-compatible grid pairs span 3049–3277 K on A, straddling the boiling proxy.

## Compute profile and licensing

- CPU-only, Python 3.12 (`uv.lock`), no GPU required. Single 10 µm baseline run takes ~0.4 s constant-property; nonuniform 3.5–5 µm runs use Numba and multi-threading with atomic disk caches under `results/`.
- **Code license:** MIT License — see [LICENSE](../LICENSE). Third-party data, publications, and dependencies retain their own terms; see [notices.md](notices.md) and [data/README.md](../data/README.md).
