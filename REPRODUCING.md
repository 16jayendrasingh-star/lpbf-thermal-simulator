# Reproducing the LPBF studies

[Project overview](README.md) · [V4 release notes](docs/v4-release.md) · [Data acquisition](data/README.md)

Run all commands from the source root. The original reports describe earlier experiments. Keep their model settings separate when comparing results.

## Version 4 checks

[Flow stability study](docs/flow-stability.md) · [Reproduce V2 vs V4](docs/v4-reliability.md) · [Matched errors](docs/v4-reliability-summary.csv) · [Model assumptions](docs/v4-physics.md) · [Run the dashboard](#run-locally)

Use Python 3.12 and uv from the repository root. The following commands use the CPU and bundled studies. No raw workbooks or GPU are needed.

```sh
uv sync --locked
uv run --locked lpbf-simulate balanced 285 0.96 67 --output results/example.json
uv run --locked python -m lpbf.studies.benchmark
```

The simulator takes model, power (W), scan speed (m/s) and D4σ diameter (µm). IN718 is the default. Select IN625 or Ti64 with `--alloy`. Use `thermal` for the V2 conduction control or `flow` with `--settings configs/flow.json` for the slower experimental 3D scenario. The CLI returns a JSON record and exits nonzero for failed or unresolved runs. An individual successful run carries no convergence claim.

On the six shared IN718 settings the V4 balanced model reduces depth MAE from 79.93 to 8.25 µm and width MAE from 12.91 to 7.60 µm. IN625 width and titanium powder predictions worsen. The software repair recovers one failed gas run without changing baseline flow scores. **The 3D solver remains sensitive to discretization.** Use these models for research and comparison only.

The opt-in [shared source](configs/flow-joint.json) passed the original 12 numerical checks on two settings. In the wider [seven-setting study](docs/joint-local.csv), depth passed all three local refinement checks at every setting. Full width passed all three at only one. The separate [width below the original surface](docs/joint-plate.csv) passed both mesh checks at all seven settings and the initial time check at five. Both remaining settings passed a [further time halving](docs/flow-stability.md#width-below-the-original-plate-surface). To verify the saved tables, run

```sh
uv run --locked python -m lpbf.studies.stability
uv run --locked python -m lpbf.studies.plate --verify
uv run --locked python -m lpbf.studies.plate_time --verify
```

For a new calculation, use the [5 µm example](configs/flow-fine.json) for one solve or request the [four-run resolution check](docs/flow-stability.md#check-a-new-flow-calculation). The latter can take tens of minutes. The example below uses the one setting that passed all three comparisons. A sensitive or incomplete result returns a nonzero exit code and retains the diagnostic records.

```sh
uv run --locked lpbf-simulate flow 245 0.96 67 --settings configs/flow-joint.json --check-resolution --output results/checked.json
```

## Earlier dashboard studies

[V4 target scorecard](docs/v4-targets.md) · [Predictions by setting](docs/v4-targets.csv) · [Evaluation protocol](docs/v4-targets-protocol.md)

Open **3D flow (v4) → Liquid-only flow → V4 targets**. Retrospective calibrated estimates reach 6.23 µm depth MAE, 9.06 µm width MAE and 3.22 percentage points coupling MAE. The raw solver remains time-step sensitive. A simpler fitted scaling law has smaller errors on the original seven settings.

[V4 fusion sections and beam sensitivity](docs/section-study.md) · [37-run diagnostics](docs/section-study.json)

Open **3D flow (v4) → Liquid-only flow → Fusion sections**. Integrating the beam over each ray footprint improves average depth error on seven previously studied settings. Width remains biased and the 49 µm case is highly sensitive to time step. The original beam stays the default.

[New V4 liquid-only flow comparison](docs/confined.md) · [Download 35 prediction rows](docs/confined-scores.csv) · [Numerical controls](docs/confined.json)

Open **3D flow (v4) → Liquid-only flow** for the rotatable surface, velocity sections, independent code checks and errors on six additional IN718 settings. The new solver stops artificial solid motion and improves raw width and coupling versus the original V4 ray experiment. Its raw depth error is larger. The fitted and raw results are separate.

![V4 raw and fitted estimates](docs/confined.png)

## Earlier V4 experiments
[3D flow study and limits](docs/v4.md) · [Paired predictions](docs/paired.csv) · [Transfer protocol](docs/v4-protocol.md)

Open **3D flow (v4)** to explore the computed metal surface and flow, then switch to **Before and after**. Across seven IN718 settings the 3D solver reduced depth error but worsened width. The separate 2024 transfer check covers one additional setting.

![Fusion depth and width before and after](docs/paired.png)

## [V3.0.0 release](https://github.com/16jayendrasingh-star/lpbf-thermal-simulator/releases/tag/v3.0.0)

[Release notes and verification](docs/v3-release.md) · [Depth benchmark](docs/depth.csv) · [Run locally](#run-locally)

This research release adds a moving-grid comparison under **Melt flow (v3) → Moving grid**. It underpredicts fusion depth at all seven microscopy settings. Live cavity geometry remains unverified.

[Moving interface and experimental checks](docs/moving.md) · [Fusion geometry results](docs/sections.json)

[New V3 curvature study](docs/curvature.md) · [Seven-setting comparison CSV](docs/curvature.csv)

Open **Melt flow (v3) → Curvature study** to compare finite-slope forces, melt-limited motion and the initial alpha. The new variants remain experimental.

**Does a moving surface explain laser coupling?** The new IN718 transverse slice combines thermocapillary circulation, recoil, capillarity and multiple specular reflections. It cuts the optical mean absolute error from 33.36 to 10.73 percentage points versus fixed 30% absorption, but overestimates all seven NIST means. The retrospective case 0 correction is reported separately.

[Research brief PDF](docs/v3-study.pdf) · [Methods and limitations](docs/v3.md) · [Comparison CSV](docs/v3-coupling.csv) · [Protocol](docs/v3-protocol.md)

![Surface and optical response](docs/v3.png)

Run the local app as described below and open **Melt flow (v3)**. The saved 61-frame case works offline after setup. The V2 3D controls and datasets remain separate. Rebuild V3 from the project root with the following commands. The first downloads two digest-checked public files if absent. The optional PDF build uses isolated script dependencies.

```sh
uv sync --locked
uv run --locked python -m lpbf.v3
uv run --locked python -m lpbf.v3_view
uv run scripts/v3_report.py
```

## [V2.0.0 release](https://github.com/16jayendrasingh-star/lpbf-thermal-simulator/releases/tag/v2.0.0)

[Read the four-page v2 research brief](docs/v2.pdf) · [Stage 1](docs/stage1-printability.md) · [Stage 2](docs/stage2-ti64.md) · [Stage 3](docs/stage3-uq-bo-in718.md)

Version 2 extends the archived IN625 work to Ti-6Al-4V and IN718, with analytical checks, printability indicators, sensitivity analysis and constrained optimization. Open the three v2 views in the local app after setup. Rebuild the brief with `uv run scripts/v2_report.py`. The v1 report and numerical controls remain available below.

## Version 1 baseline (IN625)

**New study · [Mesh refinement, cooling and 31 supplemental conditions](docs/replication.md)**

The finest two meshes agree within 0.30 µm on width and 0.10 µm on depth for the original three tracks. A surface energy-loss model reduced temperature peaks but increased depth errors on both machines. Open **Replication** in the app to compare measurement intervals, inspect model warnings and export errors.

[Comparison figure](docs/replication.pdf) · [Per-setting errors](docs/errors.csv) · [Evaluation protocol](docs/replication-protocol.md)

**Does a better fit to one laser track predict two others?** On NIST alloy 625 data, fitting only the absorbed fraction cut average width error on A and C from 18.01 to 5.48 µm. A second fitted parameter improved the calibration case but transferred less well in this comparison. The finer mesh exposed an unresolved width error on C.

![Model transfer and convergence](docs/evidence.png)

[Read the transfer study](docs/transfer.md) · [Download the vector figure](docs/evidence.pdf) · [Original technical report](docs/report.md)

The local Streamlit app combines a transient 3D enthalpy solver, recorded scan playback, a power–speed map, search replay and an interactive **Transfer study**. Explore all 63 parameter combinations across three conditions. The earlier live simulation, map and search remain IN625-only controls.

## Run locally

From the project root with uv and Python 3.12 available, run

```sh
uv sync --locked
uv run streamlit run app/main.py --server.address 127.0.0.1
```

Open the local address printed by Streamlit. Use the sidebar to run a bounded simulation. The other views use the saved study, independently of live inputs.

For a single simulation and local checks, run

```sh
uv run python -m lpbf configs/in625.json
uv run pytest -q
uv run ruff check
uv run ruff format --check
```

Each original IN625 CLI run creates a unique folder in results with a JSON manifest, plot and compressed arrays. The archive includes the final half-domain in (z, y, x) order, coordinate vectors, sampled top layers and times, mid-track envelope and local history. The manifest reports SI settings, solver fingerprint, run status, warnings and energy accounting. Use configs/ammt-b.json for the original constant-property control.

## Reproduce the Version 1 study

Run from the project root in this order. These commands replace the corresponding generated files in docs. The verification and sweep commands use four and six worker processes respectively. The original study uses Linux memory reporting.

```sh
uv run python -m lpbf.study
uv run python -m lpbf.verify
uv run python -m lpbf.experiment
uv run python -m lpbf.search
uv run python -m lpbf.demo
uv run python -m lpbf.figures
```

The sweep caches completed cases under results/cache by inputs, solver source and library versions. Repeating the command retries failures. The search replays saved evaluations, then checks winners at a smaller time step. Runtime and overhead vary with load.

Read the [technical report and model limitations](docs/report.md) and [initial reference study](docs/baseline.md). All three benchmark cases exceed the high-temperature proxy. The results are research estimates. Original code and documentation are released under the [MIT License](LICENSE); third-party data and references retain their own terms (see [docs/notices.md](docs/notices.md)).

## Reproduce the research extension

Run from the project root. The compiled solver warms up on first use. The research commands overwrite their saved outputs, including measured runtimes. Regenerate the folds after the transfer study so the file digests agree.

```sh
uv run --locked python -m lpbf.aligned
uv run --locked python -m lpbf.protocol
uv run --locked python -m lpbf.validation
uv run --locked python -m lpbf.robustness
uv run --locked python -m lpbf.evidence
uv run --locked pytest -q
```

The new figures are generated from the saved studies. The numerical discussion in the report describes the bundled runs. Review it after changing the physics, search grid or measurement conventions.

## Reproduce the 31-setting comparison

From the project root after a locked sync, run the following commands. The workbook import needs network access on first use and verifies the original NIST file digest. Other commands operate locally. Saved results support offline viewing. The campaign runs nine CPU workers and caches completed solves under results/resolution. The cooling and fine checks recalculate time histories.

```sh
uv run --locked python -m lpbf.campaign
uv run --locked python -m lpbf.cooling
uv run --locked python -m lpbf.fine
uv run --locked python -m lpbf.supplement
uv run --locked python -m lpbf.replication
uv run --locked pytest -q
```

The new experiment uses its own nonuniform solver and preserves the earlier controls. See [the report](docs/replication.md) for the boundary model, assumptions and interpretation.

## Reproduce the virtual camera study and combined PDF

Run from the project root after the locked sync to regenerate the 72 virtual AMMT camera estimates and rebuild the combined study PDF:

```sh
uv run --locked python -m lpbf.camera
uv run scripts/report.py
uv run --locked pytest -q
```

Read the [camera response note](docs/camera.md), [model card](docs/model-card.md), [data acquisition guide](data/README.md) and [attribution and licensing notices](docs/notices.md). The combined PDF is saved at [docs/study.pdf](docs/study.pdf).

## v2 · Stage 1: IN625 printability map, analytical benchmark and solidification G–R

Run from the project root after the locked sync to reproduce the 121-cell IN625 printability sweep, Rosenthal / Eagar–Tsai comparison, 34-track NIST keyhole-collapse test and `G–R` solidification map (leaving all `v1.0.0` baselines intact):

```sh
uv run --locked python -m lpbf.printability
uv run --locked python -m lpbf.printability_plots
uv run --locked pytest -q
```

Read the [Stage 1 report](docs/stage1-printability.md) ([PDF figure](docs/v2_printability_in625.pdf)) or open **Printability (v2)** in the Streamlit app.

## v2 · Stage 2: Ti-6Al-4V preregistered validation & cross-alloy collapse

Run from the project root (with SHA-256-verified local CSVs in `data/raw/`, see [data/README.md](data/README.md)) to reproduce the Mills (2002) Ti-6Al-4V printability map, Cunningham et al. (2019) bare-plate keyhole-onset evaluation (`ROC-AUC = 0.985`, `F1 = 0.947` unfitted), Dilip et al. (2017) powder-bed mismatch check, `MeltpoolNet` pooled-label check, and cross-alloy collapse figure:

```sh
uv run --locked python -m lpbf.ti64_study
uv run --locked python -m lpbf.ti64_plots
uv run --locked pytest -q
```

Read the [Stage 2 report](docs/stage2-ti64.md) ([protocol](docs/stage2-protocol.md), [PDF figure](docs/v2_ti64_printability.pdf)) or open **Ti-6Al-4V (v2)** in the Streamlit app.

## v2 · Stage 3: IN718 (`AMB2022-03`), global Sobol UQ, Bayesian identifiability & continuous constrained BO

Run from the project root (requires local `data/raw/AMB2022-718-SH1-MeltPool_Cross-Section_Measurement_Results.xlsx` for `stage3_study` and `data/raw/meltpoolnet_regression.csv` for `stage3_plots`; see [data/README.md](data/README.md)) to reproduce the bare-plate IN718 evaluation (`6/7 ok`, keyhole regime; `49 µm` beam hit `Surface potential outside table`), `1792`-run direct 3D FVM Sobol sensitivity (`N = 256`, `max |res| = 6.66e-16`), Bayesian `(A, σ)` posterior (`ESS = 4.27`, `P(T_A > 3186 K | B) = 35.7%`, discrete step-function quantiles), and `5`-seed continuous constrained Matérn 5/2 GP-BO benchmark (with `5 µm` and `A ± 10%` winner checks):

```sh
uv run --locked python -m lpbf.stage3_study
uv run --locked python -m lpbf.stage3_plots
uv run --locked pytest -q
```

Read the [Stage 3 report](docs/stage3-uq-bo-in718.md) ([IN718 protocol](docs/stage3-in718-protocol.md), [PDF figure](docs/v2_stage3_uq_bo.pdf)) or open **UQ & BO (v2)** in the Streamlit app.
