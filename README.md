# LPBF thermal simulator · V3.0.0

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

## Version 1 baseline

**New study · [Mesh refinement, cooling and 31 supplemental conditions](docs/replication.md)**

The finest two meshes agree within 0.30 µm on width and 0.10 µm on depth for the original three tracks. A surface energy-loss model reduced temperature peaks but increased depth errors on both machines. Open **Replication** in the app to compare measurement intervals, inspect model warnings and export errors.

[Comparison figure](docs/replication.pdf) · [Per-setting errors](docs/errors.csv) · [Evaluation protocol](docs/replication-protocol.md)

**Does a better fit to one laser track predict two others?** On NIST alloy 625 data, fitting only the absorbed fraction cut average width error on A and C from 18.01 to 5.48 µm. A second fitted parameter improved the calibration case but transferred less well in this comparison. The finer mesh exposed an unresolved width error on C.

![Model transfer and convergence](docs/evidence.png)

[Read the transfer study](docs/transfer.md) · [Download the vector figure](docs/evidence.pdf) · [Original technical report](docs/report.md)

The local Streamlit app combines a transient 3D enthalpy solver, recorded scan playback, a power–speed map, search replay and an interactive **Transfer study**. Explore all 63 parameter combinations across three conditions. The earlier simulation, map and search preserve the original baseline.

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

Each CLI run creates a unique folder in results with a JSON manifest, plot and compressed arrays. The archive includes the final half-domain in (z, y, x) order, coordinate vectors, sampled top layers and times, mid-track envelope and local history. The manifest reports SI settings, solver fingerprint, run status, warnings and energy accounting. Use configs/ammt-b.json for the original constant-property control.

## Reproduce the study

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

Run from the project root to reproduce the bare-plate IN718 evaluation (`6/7 ok`, keyhole regime), `448`-run direct 3D FVM Sobol sensitivity (`max |res| = 6.66e-16`), Bayesian `(A, σ)` posterior (`ESS = 4.27`, `P(T_A > 3186 K | B) = 35.7%`), and `5`-seed continuous constrained Matérn 5/2 GP-BO benchmark (with `5 µm` and `A ± 10%` winner checks):

```sh
uv run --locked python -m lpbf.stage3_study
uv run --locked python -m lpbf.stage3_plots
uv run --locked pytest -q
```

Read the [Stage 3 report](docs/stage3-uq-bo-in718.md) ([IN718 protocol](docs/stage3-in718-protocol.md), [PDF figure](docs/v2_stage3_uq_bo.pdf)) or open **UQ & BO (v2)** in the Streamlit app.
