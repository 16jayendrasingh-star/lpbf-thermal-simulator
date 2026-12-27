# LPBF thermal simulator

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
