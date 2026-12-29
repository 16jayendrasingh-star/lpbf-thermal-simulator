# V4 reliability review · 29 December 2026

**Historical V4 control.** See [the subsequent stability study](flow-stability.md) for the shared-source and substrate results. A failed vapor update can now retry without contaminating the next step. The original comparison predictions were preserved. The 3D flow calculation still fails multiple sensitivity checks. The steady reduced model is the most reproducible starting example.

[Matched errors](v4-reliability-summary.csv) · [Per-setting geometry](v4-reliability-geometry.csv) · [Flow observations](v4-reliability-flow.csv) · [All numerical checks](v4-reliability-screens.csv) · [Physics and assumptions](v4-physics.md)

## What changed

Previously, gas subcycling could abort after the velocity had been updated and part of the vapor transported. The solver now proposes velocity and vapor on trial arrays, commits after gas transport succeeds and halves the time step on rejection. A failure-injection test checks every ledger field, the simulation clock, observer, metal, energy, velocity and vapor. The solver keeps its projection, balance, gas travel and step limits.

The 49 µm beam at a 0.1-cell gas travel limit previously stopped. It now completes after one rejected trial. Depth changes from 166.43 to 174.19 µm between 0.125 and 0.1 cells, exceeding the 3 µm tolerance. The extra 20 checks went from 9 passes, 10 failures and one unresolved comparison to 9 passes and 11 failures. Completing a run and resolving the physics are distinct outcomes.

Only 4 of the original 12 checks pass both before and after the repair. They use paired padding across each family. Both families needed 100 µm padding. Use the final paired runs, including for variants that had no alarm on their first attempt. Changes must be below 5 µm on both dimensions for mesh and adaptive comparisons, below 3 µm for the other checks. The 49 µm beam still changes by 10.27 µm in depth under mesh refinement and 13.48 µm on the first gas refinement. Keep the 3D results exploratory.

## V2 and V4 on the same observations

Values are mean absolute error in µm. Lower is better. V2 uses the archived [IN625 Stage 1 control](v2_printability_in625.json) and [IN718 Stage 3 conduction study](v2_stage3.json). V4 flow uses the original 10 µm spacing, 0.2 µs ceiling and 160 µm pass. The two flow columns isolate the software change. The reduced model is a separate V4 method, already present before this work.

| Shared settings | Dimension | V2 | V4 flow before | V4 flow after | V4 balanced |
|---|---|---:|---:|---:|---:|
| IN718 · 6 | Depth | 79.93 | 11.44 | 11.44 | 8.25 |
| IN718 · 6 | Width | 12.91 | 13.70 | 13.70 | 7.60 |
| IN625 · 34 | Depth | 11.19 | — | — | 4.02 |
| IN625 · 34 | Width | 10.58 | — | — | 12.89 |

V2 reported `Surface potential outside table` on the seventh IN718 case (49 µm beam). Including all seven V4 successes gives 18.46 µm depth and 12.33 µm width for flow, and 10.81 and 6.92 µm for balanced. The separate seven optical conditions give flow MAE of 8.47 percentage points. Six supplemental IN718 settings give flow depth and width errors of 20.73 and 7.00 µm. The single 2024 setting gives 18.57 and 9.38 µm. The additional cohorts are retrospective. No tuning was performed in this reliability pass.

Increasing quadrature order from 48 to 96 and wake stations from 161 to 321 changed either dimension by at most 0.027 µm across 41 nickel-alloy settings, below the 0.5 µm check. This measures integration and sampling sensitivity only. Balanced improved IN625 depth on 32 of 34 settings and width on just 8 of 34. The wider analytical input range allows the five previously excluded IN625 settings. No 3D flow scores are imputed for that cohort.

[Ti64 aggregate comparison](flow-titanium.json) stays separate. Across 56 shared Cunningham cases, depth MAE fell from 57.02 to 36.33 µm, with possible differences between depression and fusion measurements. On seven shared Dilip powder cases, depth MAE rose from 16.10 to 47.31 µm and width from 7.22 to 17.12 µm. Balanced completed 70/70 and 16/16 respectively. V2 completed 56/70 and 7/16. These observations do not establish general predictive superiority.

## Reproduce from a checkout

Run from the project root with Python 3.12 and uv. The first block uses the bundled data. It recomputes balanced predictions twice, checks study inputs, signatures, conservation and paired retries, then compares the generated tables with the saved CSVs. The optional second command also recomputes all seven V2 IN718 attempts, including the failure.

```sh
uv sync --locked
uv run --locked python -m lpbf.studies.benchmark
uv run --locked python -m lpbf.studies.benchmark --replay-v2
```

For the expensive 3D regeneration, use a fresh checkout to start without cached results. The following commands overwrite the current study outputs. They leave the frozen before records in place. Adjust worker count to available memory. Timing fields vary by host.

```sh
uv run --locked python -m lpbf.studies.flow compare --workers 4
uv run --locked python -m lpbf.studies.flow checks --workers 4
uv run --locked python -m lpbf.studies.flow refinement --workers 4
uv run --locked python -m lpbf.studies.benchmark
```

The default comparison verifies the saved scores. Use `--write` only to refresh derived tables after reviewing changes. The [before archive](flow-before/flow-compare.json) uses the earlier solver digest. To inspect or regenerate that solver in a separate disposable checkout of commit `6e7a9fd` with the matching alpha lockfile and Ti64 annotations, apply `git apply docs/flow-before/restore-retry.patch`, then `git apply docs/flow-before/restore.patch` and run the three flow commands with distinct `--output` paths. Current-source verification intentionally rejects historical solver digests outside the archive.

The optional `uv run --locked python -m lpbf.studies.titanium` requires the hash-checked external MeltpoolNet regression CSV described in [the data notes](../data/README.md). Only aggregates are distributed. For software checks, run `uv run --locked pytest -q`, `uv run --locked ruff check`, `uv run --locked ruff format --check` and `bash scripts/check_wheel.sh`. The wheel provides simulation commands. Reproducing the studies needs the source checkout with its docs and configs.
