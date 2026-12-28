# V3.0.0 · Research software release

Use the source archive for the Streamlit dashboard, stored evidence, studies and tests. The wheel provides the Python package and the IN718 material file. The research scripts use repository-relative paths and must run from the source root. Python 3.12 is required.

## Findings

V3 adds a reduced IN718 transverse model alongside the V2 three-dimensional controls. The original V3 optical model remains the default. Finite-slope forces, bounded motion and moving columns remain experiments. The dashboard now shows the [moving-grid comparison](moving.md) and [per-setting depth estimates](depth.csv) under **Melt flow (v3) → Moving grid**.

| Fusion-depth estimate | Mean absolute error |
|---|---:|
| Moving-grid solver | 108.19 µm |
| Mean of the other six settings | 41.55 µm |
| Energy per swept area, fitted on the other six settings | 11.85 µm |

The seven settings come from [NIST microscopy](https://doi.org/10.18434/mds2-2718). Each setting has equal weight and all six sections for that setting are held together. For each held-out setting, calculate x = P/(vD) in J/mm² using W, m/s and µm. Fit a zero-intercept line to the other six means, with slope Σ(x × depth)/Σ(x²). Apply the slope to the omitted input. At the smallest beam the estimate still misses by 35.17 µm. This diagnostic was chosen after inspecting the data. Its error cannot be attributed to a physics improvement or independent replication.

The [optical study](v3.md) and [curvature experiments](curvature.md) use different beam sizes from the microscopy study. Optical agreement cannot verify cavity geometry. Independent time-resolved cavity data remain unavailable. Nonmonotonic refinement, proxy high-temperature properties, neglected mass removal and poor fusion-depth accuracy preclude quantitative process recommendations. See the [model card](model-card.md) and [source notices](notices.md).

## Local verification

These commands need no raw datasets. The wheel check creates a temporary environment, verifies dependencies, and runs the installed solver outside the source path.

```sh
uv sync --locked
uv run --locked ruff check
uv run --locked ruff format --check
uv run --locked pytest -q
uv run --locked python -m lpbf configs/in625.json
bash scripts/check_wheel.sh
uv run --locked streamlit run app/main.py
```

## Regenerate the V3 numerical comparisons

Run in order. The optical inputs are downloaded and digest-checked if absent. The microscopy stage reuses the frozen V2 condition means. The curvature study records the baseline and solver hashes. Keep the generated files together. The release test checks all 60 simulations, the depth table and those hashes.

```sh
uv run --locked python -m lpbf.v3
uv run --locked python -m lpbf.v3_view
uv run --locked python -m lpbf.curvature
uv run --locked python -m lpbf.curvature_view
uv run --locked python -m lpbf.moving_study
uv run --locked python -m lpbf.geometry > docs/sections.json
uv run --locked python -m lpbf.depth
uv run --locked python scripts/moving_plot.py
uv run --locked pytest tests/test_release.py
```

This release also corrects frame timestamps, packages the material configuration, declares the spreadsheet dependency at runtime, rejects malformed cavity CSVs before simulation, and checks volume and finite energy residuals. The previous V3 research brief describes the original alpha experiment.
