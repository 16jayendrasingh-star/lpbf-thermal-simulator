# LPBF thermal simulator 4.0.0

**Research software release · 29 December 2026**

V4 brings three simulation modes to one Python API and command line. Use **thermal** for the earlier transient conduction control, **balanced** for fast geometry estimates and **flow** to explore moving liquid, evaporation and reflected rays. V4 retains the earlier dashboard studies. The 3D flow model remains experimental.

## Matched results

Mean absolute error in µm, with one vote per setting. Lower values indicate closer agreement. The table uses only cases completed by both models.

| Material and setting count | Dimension | V2 thermal | V4 balanced |
|---|---|---:|---:|
| IN718 · 6 | Depth | 79.93 | 8.25 |
| IN718 · 6 | Width | 12.91 | 7.60 |
| IN625 · 34 | Depth | 11.19 | 4.02 |
| IN625 · 34 | Width | 10.58 | 12.89 |
| Ti-6Al-4V powder · 7 | Depth | 16.10 | 47.31 |
| Ti-6Al-4V powder · 7 | Width | 7.22 | 17.12 |

The seventh IN718 case exceeded the V2 surface potential table. V4 balanced completed all seven with depth and width errors of 10.81 and 6.92 µm. The powder results illustrate the limits of transfer. These comparisons use previously observed data.

## Numerical reliability

The optional four-run check compares 5, 4 and 3.5 µm grids and halves the time ceiling at 4 µm. Across seven IN718 settings, depth passed all three checks at every setting. Full projected width passed all three at only one. Below the original plate surface, width passed all 14 mesh comparisons and five of seven time comparisons. A further halving to 0.025 µs passed on the two flagged settings. The original failures remain in the evidence.

Below-surface width still has 30.27 µm mean absolute error at 4 µm and 0.1 µs. Numerical stability alone cannot establish physical accuracy. Use the simulator for research and education. It cannot certify machine settings, defect rates or part quality.

## Getting started

Use Python 3.12. Extract the source ZIP for the dashboard, studies and tests. The wheel provides the Python package and CLI. Run these commands from the extracted source root.

```sh
uv sync --locked
uv run --locked lpbf-simulate balanced 285 0.96 67
uv run --locked python -m lpbf.studies.benchmark
uv run --locked python -m lpbf.studies.stability
```

See the [resolution study](flow-stability.md), [matched comparison](v4-reliability.md), [model card](model-card.md) and [third-party notices](notices.md). The original software and documentation use the [MIT license](../LICENSE). Raw experimental inputs are excluded.

## Reproducibility and provenance

The release incorporates the V1/V2 corrections from commit `8e22b54`. Six study fingerprints include the project's own package version in the lockfile. The [compatibility table](../src/lpbf/study_keys.py) pairs each exact release fingerprint with the original verified record. The audited V2 records used the 3.0.0 lockfile. The V4 records used 4.0.0a1 at `6e7a9fd`. Dependency versions are identical. V4 also inherits updated titanium reference annotations from the audit. The flow calculation uses the unchanged piecewise properties. The two self-hashing V4 study scripts now call the compatibility helper. The original data, forecasts and solver outputs are preserved. Changes to fingerprinted inputs invalidate the corresponding mapping.

The bundled checks require no raw workbooks. Follow the [data guide](../data/README.md) for full experimental reruns. Rebuild the PDF with `uv run scripts/v4_report.py`.
