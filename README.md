# LPBF thermal simulator

[![Checks](https://github.com/16jayendrasingh-star/lpbf-thermal-simulator/actions/workflows/check.yml/badge.svg?branch=main)](https://github.com/16jayendrasingh-star/lpbf-thermal-simulator/actions/workflows/check.yml)
[![Release](https://img.shields.io/github/v/release/16jayendrasingh-star/lpbf-thermal-simulator)](https://github.com/16jayendrasingh-star/lpbf-thermal-simulator/releases/latest)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB)](pyproject.toml)
[![MIT License](https://img.shields.io/badge/License-MIT-287764)](LICENSE)

Simulate a moving laser track in **IN625, IN718 or Ti-6Al-4V**. Compare melt-pool depth and width against published measurements, inspect thermal histories, and test how much the answer changes with mesh spacing and time step.

[Run locally](#run-locally) · [Benchmark results](#benchmark-results) · [Research brief (PDF)](docs/v4.pdf) · [Reproduce the studies](REPRODUCING.md) · [Model limitations](docs/model-card.md)

![Thermal lab showing IN625 laser settings, predicted melt-pool dimensions, a temperature warning, surface heating and a transverse section](docs/dashboard.png)

*The Streamlit dashboard opens on the IN625 reference case. Use the time slider to follow the laser across the plate. The other views include process maps, uncertainty analysis, constrained optimization and recorded 3D flow experiments.*

## Run locally

Install [uv](https://docs.astral.sh/uv/) and use Python 3.12. The examples run on a CPU with bundled study results. No GPU or raw workbooks are required.

```sh
git clone https://github.com/16jayendrasingh-star/lpbf-thermal-simulator.git
cd lpbf-thermal-simulator
uv sync --locked
uv run --locked streamlit run app/main.py --server.address 127.0.0.1
```

Open the address printed by Streamlit. For a single calculation, run this command from the repository root in another terminal.

```sh
uv run --locked lpbf-simulate balanced 285 0.96 67 --alloy IN718 --output results/example.json
```

The arguments after the model are laser power in watts, scan speed in m/s and D4σ beam diameter in µm. The output includes predicted dimensions, settings, status and warnings. The CLI accepts alloy names `IN625`, `IN718` and `Ti64`.

| Mode | Use it for | Main limitation |
|---|---|---|
| `balanced` | Fast geometry estimates from a reduced heat-source model | No transient surface motion |
| `thermal` | Transient 3D enthalpy conduction and the V2 control | Fixed absorption and no liquid transport |
| `flow` | Experimental liquid motion, evaporation and reflected rays | High computational cost and sensitivity to discretization |

## Benchmark results

Mean absolute error in µm on settings completed by both models. Lower is better. Each setting has equal weight.

| Material | Shared settings | Dimension | V2 thermal | V4 balanced |
|---|---:|---|---:|---:|
| IN718 | 6 | Depth | 79.93 | **8.25** |
| IN718 | 6 | Width | 12.91 | **7.60** |
| IN625 | 34 | Depth | 11.19 | **4.02** |
| IN625 | 34 | Width | **10.58** | 12.89 |
| Ti-6Al-4V powder | 7 | Depth | **16.10** | 47.31 |
| Ti-6Al-4V powder | 7 | Width | **7.22** | 17.12 |

V2 exceeded its surface potential table on one of seven IN718 settings and failed on nine of sixteen titanium powder settings. V4 balanced completed both cohorts. See the [matched comparison](docs/v4-reliability.md), [per-setting nickel-alloy results](docs/v4-reliability-geometry.csv) and [titanium summary](docs/flow-titanium.json).

**The 3D flow solver is experimental.** On seven IN718 settings, depth passed all three local refinement checks at every setting. Full projected width passed all three at only one. Measuring width below the original plate surface reduced mesh sensitivity, but the mean absolute width error was still 30.27 µm at 4 µm spacing and a 0.1 µs time ceiling. See the [resolution study](docs/flow-stability.md) for both measurements and the optional four-run CLI check.

These retrospective results support research and education. They cannot certify machine settings, part quality or defect rates.

## Explore the evidence

- [Reproduce the studies](REPRODUCING.md) from the original IN625 baseline through V4.
- [Review model assumptions](docs/v4-physics.md) and [data acquisition instructions](data/README.md).
- [Download V4.0.0](https://github.com/16jayendrasingh-star/lpbf-thermal-simulator/releases/tag/v4.0.0) for the source archive, wheel, research brief and checksums.

## Contribute and cite

See [CONTRIBUTING.md](CONTRIBUTING.md) for development and testing, [SECURITY.md](SECURITY.md) for confidential reporting and [CITATION.cff](CITATION.cff) for software citation metadata. Cite the relevant experimental datasets separately.

Original code and documentation are available under the [MIT License](LICENSE). Third-party data, publications and dependencies retain their [own terms](docs/notices.md).
