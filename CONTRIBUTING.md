# Contributing

Bug reports, reproducible numerical checks, documentation improvements and model comparisons are welcome.

## Report an issue

Include the commit or release, operating system, Python version, command, input settings, expected result and observed output. For a numerical issue, include units, mesh spacing, time ceiling, solver status and warnings. Use a small example that others can run. Remove credentials, private paths and restricted data. Report security concerns [privately](SECURITY.md).

## Develop and test

Fork the repository, clone your fork and create a branch. From the source root with Python 3.12 and uv, run

```sh
uv sync --locked
uv run --locked ruff check
uv run --locked ruff format --check
uv run --locked pytest -q
```

The tests use bundled results. To verify the V4 study tables without running the full simulations, use

```sh
uv run --locked python -m lpbf.studies.benchmark
uv run --locked python -m lpbf.studies.stability
uv run --locked python -m lpbf.studies.plate --verify
uv run --locked python -m lpbf.studies.plate_time --verify
```

The study commands verify that stored records and tables agree. Inspect the reported failures separately. For packaging changes, also run `bash scripts/check_wheel.sh` on Linux.

## Submit a pull request

- Explain what changed, why, and which checks you ran. Include a regression test for a corrected calculation.
- Keep SI units internally and label units on inputs, plots and exports. Compare results using the same material, beam convention, physical section and settings.
- Preserve historical forecasts, failure records and controls. Document any new physics, calibration inputs and changed measurements. Separate numerical verification from experimental validation.
- Keep raw third-party files in the ignored `data/raw/` directory. Link to the original source and record applicable terms and checksums in the [data guide](data/README.md).
- Use [the reproduction guide](REPRODUCING.md) before regenerating results. Some commands replace tracked files and can take hours.
