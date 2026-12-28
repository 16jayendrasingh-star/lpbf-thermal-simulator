#!/usr/bin/env bash
# Build and exercise the distribution with no editable checkout or dev packages.
set -euo pipefail
mkdir -p dist
work=$(mktemp -d "$PWD/dist/wheel-check.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
uv build --wheel --out-dir "$work"
UV_PROJECT_ENVIRONMENT="$work/venv" uv sync --locked --no-dev --no-install-project
uv pip install --no-deps --python "$work/venv/bin/python" "$work"/*.whl
uv pip check --python "$work/venv/bin/python"
(
    cd "$work"
    venv/bin/python -I - <<'PY'
from importlib.metadata import version
from lpbf.meltflow import simulate

row, _ = simulate(40, 1.2, 100, h_um=10, step_us=0.1, margin_um=200,
                  geometric=True, constrained=True, moving=True)
assert abs(row["thermal_residual"]) < 1e-10
assert abs(row["coupling"] - 0.3) < 1e-10
print("Installed wheel passed", version("lpbf-thermal-simulator"))
PY
)
cp "$work"/*.whl dist/
