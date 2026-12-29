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
    # Exercise the installed public command from outside the source tree.
    venv/bin/lpbf-simulate balanced 195 0.8 322.22 --alloy IN625 > balanced.json
    venv/bin/lpbf-simulate thermal 180 1.2 90 > thermal.json
    venv/bin/lpbf-simulate balanced 200 0.8 95 --alloy Ti64 > titanium.json
    echo '{"span_um":20,"cool_us":0,"pad_um":0,"joint_source":true}' > short.json
    venv/bin/lpbf-simulate flow 140 2 67 --settings short.json --check-resolution > checked.json
    venv/bin/python -I - <<'PY'
import json
from pathlib import Path
from importlib.metadata import version
from lpbf.flow.materials import configuration
from lpbf.simulation import FlowSettings, Scan, run
from lpbf.meltflow import simulate
from lpbf.track3d import solve
from lpbf.sharp import simulate as confined

row, _ = simulate(40, 1.2, 100, h_um=10, step_us=0.1, margin_um=200,
                  geometric=True, constrained=True, moving=True)
assert abs(row["thermal_residual"]) < 1e-10
assert abs(row["coupling"] - 0.3) < 1e-10
track = solve(180, 1.2, 90, h_um=15, span_um=8, cool_us=0)
assert abs(track["thermal_residual"]) < 1e-10
assert abs(track["mass_residual"]) < 1e-10
sharp = confined(180, 1.2, 90, h_um=15, span_um=8, cool_us=0)
assert abs(sharp["optical_residual"]) < 1e-10
assert abs(sharp["thermal_residual"]) < 1e-10
for name in ("balanced", "thermal", "titanium"):
    record = json.loads(Path(name + ".json").read_text())
    assert record["status"] == "ok" and record["depth_um"] > 0
    assert record["version"] == version("lpbf-thermal-simulator")
checked = json.loads(Path("checked.json").read_text())
assert checked["numerical_convergence"] == "local_checks_passed"
assert len(checked["resolution_runs"]) == 3
assert len(checked["resolution_checks"]) == 4
assert len(checked["substrate_checks"]) == 2
assert all(check["passed"] for check in checked["resolution_checks"])
opts = FlowSettings(**configuration("flow.json"), span_um=40, cool_us=0)
result = run(Scan(285, 0.96, 67), opts)
assert result["status"] == "ok", result
assert abs(result["diagnostics"]["thermal_residual"]) < 1e-8
print("Installed wheel passed", version("lpbf-thermal-simulator"))
PY
)
cp "$work"/*.whl dist/
