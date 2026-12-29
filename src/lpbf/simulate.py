"""Compare individual V4 models with a common set of laser and material inputs."""

import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path

from .flow.materials import ALLOYS
from .ray_study import save
from .resolution import LEVELS, checked_flow
from .simulation import MODELS, Scan, run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("power", type=float, help="Laser power (W)")
    parser.add_argument("speed", type=float, help="Scan speed (m/s)")
    parser.add_argument("beam", type=float, help="D4σ diameter (µm)")
    parser.add_argument("--alloy", choices=ALLOYS, default="IN718")
    parser.add_argument("--settings", type=Path, help="JSON overrides for this model")
    parser.add_argument("--output", type=Path, help="Also save the JSON record here")
    parser.add_argument(
        "--check-resolution",
        action="store_true",
        help="Run four flow controls at 5, 4 and 3.5 µm (requires 4 µm, 0.1 µs settings)",
    )
    args = parser.parse_args(argv)
    if args.check_resolution and args.model != "flow":
        parser.error("--check-resolution requires the flow model")
    try:
        scan = Scan(args.power, args.speed, args.beam, args.alloy)
        values = json.loads(args.settings.read_text()) if args.settings else {}
        if args.check_resolution:
            h, step = LEVELS["base"]
            values = {"h_um": h, "step_us": step, **values}
        options = MODELS[args.model](**values)
        record = (
            checked_flow(scan, options) if args.check_resolution else run(scan, options)
        )
    except (ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))
    record.update(version=version("lpbf-thermal-simulator"))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        save(args.output, record)
    print(json.dumps(record, indent=2, allow_nan=False))
    return 0 if record["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
