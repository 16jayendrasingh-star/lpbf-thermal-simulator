"""Extract the frozen supplemental settings from the versioned public workbook."""

import json
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

from openpyxl import load_workbook

URL = "https://data.nist.gov/od/ds/mds2-2923/Master_TrackList_Measurements.xlsx"
DIGEST = "6cd32669f5c84cdb9e90890ba40ddc5548c85b0dbb95cf038f2f6fc69da67a52"


def extract(path):
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        with urlopen(URL, timeout=60) as response:
            content = response.read()
        if sha256(content).hexdigest() != DIGEST:
            raise ValueError("NIST workbook version changed")
        path.write_bytes(content)
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Expected original NIST workbook")
    workbook = load_workbook(path, read_only=True, data_only=True)
    records = {}
    for i, r in enumerate(workbook["Summary"].values, 1):
        if r[0] != "IN625" or r[3:5] != (195, 800):
            continue
        if r[1] == "AMMT" or (r[1] == "EOS M270" and r[2] >= 120):
            records[str(i)] = {
                "machine": r[1],
                "diameter_um": r[2],
                "n": r[5],
                "width_um": r[9],
                "width_U_um": r[13],
                "depth_um": r[14],
                "depth_U_um": r[18],
            }
    workbook.close()
    if {k: r["diameter_um"] for k, r in records.items()} != json.loads(
        Path("configs/spot-sizes.json").read_text()
    ):
        raise ValueError("Settings differ from frozen protocol")
    return records


if __name__ == "__main__":
    rows = extract(Path("data/raw/Master_TrackList_Measurements.xlsx"))
    Path("docs/supplement.json").write_text(
        json.dumps(
            {"url": URL, "sha256": DIGEST, "rows": rows}, indent=2, allow_nan=False
        )
        + "\n"
    )
