# Data acquisition and terms

No third-party raw datasets or micrographs are committed to this repository. `data/raw/` is excluded by `.gitignore`.

## 1. NIST mds2-2923 — supplemental single-track measurements (Weaver et al., 2023)

- **DOI:** https://doi.org/10.18434/mds2-2923
- **Metadata & terms:** https://data.nist.gov/od/id/mds2-2923 · https://www.nist.gov/open/license
- **README:** https://data.nist.gov/od/ds/mds2-2923/2923_README.txt
- **File:** `Master_TrackList_Measurements.xlsx`
- **Direct URL:** https://data.nist.gov/od/ds/mds2-2923/Master_TrackList_Measurements.xlsx
- **Expected SHA-256:** `6cd32669f5c84cdb9e90890ba40ddc5548c85b0dbb95cf038f2f6fc69da67a52`
- **Acquisition:** running `uv run --locked python -m lpbf.supplement` downloads the workbook to `data/raw/Master_TrackList_Measurements.xlsx` (requires network access on first use), verifies the SHA-256 digest and checks that the 31 selected rows match `configs/spot-sizes.json`, then writes the extracted numerical summary to `docs/supplement.json`.
- **Fallback:** download the workbook manually from the DOI landing page, verify the SHA-256 above, place it at `data/raw/Master_TrackList_Measurements.xlsx`, and re-run `uv run --locked python -m lpbf.supplement` offline.

## 2. NIST AMB2018-02 — AMMT single-track baseline (Lane et al. & Levine et al.)

- **Primary publication (Lane et al.):** https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=927485
  - Used for corrected AMMT powers, 170 µm D4σ spot size, exposure/camera settings (Table 2), and published melt-pool means and expanded uncertainties (Tables 4–7).
- **Description page:** https://www.nist.gov/ambench/amb2018-02-description
- **Microscopy archive (Levine, Ricker & Weaver):** https://doi.org/10.18434/mds2-3830
  - Metadata: https://data.nist.gov/od/id/mds2-3830 · README: https://data.nist.gov/od/ds/mds2-3830/3830_README.txt
  - Terms: https://www.nist.gov/open/license
  - Only published summary numbers are encoded in `src/lpbf/protocol.py` and `docs/baseline.md`. No micrographs are bundled.

## 3. Thermophysical properties (IN625)

- **Special Metals Corporation, Inconel alloy 625 technical bulletin (Tables 1–3):** https://www.specialmetals.com/documents/technical-bulletins/inconel/inconel-alloy-625.pdf
  - Tabulated density, melting range, `k(T)` up to 982 °C, and `c_p(T)` up to 1093 °C encoded in `src/lpbf/material.py` and `configs/in625.json`.
- **NIST energy study (fusion enthalpy and nickel boiling proxy):** https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=929538
- **Lin et al. (liquid properties & surface evaporation/radiation sensitivity, Eqs. 16–17):** https://yan.cee.illinois.edu/files/2021/08/LinAM.pdf#page=15

See [docs/notices.md](../docs/notices.md) for consolidated attribution and project licensing status.
