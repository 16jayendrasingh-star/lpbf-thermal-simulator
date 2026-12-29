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

## 4. MeltpoolNet — Ti-6Al-4V Stage 2 sources (Akbari et al., 2022)

- **Repository / citation:** https://github.com/BaratiLab/MeltpoolNet · Akbari et al. (2022), *Additive Manufacturing* 55, 102817 (`doi:10.1016/j.addma.2022.102817`).
- **License note:** the upstream GitHub repository has no explicit LICENSE file, so both CSVs remain gitignored in `data/raw/` and are **never redistributed**. `docs/v2_ti64_stage2.json` stores only digests, simulation outputs, and aggregate validation metrics.
- **Files, direct URLs & pinned SHA-256 digests:**
  - `data/raw/meltpoolnet_regression.csv` — https://raw.githubusercontent.com/BaratiLab/MeltpoolNet/main/Data/meltpoolnet_regression.csv · `sha256 = 197b111bcb3c531d38c8dd7ea0d4e1f78c8b6b03e0fd900a5505c2b18414a4f6` (includes Cunningham et al. 2019 *Science* `paper ID = '34'` and Dilip et al. 2017 `paper ID = '2'`).
  - `data/raw/meltpoolnet_classification.csv` — https://raw.githubusercontent.com/BaratiLab/MeltpoolNet/main/Data/meltpoolnet_classification.csv · `sha256 = 5c2a2a719af790acd5f948f7f17c22c806b41f48283ca31e7cdf439c63a2bf80`.

## 5. NIST AMB2022-03 — bare-plate IN718 (Stage 3a)

- **DOI:** https://doi.org/10.18434/mds2-2718 · Terms: NIST open data (`2718_README.txt`).
- **Direct URL:** https://data.nist.gov/od/ds/ark:/88434/mds2-2718/AMB2022-718-SH1-MeltPool_Cross-Section_Measurement_Results.xlsx
- **File (gitignored locally):** `data/raw/AMB2022-718-SH1-MeltPool_Cross-Section_Measurement_Results.xlsx` (`sha256 = 2cfaac96aaca3dabb77b7029f842cdcc7e75c5a2cf3577d0734823246364a931`, verified against `.sha256` sidecar). Evaluated under frozen protocol [docs/stage3-in718-protocol.md](../docs/stage3-in718-protocol.md).

## V3 optical data

[Deisenroth et al., NIST mds2-3842](https://doi.org/10.18434/mds2-3842) provides IN718 coupling traces. Run `uv run --locked python -m lpbf.v3` to acquire the summary CSV and ZIP into data/raw. File digests are in src/lpbf/v3.py and docs/v3.json. The loader reads ZIP members directly. Case 3.2 uses 3_2_3sv.txt for the third repeat to correct the duplicated 3_2_2sv.txt in the file manifest. See [the protocol](../docs/v3-protocol.md) for the test design.
