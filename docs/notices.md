# Attribution and licensing notices

## Project code license

This repository's original code and documentation are licensed under the **MIT License** — see [LICENSE](../LICENSE). Third-party experimental data, publications, property tables, and Python dependencies retain their own terms listed below.

## Third-party experimental data and publications

These sources are cited and linked rather than redistributed in raw form (see [data/README.md](../data/README.md)):

- **Lane et al.** — NIST AMB2018-02 AMMT single-track parameters, microscopy summaries, uncertainties, and camera specifications: https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=927485
- **Levine, Ricker, and Weaver** — AM Bench 2018 optical microscopy dataset (`mds2-3830`), DOI: https://doi.org/10.18434/mds2-3830. Metadata references NIST open data terms: https://www.nist.gov/open/license
- **Weaver, Deisenroth, Mekhontsev, Heigel, and Lane (2023)** — Single-track microscopy and measurement workbook (`mds2-2923`), DOI: https://doi.org/10.18434/mds2-2923. Metadata references NIST open data terms: https://www.nist.gov/open/license. Raw `.xlsx` stays gitignored in `data/raw/`.
- **NIST AM-Bench 2018 data index & description:** https://www.nist.gov/ambench/amb2018-02-description and https://www.nist.gov/ambench/direct-am-bench-data-links-and-referencing-guidance
- **NIST energy study (IN625 latent heat & nickel boiling proxy):** https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=929538

## Third-party material properties and model references

- **Special Metals Corporation** — *INCONEL alloy 625* technical bulletin (nominal composition, density, solidus/liquidus, `k(T)`, `c_p(T)`): https://www.specialmetals.com/documents/technical-bulletins/inconel/inconel-alloy-625.pdf
- **Lin et al.** — High-temperature liquid property values and evaporative/radiative loss equations (Eqs. 16–17): https://yan.cee.illinois.edu/files/2021/08/LinAM.pdf#page=15
- **Mills, K. C. (2002) & Boivineau et al. (2006)** — Ti-6Al-4V thermophysical property correlations (`configs/ti64.json`, `src/lpbf/alloy.py`).
- **Akbari et al. (2022), *MeltpoolNet* (*Addit. Manuf.* 55, 102817)**, compiling **Cunningham et al. (2019, *Science* 363, 849–852)** and **Dilip et al. (2017, *Prog. Addit. Manuf.*)** — local gitignored evaluation CSVs only (no upstream license file; raw files are not redistributed).
- **Weaver, Williams, Ricker, Deisenroth, Mekhontsev, Young, Lane & Levine (2022)** — NIST AMB2022-03 optical microscopy dataset (`mds2-2718`), DOI: https://doi.org/10.18434/mds2-2718 (NIST open data terms). IN718 datasheet knots from Mills (2002) and VDM/Special Metals.

## Software dependencies

Python runtime and development dependencies are declared in [pyproject.toml](../pyproject.toml) and pinned in [uv.lock](../uv.lock) (including NumPy, SciPy, Matplotlib, Numba, Pandas, Plotly, Streamlit, openpyxl, pytest, and Ruff). Each retains its respective upstream license.

## V3 data and methods

Deisenroth et al., [Dynamic Laser Coupling of Scanned Single Tracks on Bare IN718 with Varying Beam Diameter, Scan Speed, and Power](https://doi.org/10.18434/mds2-3842), [NIST terms](https://www.nist.gov/open/license). Only derived numerical summaries are bundled. [Lin et al., Table 2 and equations 16–18](https://yan.cee.illinois.edu/files/2021/08/LinAM.pdf#page=15) supply IN625 proxy parameters for the reduced study. No third-party solver code or experimental images are included.
