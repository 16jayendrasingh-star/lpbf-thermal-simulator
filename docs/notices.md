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
- **Mills, K. C. (2002)** — *Recommended Values of Thermophysical Properties for Selected Commercial Alloys* (Woodhead Publishing), and **Boivineau, M. et al. (2006)** — *Thermophysical Properties of Solid and Liquid Ti-6Al-4V (TA6V) Alloy*, *Int. J. Thermophys.* 27, 507–529, DOI: https://doi.org/10.1007/s10765-005-0001-6 (`configs/ti64.json`, `src/lpbf/alloy.py`).
- **Akbari, P. et al. (2022), *MeltpoolNet* (*Addit. Manuf.* 55, 102817)**, DOI: https://doi.org/10.1016/j.addma.2022.102817, compiling **Cunningham, R. et al. (2019)**, *Keyhole threshold and morphology in laser melting revealed by ultrahigh-speed x-ray imaging* (*Science* 363, 849–852, DOI: https://doi.org/10.1126/science.aav4687) and **Dilip, J. J. S. et al. (2017)**, *Influence of processing parameters on the evolution of melt pool, porosity, and microstructures in Ti-6Al-4V alloy parts fabricated by selective laser melting* (*Prog. Addit. Manuf.* 2, 157–167, DOI: https://doi.org/10.1007/s40964-017-0030-2) — local gitignored evaluation CSVs only (no upstream license file; raw files are not redistributed).
- **Weaver, Williams, Ricker, Deisenroth, Mekhontsev, Young, Lane & Levine (2022)** — NIST AMB2022-03 optical microscopy dataset (`mds2-2718`), DOI: https://doi.org/10.18434/mds2-2718 (NIST open data terms). IN718 datasheet knots from Mills (2002) and VDM/Special Metals.

## V2 analytical, screening, UQ & optimization references

- **Rosenthal, D. (1946)** — *The Theory of Moving Sources of Heat and Its Application to Metal Treatments*, *Trans. ASME* 68, 849–866, DOI: https://doi.org/10.1115/1.4018624.
- **Eagar, T. W. & Tsai, N.-S. (1983)** — *Temperature Fields Produced by Traveling Distributed Heat Sources*, *Welding Journal* 62(12), 346–355 (no Crossref DOI; Semantic Scholar Corpus ID 111388870).
- **King, W. E. et al. (2014)** — *Observation of keyhole-mode laser melting in laser powder-bed fusion additive manufacturing*, *J. Mater. Process. Technol.* 214, 2915–2925, DOI: https://doi.org/10.1016/j.jmatprotec.2014.06.005.
- **Tang, M., Pistorius, P. C. & Beuth, J. L. (2017)** — *Prediction of lack-of-fusion porosity for powder bed fusion*, *Addit. Manuf.* 14, 39–48, DOI: https://doi.org/10.1016/j.addma.2016.12.001.
- **Rubenchik, A. M., King, W. E. & Wu, S. S. (2018)** — *Scaling laws for the additive manufacturing*, *J. Mater. Process. Technol.* 257, 234–243, DOI: https://doi.org/10.1016/j.jmatprotec.2018.02.034.
- **Yadroitsev, I., Gusarov, A., Yadroitsava, I. & Smurov, I. (2010)** — *Single Track Formation in Selective Laser Melting of Metal Powders*, *J. Mater. Process. Technol.* 210(12), 1624–1631, DOI: https://doi.org/10.1016/j.jmatprotec.2010.05.010.
- **Kobryn, P. A. & Semiatin, S. L. (2003)** — *Microstructure and texture evolution during solidification processing of Ti–6Al–4V*, *J. Mater. Process. Technol.* 135, 330–339, DOI: https://doi.org/10.1016/S0924-0136(02)00865-8.
- **Jansen, M. J. W. (1999)** — *Analysis of variance designs for model output*, *Comput. Phys. Commun.* 117(1–2), 35–43, DOI: https://doi.org/10.1016/S0010-4655(98)00154-4.
- **Saltelli, A. et al. (2010)** — *Variance based sensitivity analysis of model output. Design and estimator for the total sensitivity index*, *Comput. Phys. Commun.* 181(2), 259–270, DOI: https://doi.org/10.1016/j.cpc.2009.09.018.
- **Gardner, J. R., Kusner, M. J., Xu, Z., Weinberger, K. Q. & Cunningham, J. P. (2014)** — *Bayesian Optimization with Inequality Constraints*, *Proc. 31st ICML*, PMLR 32, 937–945, https://proceedings.mlr.press/v32/gardner14.html.

## Software dependencies

Python runtime and development dependencies are declared in [pyproject.toml](../pyproject.toml) and pinned in [uv.lock](../uv.lock) (including NumPy, SciPy, Matplotlib, Numba, Pandas, Plotly, Streamlit, openpyxl, pytest, and Ruff). Each retains its respective upstream license.

## V3 data and methods

Deisenroth et al., [Dynamic Laser Coupling of Scanned Single Tracks on Bare IN718 with Varying Beam Diameter, Scan Speed, and Power](https://doi.org/10.18434/mds2-3842), [NIST terms](https://www.nist.gov/open/license). Only derived numerical summaries are bundled. [Lin et al., Table 2 and equations 16–18](https://yan.cee.illinois.edu/files/2021/08/LinAM.pdf#page=15) supply IN625 proxy parameters for the reduced study. No third-party solver code or experimental images are included.

## V4 sources

- NIST [AMB2024-06 and 07 challenge descriptions, Table 5](https://www.nist.gov/system/files/documents/2025/12/18/AMB2024-06%20and%2007%20challenge%20descriptions_v3.pdf#page=7) and [calibration dataset](https://doi.org/10.18434/mds2-3707). The paired table uses the published hand measurement means for the additional campaign. No raw micrographs are bundled.
- [Effect of Laser Beam Profile on Thermal Transfer, Fluid Flow and Solidification Parameters during Laser-Based Directed Energy Deposition of Inconel 718, Table 2](https://doi.org/10.3390/ma16124221). V4 blends selected modelling parameters with the existing low-temperature table as documented in the [V4 report](v4.md).

The [additional IN718 evaluation](confined.md) uses the six IN718 summary rows from [Weaver et al., NIST mds2-2923](https://doi.org/10.18434/mds2-2923). Condition means, uncertainties, inputs and derived errors are tabulated for comparison. No raw workbook or micrographs are distributed.

The [multi-track comparison](v4-4103-protocol.md) uses derived results from [NIST mds2-4103](https://doi.org/10.18434/mds2-4103). The [EOS study](v4-eos-protocol.md) cites [Metals 15, 107](https://doi.org/10.3390/met15020107). The [external IN718 check](v4-external-protocol.md) uses the same external MeltpoolNet regression file as the titanium study. Raw images and third-party workbooks and CSVs remain outside the distribution.
