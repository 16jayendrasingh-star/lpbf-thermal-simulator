# IN625 Printability Map, Regime Boundaries & Solidification G–R (v2 · Stage 1)

Stage 1 extends the `v1.0.0` simulator with exact constant-property analytical benchmarks (**Rosenthal 1946**, **Eagar–Tsai 1983**), sourced **lack-of-fusion / keyhole / balling** screening boundaries overlaid on a **121-cell 3D FVM printability map**, a **34-track NIST IN625 keyhole collapse test**, and a trailing-solidus **`G–R` solidification map**. All `v1.0.0` solver files and saved JSON baselines remain untouched.

![IN625 Printability, Keyhole Collapse, Analytical Benchmark and Solidification Map](v2_printability_in625.png)

[Vector PDF](v2_printability_in625.pdf) · [Analytical Residual](v2_analytical_verify.png) · [Stage 1 Data JSON](v2_printability_in625.json)

## 1. Sourced Equations & Convention Reconciliation

All calculations run in SI units internally. Screening boundaries are **physics-based indicators overlaid on conduction solutions** — not defect-free guarantees or keyhole-depth predictions.

| Criterion | Formula | Source & Applicability |
|---|---|---|
| Normalized enthalpy (keyhole onset) | $\Delta H / h_s = \dfrac{A P}{h_s \sqrt{\pi \alpha v \sigma^3}}$, with $\sigma = D_{4\sigma}/4$ and $h_s = \rho c_p (T_s - T_0)$ | King et al. (2014), *J. Mater. Process. Technol.* 214, 2915–2925. Threshold $\approx 30$ was reported for **316L SS**; applied here to IN625 with zero refitting. |
| Alternative beam-radius form | $\Delta H / h_s = \dfrac{A P}{\pi h_s \sqrt{\alpha v w_0^3}}$, with $w_0 = D_{4\sigma}/2$ | Exact conversion factor: $\sqrt{\pi}\cdot 2^{3/2} \approx 5.013$, so $\Delta H/h_s = 30$ (King $\sigma$) maps to **5.98** (Hann $w_0$). |
| Thermal Peclet number | $\mathrm{Pe} = \dfrac{v r}{2\alpha}$ | Rubenchik, King & Wu (2018), *J. Mater. Process. Technol.* 257, 234–243. |
| Lack of fusion (geometric overlap) | $\left(\dfrac{H}{W}\right)^2 + \left(\dfrac{L}{D}\right)^2 \le 1$ | Tang, Pistorius & Beuth (2017), *Addit. Manuf.* 14, 39–48. Evaluated for two explicit build scenarios: **90 / 30 µm** (solid) and **110 / 40 µm** (dashed). |
| Capillary balling | $L_{\mathrm{mp}} / W > \pi \approx 3.14$ (secondary marker: $2.3$) | Classical Plateau–Rayleigh free-cylinder limit; substrate wetting modifies the true threshold (Gusarov & Yadroitsev, 2010; Yadroitsev et al., 2010). |
| Aspect-ratio transition | $D / W \ge 0.5$ | Conventional conduction-to-transition-mode cross-section marker. |
| Solidification $(G, R)$ | $G = \|\nabla T\|$, $R = v \dfrac{\partial T/\partial x}{\|\nabla T\|}$, cooling $= G R$, morphology $= G/R$ | Trailing solidus surface in the `+x` scan frame. Conduction-only estimate; melt convection alters both $G$ and $R$. No unverified IN625 Hunt CET coefficients are plotted. |

## 2. Analytical Verification (Rosenthal & Eagar–Tsai vs. 3D FVM)

On AMMT B ($179.2\text{ W}$, $0.8\text{ m/s}$, $D_{4\sigma}=170\text{ µm}$, $A=0.30$), the constant-property 3D FVM solver ($10\text{ µm}$, $1\text{ µs}$) matches the exact finite-pass **Eagar–Tsai (1983)** integral to **6.09 K RMS** (16.07 K max across the steep front, an antisymmetric advection phase lag). The steady Eagar–Tsai integral matches `lpbf.study.reference` to $4.55 \times 10^{-13}\text{ K}$ at matched finite time and converges toward **Rosenthal (1946)** in the narrow-beam far field.

| Model (AMMT B, $A = 0.30$) | Width (µm) | Depth (µm) | Length (µm) | Peak (K) | Energy residual |
|---|---:|---:|---:|---:|---:|
| Eagar–Tsai steady (constant prop.) | 145.97 | 34.17 | 307.91 | 4794 | — |
| 3D FVM constant prop. (10 µm) | 138.62 | 34.42 | — | 3945 | $+6.84 \times 10^{-15}$ |
| 3D FVM enthalpy ($k(T), c_p(T), L$) | 133.95 | 32.20 | — | 3417 | $-1.29 \times 10^{-16}$ |
| Measured AMMT B ($k=2$ $U$) | $123 \pm 6.30$ | $36 \pm 3.97$ | 359 | — | — |

## 3. Dense 121-Cell IN625 Printability Map

Sweeping $P \in [60, 360]\text{ W}$ and $v \in [0.2, 2.0]\text{ m/s}$ ($11 \times 11 = 121$ cells, $D_{4\sigma}=170\text{ µm}$, $A=0.30$, `resolved.py` insulated surface-reconstructed enthalpy FVM, $10\text{ µm}$ core, $0.5\text{ µs}$ step, $450\text{ µm}$ margin) completed in **40.7 s** on CPU:

- **121 / 121 converged**, `0` failures, `0` boundary-heating warnings, **max $|\text{energy residual}| = 5.55 \times 10^{-16}$**.
- Regime counts at $H = 90\text{ µm}$, $L = 30\text{ µm}$: **15** conduction window, **65** lack of fusion, **31** balling risk ($L/W > \pi$), **3** keyhole risk ($\Delta H / h_s \ge 30$ or $D/W \ge 0.5$), **7** no melt.
- **85 / 121** cells exceed the 3186.15 K nickel boiling proxy (never clamped); **3** lowest-power, fastest `no_melt` cells — `(60 W, 1.4 m/s)`, `(60 W, 1.7 m/s)`, and `(60 W, 2.0 m/s)` — never reached solidus (`W = 0.0`, `D = 0.0`, `peak_face_K = 1549.3 / 1464.1 / 1398.7 K < 1563.15 K`, `length_um = null`).

## 4. Zero-Tuning Keyhole Collapse Test (34 NIST IN625 Tracks)

Plotting all **31 NIST `mds2-2923`** tracks plus **3 NIST `AMB2018-02` AMMT** tracks against King et al.'s normalized enthalpy ($\sigma = D_{4\sigma}/4$, $h_s = \rho c_p (T_s - T_0) = 6.30\text{ GJ/m}^3$, $A = 0.30$):

- **31 tracks with measured $D/W < 0.5$** (all $\Delta H/h_s \le 17.0$): conduction FVM depth MAE is **6.25 µm**.
- **3 tracks with measured $D/W \ge 0.5$**: depth MAE jumps to **62.24 µm**:
  - `row42` (EOS M270, $D_{4\sigma}=122.2\text{ µm}$): $\Delta H/h_s = 16.97$, measured $D/W = 0.592$, depth error $-31.7\text{ µm}$.
  - `row9` (AMMT, $D_{4\sigma}=80\text{ µm}$): $\Delta H/h_s = 32.05$ (**right above King's 316L threshold $\approx 30$!**), measured $D/W = 0.657$, depth error $-48.5\text{ µm}$.
  - `row8` (AMMT, $D_{4\sigma}=50\text{ µm}$): $\Delta H/h_s = 64.86$, measured $D/W = 1.462$, depth error $-106.6\text{ µm}$.

This does not validate keyhole-depth prediction — it quantitatively shows **where conduction modeling holds and where vapor-cavity physics takes over**.

## 5. Solidification Map $(G, R)$ — Conduction Estimate

Extracted from trailing solidus crossings in the 3D shutoff fields of `lpbf.research.evaluate` ($10\text{ µm}$, $1\text{ µs}$, $A=0.30$):

| Case | Samples | $G$ range (K/m) | $R$ range (m/s) | $G\cdot R$ cooling range (K/s) |
|---|---:|---|---|---|
| AMMT A ($137.9\text{ W}$, $0.4\text{ m/s}$) | 23 | $8.23 \times 10^6$ – $3.23 \times 10^7$ | $0.011$ – $0.189$ | $3.66 \times 10^5$ – $2.06 \times 10^6$ |
| AMMT B ($179.2\text{ W}$, $0.8\text{ m/s}$) | 17 | $1.03 \times 10^7$ – $2.96 \times 10^7$ | $0.033$ – $0.212$ | $9.66 \times 10^5$ – $4.07 \times 10^6$ |
| AMMT C ($179.2\text{ W}$, $1.2\text{ m/s}$) | 10 | $1.34 \times 10^7$ – $3.14 \times 10^7$ | $0.158$ – $0.258$ | $2.99 \times 10^6$ – $5.93 \times 10^6$ |

**Caveat:** $G$ and $R$ inherit conduction-only biases (omitted Marangoni flow, evaporation, and coarse $10\text{ µm}$ cell spacing). Treat Panel (d) as a relative trend comparing scan speeds, not a microstructure prediction.

## Reproduce

```sh
uv run --locked python -m lpbf.printability
uv run --locked python -m lpbf.printability_plots
uv run --locked pytest -q
```

Open **Printability (v2)** in the Streamlit app to vary hatch spacing $H$, layer thickness $L$, and keyhole enthalpy convention interactively.
