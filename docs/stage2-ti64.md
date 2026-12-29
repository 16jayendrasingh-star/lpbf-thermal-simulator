# Ti-6Al-4V Printability Map & Preregistered Validation (v2 · Stage 2)

Stage 2 generalizes the nonuniform enthalpy FVM solver to arbitrary alloys ([alloy.py](../src/lpbf/alloy.py)), adds **Ti-6Al-4V** ([configs/ti64.json](../configs/ti64.json), Mills 2002 / Boivineau 2006), and evaluates a **preregistered frozen protocol** ([stage2-protocol.md](stage2-protocol.md), `A = 0.35` unfitted) written **before inspecting any Ti-6Al-4V outcome column**. All `v1.0.0` and Stage 1 files remain untouched.

![Ti-6Al-4V Printability Map and Preregistered Validation](v2_ti64_printability.png)

[Vector PDF](v2_ti64_printability.pdf) · [Cross-Alloy Collapse](v2_cross_alloy_collapse.png) · [Stage 2 Summary JSON](v2_ti64_stage2.json) · [Frozen Protocol](stage2-protocol.md)

## 1. Solver Verification & Grid Convergence

Before sweeping, the new Ti-6Al-4V enthalpy solver was checked across explicit CFL bounds ($\Delta t_{\max} = 1.03\text{ µs}$ at $7.5\text{ µm}$, $0.46\text{ µs}$ at $5.0\text{ µm}$) at $200\text{ W}$, $0.8\text{ m/s}$, $D_{4\sigma}=95\text{ µm}$, $A=0.35$:

| Mesh | Step | Runtime | Width (µm) | Depth (µm) | Length (µm) | Peak face (K) | Energy residual |
|---|---:|---:|---:|---:|---:|---:|---:|
| 7.5 µm | 0.40 µs | 1.73 s | 139.9 | 59.2 | 445.59 | 11 470 | $-2.22 \times 10^{-16}$ |
| 5.0 µm | 0.35 µs | 5.57 s | 139.7 | 59.2 | 445.98 | 11 444 | $0.00$ |

The extreme insulated peak temperature (far above $T_v = 3533\text{ K}$) reflects Ti-6Al-4V's low thermal conductivity and omitted vaporization latent heat, radiation, and melt flow. Every run flags `boiling_proxy` explicitly and never clamps $T$. Note also a modeling limitation in the piecewise Mills (2002) correlation: at the `1268 K` $\alpha \to \beta$ transus, $k(T)$ steps down from `21.17` to `19.62 W/(m·K)` and $c_p(T)$ steps down from `755.7` to `641.1 J/(kg·K)` (−15%), and the $\alpha \to \beta$ solid-state latent heat is omitted.

## 2. Primary Bare-Plate Validation — Cunningham et al. (2019), *Science*

Evaluated across all **70 bare-plate Ti-6Al-4V conditions** ($D_{4\sigma} = 95, 140\text{ µm}$; `paper ID = '34'` in `MeltpoolNet`, SHA-256 verified — note rows were ingested from `MeltpoolNet` rather than cross-checked directly against the *Science* supplementary table; labels comprise `40` `keyhole`, `5` `desirable`, `2` `LOF`, and `23` unlabeled):

- **Keyhole-onset classification (unfitted King et al. 316L threshold $\Delta H/h_s = 30.0$, $\sigma = D_{4\sigma}/4$, $T_{\text{mid}}$ properties $h_s = 5.00\text{ GJ/m}^3$):**
  - **$n = 45$ labeled (`keyhole` vs. `conduction`):** **ROC-AUC = `0.985`**, **Precision = `1.000`** (`TP = 36, TN = 5, FP = 0, FN = 4`), **Recall = `0.900`**, **F1 = `0.947`**, **Accuracy = `91.1%`**.
  - Notice `A = 0.35` and $\Delta H/h_s = 30$ were taken straight from prior literature — **zero fitting to Ti-6Al-4V**.
- **Depth comparison (explicit definition mismatch: X-ray *vapor-depression* depth vs. conduction *solidus* depth):**
  - **56 / 70** FVM solves completed (`max |residual| = 2.22e-16`); **14 / 70** high-power keyhole runs exceeded the `15 MJ/kg` insulated enthalpy table and are reported honestly as failures.
  - **$\Delta H / h_s < 30$ ($n = 29$):** depth MAE **`22.2 µm`**, bias **`+7.1 µm`** (on the 5 `conduction`-labeled tracks: MAE **`14.3 µm`**, bias **`−10.7 µm`**).
  - **$\Delta H / h_s \ge 30$ ($n = 27$):** depth MAE jumps to **`94.4 µm`**, bias **`−94.1 µm`** as the vapor cavity shoots to $>400\text{ µm}$ via recoil pressure and multiple reflections.

## 3. Secondary Powder-Bed Check & Negative Finding on Pooled Labels

![Cross-alloy normalized enthalpy collapse](v2_cross_alloy_collapse.png)

- **Dilip et al. (2017) (`paper ID = '2'`, $n = 16$, $30\text{ µm}$ beam, $30\text{ µm}$ powder layer):** **7 / 16** solves completed (**9** failed on the narrow `30 µm` beam: `8` `Surface potential outside table` and `1` `Enthalpy outside table`; recorded under `error_counts` in JSON). Across the **7 completed** tracks, width MAE = **`7.2 µm`** (bias `+5.6 µm`), depth MAE = **`16.1 µm`** (bias `+16.1 µm`), with measured $D/W$ in `0.11–0.33` and $\Delta H/h_s$ in `36.5–92.2`. Across **all 16 plotted** runs in `v2_cross_alloy_collapse.png`, $\Delta H/h_s$ extends to **`220.3`** and measured $D/W$ reaches **`0.91`** — still shifted far rightward of bare-plate IN625 and Cunningham Ti-6Al-4V, consistent with **beam-definition / powder-layer effective-property mismatches** (disclosed without tuning `A`). Reference temperatures differ across alloys on the collapse plot ($T_{\text{ref}}/T_s$: IN625 `0.661`, Ti-6Al-4V `0.579`, and IN718 `0.635` in Stage 3).
- **`MeltpoolNet` pooled Ti-6Al-4V SLM classification ($n = 209$, `0` SLM rows excluded; `19` EBM rows out of `228` total Ti-6Al-4V rows filtered out by the SLM protocol):** **KH ROC-AUC drops to `0.526`** (`TP=124, TN=15, FP=59, FN=11` at `T_mid` threshold `30.0`; `0.526` invariant to RT scaling), while inverted `LOF` ROC-AUC is **`0.714`** (`LOF` median `35.3` vs. `keyhole` `62.3` vs. `conduction/desirable` `72.9`). **Why?** `196 / 209` rows carry missing `paper ID = 0.0`, pooling heterogeneous machines, powder layers (20–100 µm), and inconsistent definitions of `"desirable"` across studies.
  - **Takeaway for additive manufacturing validation:** a single dimensionless threshold achieves **`0.985` ROC-AUC** inside a controlled bare-plate experiment (*Cunningham 2019*) yet collapses to near-chance **`0.526`** when pooled blindly across incompatible literature sources.

## 4. Dense 121-Cell Ti-6Al-4V Printability Map & `G–R` Solidification

Sweeping $P \in [60, 460]\text{ W} \times v \in [0.2, 2.0]\text{ m/s}$ ($D_{4\sigma} = 95\text{ µm}$, $A = 0.35$, `7.5 µm` core, `0.4 µs` step, `400 µm` margin) finished alongside all Cunningham/Dilip runs in **131.4 s** total on CPU:

- **102 / 121** converged (`max |residual| = 5.55 × 10⁻¹⁶`), **19 / 121** upper-left extreme-power cells hit `Enthalpy outside table` (displayed transparently in dark gray).
- Regimes at $H = 90\text{ µm}$, $L = 30\text{ µm}$: **`7`** conduction window, **`32`** LoF, **`5`** balling risk, **`58`** keyhole risk, **`19`** solver limit.
- Trailing-solidus **`G–R`** (`200 W`, `D_{4\sigma} = 95 µm`, `7.5 µm` cells; conduction-only estimates, no unverified CET polynomial plotted — cf. Kobryn & Semiatin 2003 qualitatively):

| Case | Samples | $G$ range (K/m) | $R$ range (m/s) | $G\cdot R$ cooling range (K/s) |
|---|---:|---|---|---|
| Ti-A ($200\text{ W}, 0.4\text{ m/s}$) | 108 | $5.94 \times 10^6$ – $2.08 \times 10^7$ | $0.010$ – $0.279$ | $2.14 \times 10^5$ – $2.30 \times 10^6$ |
| Ti-B ($200\text{ W}, 0.8\text{ m/s}$) | 58 | $8.01 \times 10^6$ – $2.77 \times 10^7$ | $0.048$ – $0.419$ | $1.31 \times 10^6$ – $4.03 \times 10^6$ |
| Ti-C ($200\text{ W}, 1.2\text{ m/s}$) | 39 | $9.32 \times 10^6$ – $3.63 \times 10^7$ | $0.049$ – $0.434$ | $1.78 \times 10^6$ – $6.01 \times 10^6$ |

## Data Governance & Reproduction

Raw `MeltpoolNet` CSVs have no upstream GitHub license file and stay gitignored under `data/raw/`; `docs/v2_ti64_stage2.json` stores only SHA-256 digests, our MIT-licensed simulation outputs, and aggregate statistics. See [data/README.md](../data/README.md) and [notices.md](notices.md).

```sh
uv run --locked python -m lpbf.ti64_study
uv run --locked python -m lpbf.ti64_plots
uv run --locked pytest -q
```

Open **Ti-6Al-4V (v2)** in the Streamlit app to vary hatch spacing, layer thickness, and keyhole enthalpy convention interactively.
