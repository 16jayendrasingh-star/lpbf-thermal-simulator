# Stage 3: Bare-Plate IN718, Global Sobol UQ, Bayesian Identifiability & Continuous Constrained BO (`v2.0`)

Stage 3 completes the `v2.0` scientific suite without adding any new Python dependencies or altering any `v1.0.0`, Stage 1, or Stage 2 solver modules or baselines.

![Global Sobol UQ, Bayesian Identifiability and Continuous Constrained BO](v2_stage3_uq_bo.png)

[Vector PDF](v2_stage3_uq_bo.pdf) · [IN718 & 3-Alloy Collapse](v2_stage3_in718.png) · [Stage 3 JSON](v2_stage3.json) · [IN718 Protocol](stage3-in718-protocol.md)

## 1. Preregistered Bare-Plate IN718 Check (`NIST AMB2022-03`, `mds2-2718`)

Protocol ([stage3-in718-protocol.md](stage3-in718-protocol.md)) and [configs/in718.json](../configs/in718.json) (`A = 0.30` unfitted, Mills 2002 / VDM knots up to `700 °C`, `L = 227 kJ/kg`, `ρ = 8190 kg/m³`) were frozen prior to aggregating the `42` single-track bare-plate measurements (`7` conditions × `6` replicates, `h_um = 5.0 µm`, `0.35 µs`):

![Bare-plate IN718 and 3-alloy normalized enthalpy collapse](v2_stage3_in718.png)

- **All 7 conditions sit deep in the keyhole regime:** $\Delta H / h_s = 40.4$–$87.4$ (`king_sigma`), measured $D/W = 0.72$–$2.14$.
- **6 / 7 solved cleanly** (`max |energy residual| = 2.22 × 10⁻¹⁶`): width MAE = **`12.9 µm`**, depth MAE = **`79.9 µm`** (uniformly underpredicted, matching vapor-cavity physics).
- The narrowest beam (`285 W, 0.96 m/s, 49 µm`, $\Delta H/h_s = 87.4$, measured depth **`227.2 ± 3.2 µm`**, $D/W = 2.14$) failed with **`Surface potential outside table`** (recorded under `error_counts` in JSON) and is retained honestly as failed. Note also that `configs/in718.json` holds `k(T)` and `c_p(T)` flat above `700 °C` (flagging `properties_extrapolated`).
- **Three-alloy collapse (Panel b above):** across **IN625 bare plate** (`n = 34`), **IN718 bare plate** (`n = 7`), and **Ti-6Al-4V** (**Cunningham 2019** bare plate `ROC-AUC = 0.985` in Stage 2 + **Dilip 2017** powder bed `n = 16`), **every bare-plate track** left of $\Delta H/h_s \approx 30$ stays conduction-like ($D/W \le 0.41$ except borderline `row42`), whereas **every bare-plate track** past `30` enters the deep transition/keyhole branch ($D/W = 0.66$–$2.14$). The powder-bed Ti-6Al-4V points shift markedly rightward, confirming powder/beam-definition mismatch. Reference temperatures differ across alloys ($T_{\text{ref}}/T_s$: IN625 `0.661`, IN718 `0.635`, Ti-6Al-4V `0.579`).

## 2. Direct 3D FVM Global Sobol Sensitivity (Zero Surrogate Error)

Using **Saltelli (2010)** quasi-Monte Carlo sampling (`scipy.stats.qmc.Sobol`) and **Jansen (1999)** estimators (`300` bootstrap resamples for 95% CIs) directly on the 3D IN625 enthalpy FVM around AMMT B (`N = 256`, `5` inputs → **`1792` direct 3D solves** in **`205.9 s`**, `max |residual| = 6.66 × 10⁻¹⁶`), cross-checked against analytical **Eagar–Tsai (1983)** (`N = 512`, `3584` evals):

| Parameter (range) | Width $S_{T_i}$ (FVM / ET) | Depth $S_{T_i}$ (FVM / ET) | Peak $T$ $S_{T_i}$ (FVM / ET) |
|---|---|---|---|
| Absorptivity $A$ (`0.24–0.36`) | **0.665** / 0.672 | **0.712** / 0.648 | **0.564** / 0.564 |
| Conductivity $k$ scale (`0.85–1.15`) | 0.072 / 0.066 | 0.012 / 0.012 | 0.105 / 0.116 |
| Heat capacity $c_p$ scale (`0.85–1.15`) | 0.110 / 0.126 | 0.182 / 0.246 | 0.046 / 0.061 |
| Beam $D_{4\sigma}$ (`153–187 µm`) | 0.166 / 0.130 | 0.105 / 0.083 | **0.294** / 0.297 |
| Initial $T_0$ (`288–348 K`) | 0.004 / 0.010 | 0.004 / 0.009 | 0.000 / 0.004 |

- **Convergence check:** raising `N` from `64` (`448` runs) to `256` (`1792` runs) brought `sum(S_1)` to `0.995` (width), `0.980` (depth), and `0.967` (peak `T`), resolved the earlier `S_1 > S_T` finite-sample inversion on peak `T` (`0.549 < 0.564`), and halved max 95% CI widths (`0.24–0.27` for `S_1`, `0.18–0.22` for `S_T`).
- **Key insight:** beam diameter $D_{4\sigma}$ is **nearly 3× as influential on peak temperature** ($S_T = 0.294$) as on melt-pool depth ($S_T = 0.105$), whereas $c_p$ matters more for depth than peak $T$.
- **Cooling rate (`sum(S_1) = 0.719`, $S_T = [0.752, 0.629, 0.522, 0.362, 0.353]$, $\sum S_T = 2.618$):** confirms strong interaction / discrete cell-crossing sensitivity across all five inputs, explaining quantitatively why single-cell cooling rates are far less robust than geometry.

## 3. Bayesian `(A, σ)` Posterior & Non-Identifiability

Conditioning the 63-point AMMT B transfer grid (`docs/transfer.json`) on $W_B = 123 \pm 6.30\text{ µm}$, $D_B = 36 \pm 3.97\text{ µm}$ ($\sigma = U/2$, uniform prior, independent Gaussian likelihood, zero model-form discrepancy assumed; discrete step-function inverse-CDF quantiles):

- **Ridge non-identifiability (Panel b):** effective sample size **`ESS = 4.27`** (MAP at `A = 0.32, σ = 16 µm`).
- **Posterior predictive for AMMT A:** $W_A \in [139.9, 146.1]\text{ µm}$, $D_A \in [42.8, 51.3]\text{ µm}$, $T_{\text{peak}, A} \in [3049, 3347]\text{ K}$ (90% credible interval), giving **`P(T_A > 3186.15 K | B) = 35.7%`**. Geometry observations on B alone **cannot** identify whether A crosses the nickel boiling proxy (`B`: `1.0%`, `C`: `< 10⁻¹³`).

## 4. Continuous Constrained Bayesian Optimization (Zero External BO Libraries)

Self-contained **Matérn 5/2 GP** (`L-BFGS-B` marginal-likelihood MLE) with **Gardner et al. (2014)** Constrained Expected Improvement (`EI × P_feasible`), using a separate feasibility GP so failed runs never receive fabricated objective scores.

- **Problem:** IN625 (`D4σ = 170 µm, A = 0.30`), $(P, v) \in [90, 260]\text{ W} \times [0.3, 1.4]\text{ m/s}$, minimize $|D - 45\text{ µm}|$ subject to **`W ≤ 175 µm`**, **Tang LoF(`90/30 µm`) `≤ 1.0`**, and **`L/W ≤ π`** (`20` simulator evals per run; `5` LHS init + `15` sequential for BO).

| Strategy | Found feasible | Mean best $\|D-45\|$ (µm) | Median (µm) | Min / Max (µm) | Mean feasible / 20 | Mean solver s | GP overhead s |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Constrained GP-BO** (5 seeds) | **5 / 5** | **0.38** | **0.25** | 0.02 / 1.16 | **6.8** | 50.4 | 0.97 (`1.9%`) |
| LHS Random (5 seeds) | 4 / 5 | 3.57 | 3.76 | 0.22 / 6.53 | 1.6 | 44.8 | 0.00 |
| Uniform `4×5` Grid (1 run) | 1 / 1 | 0.14 | 0.14 | — | 1.0 | 47.4 | 0.00 |

- Note on Panel (c): the upper-band spike at evaluation 14 reflects one BO seed discovering its first feasible sample at step 14 (a higher initial distance than earlier-converged seeds); every seed still finished at $\le 1.16\text{ µm}$. The `4×5` grid landed **1** lucky feasible point near `0.14 µm` (explicitly illustrating why a fixed grid remains competitive on a cheap 2D CPU solver, while BO yields **4.3×** more feasible candidates than LHS and **9.3×** lower mean error).
- **Best feasible BO candidate verified (`198.9 W, 0.571 m/s`, `10 µm` → `D = 44.98 µm`, `W = 163.0 µm`, `LoF = 0.750`, `L/W = 3.03`, `res = 0.00`):**
  - **Refined `5.0 µm, 0.35 µs` check:** `D = 44.56 µm`, `W = 163.74 µm`, `LoF = 0.755`, `L/W = 3.02` — still **feasible**, `0.42 µm` depth shift, `res = 0.00`.
  - **Absorptivity robustness (`±10%`):** at **`A = 0.27`**, `D = 41.13 µm` (feasible, `obj = 3.87 µm`); at **`A = 0.33`**, `D = 47.82 µm` but **`L/W = 3.20 > π` (balling infeasible!)** — directly linking physical UQ back to process-optimization robustness.

## Reproduce

```sh
uv run --locked python -m lpbf.stage3_study
uv run --locked python -m lpbf.stage3_plots
uv run --locked pytest -q
```

Open **UQ & BO (v2)** in the Streamlit app to inspect all tables and plots interactively.
