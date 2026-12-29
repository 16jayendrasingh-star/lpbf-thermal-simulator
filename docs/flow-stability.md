# Flow stability · IN718

The [earlier reliability review](v4-reliability.md) provides the control. All measurements were already visible. The purpose is to reduce sensitivity to the numerical discretization and record the cost in experimental agreement. There was no fit to the observation columns in this study.

[Every numerical pair](joint-screens.csv) · [Predictions by condition](joint-predictions.csv) · [Input scenario](../configs/flow-joint.json) · [Model limits](v4-physics.md)

## Source treatment

The original algorithm distributes normal pressure only over cells with strictly positive vapor emission. The first arbitrarily small positive emission from a neighbor can change the pressure of a strong emitter by a finite amount. In addition, the gas mass and energy were injected at different locations from the redistributed pressure. This matters because the gas velocity uses local momentum and mass.

With `joint_source` enabled, [the shared stencil](../src/lpbf/flow/thermal.py) applies the same normalized, reflecting Gaussian to the emitted mass, emitted energy and normal pressure. It has the existing 12 µm recoil spread. Each planar sum is conserved. The heat and mass removed from the metal still come from the emitting cell. The gas receives the distributed source and uses the receiving surface slope to calculate horizontal impulse. This changes a model assumption. It does not imply conservation of the unfiltered vector impulse on a curved surface. The ledger checks the impulse actually injected.

Manufactured tests check corners, edges, proportionality, continuity through emission onset, the zero-spread limit and gas momentum on a uniformly inclined plane. In the seven-condition 10 µm study all six changes of gas travel limit passed. The largest absolute depth change fell from 13.74 to 0.69 µm. The gas tests use the 49 and 67 µm beams at 285 W and 0.96 m/s.

## Moving domain

The original domain began moving immediately, placing the laser near the trailing side while the wake was still hot. The [centered driver](../src/lpbf/window.py) waits for the laser to reach the initial domain center before shifting whole cells. It accounts for the rounded initial offset and retains the final translation limit. The public simulation API uses this schedule when a moving window is requested. The original low-level driver still reproduces the previous translation schedule.

For the 640 µm scan and 240 µm window, both full domains triggered the boundary alarm at 60 µm padding. The final pairs therefore use 100 µm for both members. The largest width change was 2.33 µm with immediate translation and 1.76 µm after centering. Both schedules pass at this padding. The large 17.04 µm difference observed with the smaller domain is excluded from the score. See the [separate translation trials](joint-window.json).

## Time sensitivity

At 10 µm, the joint source passed 18 of 20 follow-up comparisons versus 9 of 20 for the original mask. The remaining failures were depth changes of 5.52 µm on section 0 and 6.37 µm on section 2. Halving twice more from 0.05 to 0.0125 µs gave 12 passes in 14 new comparisons. Section 0 depth still changed by 5.45 µm at the finest halving. Section 6 width moved by 3.33 µm in the preceding pair.

To test ray sampling, both initially flagged conditions were repeated at all five time ceilings using 4 × 4 rays per cell instead of 2 × 2. Both finest pairs passed but only four of eight pairs passed overall. Denser ray sampling alone did not resolve the issue. These additional checks are exploratory. The original failures remain in the table.

## Fine-grid results

With the shared source, **all 12 original comparisons pass** on the two selected conditions at 100 µm padding. The broader seven-setting test exposes width sensitivity. Each comparison requires both geometry changes to fall strictly below the stated threshold. The table uses the original downstream plane, at +h/2.

| Change | Limit (µm) | Passing pairs | Largest depth change (µm) | Largest width change (µm) |
|---|---:|---:|---:|---:|
| 5 → 4 µm, 0.1 µs | 5 | 5/7 | 3.20 | 6.22 |
| 4 → 3.5 µm, 0.1 µs | 5 | 4/7 | 1.90 | 9.94 |
| 0.1 → 0.05 µs, 4 µm | 3 | 5/7 | 1.39 | 5.19 |

The 5 → 4 µm width failures were sections 4 and 6. The next refinement failed on sections 0, 3 and 5. Each of the fourteen 10 → 5 µm controls failed on at least one dimension. These unequal mesh intervals and changing failure patterns give no basis for extrapolation.

At 5 µm, six of seven 0.1 → 0.05 µs pairs passed. At 325 W the depth change was 3.23 µm. Halving again reduced the depth change to 0.34 µm but moved the width by 3.07 µm, still outside the 3 µm limit.

The full [4 µm time study](joint-time4.json) identified width failures on sections 2 and 6 (3.97 and 5.19 µm). Across both mesh comparisons and the 4 µm time test, depth passed at all seven settings and width passed only on section 1 (245 W, 0.96 m/s, 67 µm beam). The [physical midpoint](joint-local.csv) gave the same classification. Repeated 4 µm reference runs reproduced the earlier geometry values exactly.

The finer runs also show why stability and experimental agreement need separate scores. On the same seven 2022 IN718 settings at 0.1 µs the depth MAE at 5, 4 and 3.5 µm was 8.43, 7.77 and 7.74 µm. Width MAE increased from 28.20 to 30.55 to 35.01 µm. The two finer grids give similar depth errors even though the narrowest beam still has a large individual error. The [prediction table](joint-predictions.csv) retains individual measurements and outputs.

## Width below the original plate surface

Full projected width can include mobile liquid above the original plate. That liquid can widen the projection without widening the region that melted below the starting surface. We repeated the same scans and measured the maximum transverse solidus extent using only rows below the original surface at the fixed longitudinal midpoint. We kept the original metal fill cutoff, thermal history, interpolation, time controls and mesh spacings. This is a separate geometric quantity. It does not identify the final metallographic fusion boundary or track which material moved.

The [four pilot runs](joint-substrate.json) cover the standard and worst width shifts at 4 and 3.5 µm. The [full matrix](joint-plate.json) includes those four controls and 24 further runs. All 28 reproduce the original downstream and midpoint geometry. At 325 W the 4 → 3.5 µm change shrank from 9.52 µm at the full midpoint to 4.30 µm below the original surface.

| Substrate comparison | Passing pairs | Largest depth change (µm) | Largest width change (µm) |
|---|---:|---:|---:|
| 5 → 4 µm, 0.1 µs | 7/7 | 2.30 | 4.52 |
| 4 → 3.5 µm, 0.1 µs | 7/7 | 1.70 | 4.42 |
| 0.1 → 0.05 µs, 4 µm | 5/7 | 1.43 | 3.74 |

The [individual results](joint-plate.csv) show time failures on sections 0 and 2. Width changed by 3.42 and 3.74 µm. The 4 µm, 0.1 µs substrate MAE against the seven published sections is 30.27 µm in width and 7.99 µm in depth. The smaller mesh shifts do not remove the width bias. No solver parameter was fitted.

The [additional time halving](joint-plate-time.json) at 4 µm on the two failed settings gave the following absolute changes. Both passed on all three measurements. This is a targeted follow-up. The other five settings did not receive this extra halving.

| Setting | Width shift below surface (µm) | Depth shift below surface (µm) | Full downstream width shift (µm) | Full downstream depth shift (µm) |
|---|---:|---:|---:|---:|
| 0 · 285 W, 0.8 m/s, 67 µm | 1.44 | 0.33 | 0.62 | 0.28 |
| 2 · 285 W, 0.96 m/s, 49 µm | 1.76 | 2.56 | 2.59 | 2.84 |

The time ceiling went from 0.05 to 0.025 µs. Section 2 depth changed more than on the preceding halving. The observed shifts are local checks and do not demonstrate an asymptotic convergence rate. The CLI keeps the initial four-run decision unchanged.

In the CSV, `coarse`, `base` and `fine` refer to 5, 4 and 3.5 µm at 0.1 µs. The `half` column uses 4 µm at 0.05 µs. The remaining numerical columns are absolute changes in µm. The [study implementation](../src/lpbf/studies/substrate.py) masks all air rows and the [public API](../src/lpbf/simulation.py) crops the section with a cold bracketing row. Synthetic tests compare both calculations across three alloys.

## Check a new flow calculation

```sh
uv run --locked lpbf-simulate flow 245 0.96 67 --settings configs/flow-joint.json --check-resolution --output results/checked.json
```

The optional [resolution check](../src/lpbf/resolution.py) runs four CPU solves sequentially. Allow tens of minutes for a full scan. The 4 µm, 0.1 µs result is the base. The other runs use 5 and 3.5 µm at the same time ceiling and 4 µm at 0.05 µs. The command checks resource and conductive ceilings before starting. Incompatible explicit mesh or time settings are rejected. For a single inexpensive calculation omit the flag.

The JSON includes the three control records and absolute changes in µm for each axis. Stationary flow runs with `sections` enabled return the additional geometry in `diagnostics.substrate`. The checked command enables sections. It reports `resolution_checks` for both original planes and `substrate_checks` for stationary scans. All reported planes must pass every mesh (<5 µm) and time (<3 µm) comparison for `local_checks_passed`. Midpoint temperatures are averaged across the two adjacent cell centres at each accepted step before taking the maximum over time. The [local checks](joint-local.csv) report the planes separately. A sensitive or incomplete comparison returns a nonzero exit status. The saved dimensions remain available for diagnosis. Passing these checks only covers the indicated geometry, scan and settings. Optical coupling, other step sizes, independent measurements and global convergence are outside their scope.

## Reproduction

From the source root with the locked environment, verify all saved numerical pairs and experimental comparisons without raw data.

```sh
uv run --locked python -m lpbf.studies.stability
uv run --locked python -m lpbf.studies.plate --verify
uv run --locked python -m lpbf.studies.plate_time --verify
uv run --locked pytest -q tests/test_joint_source.py tests/test_reliability.py tests/test_flow_resolution.py tests/test_resolution.py
```

For a full CPU recalculation use the following in a fresh checkout. The commands replace the joint-source study files. Case records cache under the solver digest, setting and numerical controls. The fine studies are expensive. Reduce the worker count on memory-limited hosts.

```sh
for group in checks refinement time rays fine resolution finest time4 compare
do
    uv run --locked python -m lpbf.studies.flow "$group" --workers 4 --model configs/flow-joint.json --output "docs/joint-$group.json"
done
uv run --locked python -m lpbf.studies.window
uv run --locked python -m lpbf.studies.substrate
uv run --locked python -m lpbf.studies.plate --workers 4
uv run --locked python -m lpbf.studies.plate_time
uv run --locked python -m lpbf.studies.stability
```

Use `--write` on the stability command only to replace the derived CSVs after reviewing numerical changes. A successful verifier exit means that the evidence agrees with the saved tables. Read the pass and failure counts separately. The 3D calculations retain the downstream section, paired padding, 1% boundary test, both geometry axes and the original strict limits. The coarse-mesh comparison adds a separate 10 to 5 µm diagnostic at fixed time ceilings. Different scans, meshes and comparison groups can share a cached calculation. Counts refer to comparisons, not independent experiments.
