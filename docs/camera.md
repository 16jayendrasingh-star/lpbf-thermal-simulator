# Can camera response explain the cooling gap?

A simulated AMMT camera lowers the estimated cooling rates. Even with optical blur, they remain 2.7–4.7 times the published means. Exposure and sampling alone do not explain the difference under this model.

| AMMT case | Exposure and pixels | With optical blur | Published mean | Ratio with blur |
|---|---:|---:|---:|---:|
| A |3.31|3.16|1.16|2.72|
| B |5.23|5.05|1.08|4.68|
| C |6.57|6.40|1.90|3.37|

Cooling rates in MK/s are means across three simulated exposure positions on the 3.5 µm mesh. The published means come from [Lane et al., Table 4](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=927485). The authors caution against using these cooling measurements for calibration.

## Camera calculation

Use the loss model with 30% absorption and the original three AMMT settings. In each simulated centreline history, take exposures centred at 560, 660 and 760 µm of scan travel. These are virtual observations at common physical positions. They are not a sequence of actual camera frames.

Table 2 of Lane et al. gives a 20 µs integration time, 850 ± 20 nm filter and 3.28 µm object-plane pitch. Approximate the filter by its central wavelength. Convert temperatures to proportional spectral radiance with Planck's law and average using the overlap of each time step with the exposure. Interpolate radiance onto nine subpixels per pixel, optionally convolve with a one-dimensional Gaussian, average each pixel and invert to temperature. The emissivity is constant and assumed known, so its factor cancels. The 2.9 µm Gaussian standard deviation is an illustrative sensitivity based on the length uncertainty in Table 5. That table does not supply a measured camera point-spread function.

Use the distance between trailing 1563.15 K and 1463.15 K crossings to estimate cooling as speed times 100 K divided by distance. A missing crossing gives no estimate. The model assumes a solidus crossing in place of the experimental inflection point. It omits transverse blur, variable emissivity, clipping, noise and sensor calibration error.

## What the check establishes

The 72 estimates in [camera.json](camera.json) span four mesh and time combinations, three tracks, three positions and two optical assumptions. At matched positions, the differences between the 4.2 and 3.5 µm meshes at 0.35 µs stay at or below 2.09% relative to the 4.2 µm mesh (2.05% relative to 3.5 µm): the largest shift is case C at 660 µm without blur (6.44 to 6.57 MK/s); all blurred comparisons stay below 1.9%. The 5 µm time-step check stays below 0.5%. This supports numerical repeatability for this observation model. It does not resolve the absolute thermal discrepancy or replace the unfiltered spatial test.

The [NIST AM-Bench data index](https://www.nist.gov/ambench/direct-am-bench-data-links-and-referencing-guidance) lists single-track thermography for the commercial machine under AMB2018-02. The AMMT setup has different optics and beam size. No matched raw AMMT camera frames or independent laboratory measurements were used here. A physical validation needs calibrated temperature or radiance histories, optical response and measured absorption on matching tracks.
