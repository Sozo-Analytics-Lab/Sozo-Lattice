# Weights

- `lattice_v1_2_encoder.pt`: Sozo Lattice v1.2 material encoder (GATv2, 4 layers, 256 hidden, 512-d embedding). Five targets: tg, density, bulk_modulus, thermal_conductivity, sp_total. Contains train-split means and standard deviations for de-standardising.
- `conformal_quantiles.json`: split-conformal absolute-residual quantiles at nominal 90% from the calibration split.

Measured test coverage (g2_results.json): Tg 95.6%, density 90.6%, bulk modulus 87.9%, thermal conductivity 90.7%, solubility parameter 91.2%. Tg misses the pre-registered 87 to 93% band on the conservative side, so these intervals are reported as measured. Coverage on new data is checked, never assumed.

Licence: CC BY 4.0. Derived from PolyOmics, © 2026 The RadonPy Consortium, DOI 10.57967/hf/7475. See ../NOTICE.md.
