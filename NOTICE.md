# Notices

## PolyOmics

These files are derived from PolyOmics and are licensed CC BY 4.0:

- `weights/lattice_v1_2_encoder.pt` (encoder weights)
- `weights/conformal_quantiles.json` (interval half-widths from calibration-split targets)
- `data/targets.csv.gz` (MD target values after the quality rules)
- `data/split_manifest.csv.gz` and `data/heldout_removed.csv` (repeat-unit identifiers and splits)
- the LightGBM baseline models `lgbm_tg.txt`, `lgbm_density.txt`, `lgbm_bulk_modulus.txt`, `lgbm_thermal_conductivity.txt` and `lgbm_sp_total.txt`, published as v1.2.0 release assets

Attribution:

- Source: PolyOmics, © 2026 The RadonPy Consortium. Dataset: https://huggingface.co/datasets/yhayashi1986/PolyOmics, DOI [10.57967/hf/7475](https://doi.org/10.57967/hf/7475).
- Paper: R. Yoshida, Y. Hayashi, et al. *Omics-scale polymer computational database transferable to real-world artificial intelligence applications*. arXiv:2511.11626 (2025).
- Licence: Creative Commons Attribution 4.0 International, https://creativecommons.org/licenses/by/4.0/
- Changes: filtered to single-repeat-unit homopolymers, canonicalised to PSMILES, deduplicated by median, cleaned by physical quality rules (`lattice/targets.py`), clustered and split, then used as regression targets. `data/targets.csv.gz` redistributes the cleaned MD values for the 82,441 units in the split.
- The RadonPy Consortium does not endorse Sozo Lattice or Sozo Analytics Lab.

## Open Repair Alliance

The contents of `ords_prior/` derive from the Open Repair Alliance datasets (Open Repair Data Standard v0.3, aggregate export `OpenRepairData_v0.3_aggregate_202607_eee.csv`), https://github.com/openrepair/data, licensed CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). They are released under the same licence. Changes are stated in `ords_prior/LICENSE`. The Open Repair Alliance does not endorse this work.

## LAMALAB curated Tg

Sreekanth Kunchapu and Kevin Maik Jablonka, *Curated Glass Transition Temperature for Polymers*, Zenodo, v4, 2025, DOI [10.5281/zenodo.15210035](https://doi.org/10.5281/zenodo.15210035), licensed CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).

The data is used for evaluation only and is not redistributed. The Sim2Real linear map in `eval/g2_results.json` (slope and intercept) is fitted on it and carries this attribution.
