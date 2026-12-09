# Data licences

Sozo Lattice v1.2 trains, evaluates and publishes only on sources whose terms allow it. Each row was checked against the source's own licence text on 8 December 2026.

## Used

| Source | What we use | Licence | Role in v1.2 | Published from it |
|---|---|---|---|---|
| [PolyOmics](https://huggingface.co/datasets/yhayashi1986/PolyOmics), RadonPy Consortium, DOI 10.57967/hf/7475 | `all_data.parquet`: MD-simulated properties of 100k+ polymers. Separate `chi_parameter/*.csv` files hold polymer-solvent χ for 93,331 polymers; the card states these were estimated by machine-learning models, so we treat them as an upstream ML surrogate | CC BY 4.0 | Training targets for the material encoder (MD properties). χ is not used in v1.2 | Encoder weights, conformal quantiles, `data/targets.csv.gz`, split manifest, `data/heldout_removed.csv` and the LightGBM release assets, with full attribution in `NOTICE.md` |
| [Curated Glass Transition Temperature for Polymers](https://zenodo.org/records/15210035), S. Kunchapu and K. M. Jablonka (LAMALAB / PolyMetriX), v4, DOI [10.5281/zenodo.15210035](https://doi.org/10.5281/zenodo.15210035) | Experimental Tg with source and reliability | CC BY 4.0 | Evaluation only: does simulated physics transfer to measured Tg | Metrics and the fitted Sim2Real linear map; the data is never redistributed |
| [Open Repair Alliance data](https://github.com/openrepair/data), ORDS v0.3 | Community repair records: product category, age, fault text, repair status | CC BY-SA 4.0 | Repair-outcome prior | The prior table and its model, under CC BY-SA 4.0 (share-alike) |
| Bonding class of common polymers | Whether a plastic is semicrystalline or low surface energy (PE, PP, POM, PTFE), a long-established fact in adhesive practice | Facts; our table is CC0 | Repair-method physics prior in `lattice/sozograph_bridge.py` | `data/resin_codes.csv` |
| Resin identification codes | ISO 1043-1 abbreviations mapped to repeat units | Abbreviations are facts; our table is CC0 | Photo or code to polymer | `data/resin_codes.csv` |
| Literature solubility parameters, `data/solubility_literature.csv` | Recommended Hildebrand δ and cross-source range for ten commodity plastics, cited per row to A. F. M. Barton, *CRC Handbook of Polymer-Liquid Interaction Parameters and Solubility Parameters* (1990) and *CRC Handbook of Solubility Parameters and Other Cohesion Parameters*, 2nd ed. (1991), and C. M. Hansen, *Hansen Solubility Parameters: A User's Handbook*, 2nd ed. (2007) | Numerical values are facts with citations; no handbook text or tables are reproduced. Our table is CC0 | R3 reference values | `data/solubility_literature.csv` |
| Solvent solubility parameters | δ for acetone 20.0, chloroform 19.0, THF 19.4 and toluene 18.2 MPa^½, from Hansen (2007) | Facts with citation | The R3 demo weld rule in `scripts/eval_r3.py` | The four values, in code |
| Product plastic composition, `data/product_materials.csv` | Polymer shares by product category from Boudewijn et al. 2022, *Sustainability* 14(12):7054, DOI [10.3390/su14127054](https://doi.org/10.3390/su14127054) (CC BY 4.0), and Neve et al. 2025, *Recycling* 10(4):148, DOI [10.3390/recycling10040148](https://doi.org/10.3390/recycling10040148) (open access; the article page's rights metadata gives CC BY 3.0, https://creativecommons.org/licenses/by/3.0/). The audit in change 11 found the Boudewijn rows come from Table 7; the file's `source` column still reads T6 | CC BY, attributed per row | R6 only, which is paused and has not run | `data/product_materials.csv`, with per-row citation |
| Harare marking photos | Photos of moulded resin markings, taken by the Sozo field team in Sozo Field under a CC BY 4.0 contribution consent | Owned by Sozo Analytics Lab | Evaluation of photo-to-polymer | Photos and labels, CC BY 4.0 |

## Excluded

| Source | Why |
|---|---|
| polyBERT and polyOne | Released for academic research use only |
| PoLyInfo (NIMS MatNavi) | Terms prohibit bulk download and redistribution |
| PI1M and models pretrained on it (TransPolymer) | The repository carries an MIT `LICENSE`, but its README says "Data for academic purpose only", and the structures derive from PoLyInfo. Left out |
| NeurIPS Open Polymer Prediction 2025 data | Governed by Kaggle competition rules |
| MINC and MINC-2500 | Non-commercial research only |
| QM9 and ZINC250k (used by v1) | Openly usable, but they carry no measured durability or sustainability label. v1's scores were formula proxies and are retired |

## Licences of what we publish

- Code: MIT (this repository's `LICENSE`).
- PolyOmics-derived files: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/), attributing the RadonPy Consortium's PolyOmics. They are `weights/lattice_v1_2_encoder.pt`, `weights/conformal_quantiles.json`, `data/targets.csv.gz`, `data/split_manifest.csv.gz`, `data/heldout_removed.csv` and the five LightGBM release assets `lgbm_<target>.txt`.
- Repair-outcome prior table: CC BY-SA 4.0, attributing the Open Repair Alliance. They live in `ords_prior/` with their own `LICENSE`; the repository's MIT licence does not cover that folder. Only the metadata model is published. The text model's vocabulary and weights are kept private, because problem notes can carry personal details.
- Our tables and photos: as listed above.

## Attribution

`NOTICE.md` carries the full CC BY 4.0 attribution for PolyOmics: © 2026 The RadonPy Consortium, licence https://creativecommons.org/licenses/by/4.0/, DOI [10.57967/hf/7475](https://doi.org/10.57967/hf/7475), and a statement of changes (filtered to homopolymers, canonicalised, deduplicated, split, used as training targets). Every released weight file and manifest points to it.

## Citations

- R. Yoshida, Y. Hayashi, et al. *Omics-scale polymer computational database transferable to real-world artificial intelligence applications*. arXiv:2511.11626 (2025). Dataset DOI [10.57967/hf/7475](https://doi.org/10.57967/hf/7475).
- S. Kunchapu and K. M. Jablonka. *Curated Glass Transition Temperature for Polymers*. Zenodo, v4 (2025), DOI [10.5281/zenodo.15210035](https://doi.org/10.5281/zenodo.15210035). CC BY 4.0, https://creativecommons.org/licenses/by/4.0/
- Open Repair Alliance. Open Repair Data Standard v0.3 datasets, aggregate export 202607. https://github.com/openrepair/data. CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/
