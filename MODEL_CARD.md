# Model card: Sozo Lattice v1.2

Sozo Analytics Lab, Harare. December 2026. Pre-registration: `PREREGISTRATION.md`. Results: `eval/*.json`.

## Summary

Sozo Lattice v1.2 is a Sim2Real physical prior for repairing plastics. A polymer property encoder, trained on molecular dynamics (MD) simulations from PolyOmics, predicts five properties of a polymer repeat unit, each with an interval at nominal 90% coverage. A SozoGraph competence bridge combines those physics priors with a person's repair record to order repair methods.

It is an ambitious baseline. It shows the direction of the programme: read the material, then predict whether a repair survives. It makes no frontier claim and no field claim. We are seeking funding for a full science team to test it against real repair outcomes.

## Model details

| | |
|---|---|
| Architecture | GATv2, 4 layers, 256 hidden, 4 heads, residual connections, LayerNorm, dropout 0.1. Attention and mean pooling into a 512-d embedding, then a multi-task head |
| Parameters | 1,007,110 |
| Input | A polymer repeat unit as PSMILES with two `*` attachment points. The graph closes the chain with a periodic bond (`lattice/polymer.py`) |
| Output | Five MD properties, de-standardised with the train-split means and standard deviations stored in the checkpoint |
| Intervals | Split conformal, one absolute-residual quantile per target at nominal 90%, from the calibration split (`weights/conformal_quantiles.json`) |
| Training | AdamW, lr 1e-3, cosine schedule, 80 epochs (the cap), best validation at epoch 74. Masked MSE on standardised targets. Seed 20261208 |
| Compute | One Kaggle Tesla T4, 1,013 s, torch 2.11.0, commit 44b2659 (`eval/g2_results.json`, `eval/g2_extra.json`) |
| Weights | `weights/lattice_v1_2_encoder.pt`, CC BY 4.0 |

### Targets and intervals

| Target | Unit | Half-width at nominal 90% |
|---|---|---|
| `tg` (glass transition) | K | 216.9 |
| `density` | g/cm³ | 0.0301 |
| `bulk_modulus` | Pa | 8.13 × 10^8 |
| `thermal_conductivity` | W/m/K | 0.0349 |
| `sp_total` (Hildebrand solubility parameter) | MPa^½ | 0.951 |

The Tg interval is wide. It reflects MD Tg scatter.

## Training data

- **Source.** PolyOmics `all_data.parquet`, RadonPy Consortium, CC BY 4.0, DOI 10.57967/hf/7475. 176,096 MD records.
- **Kept.** Single-repeat-unit homopolymers with exactly two attachment points: 84,093 unique units, 99.59% of single-unit rows parse to valid graphs.
- **Held out.** Ten commodity plastics (PE, PP, PTFE, PS, PVC, PMMA, PC, PET, PA6, POM) and every unit with oligomer Tanimoto similarity 0.5 or above to one of them: 1,652 units removed.
- **Split.** Butina clusters on oligomer Morgan fingerprints, 70/10/10/10 by units: 57,287 train, 8,187 validation, 8,783 calibration, 8,184 test. No cluster spans two splits.
- **Quality rules.** Failed simulations are set to missing: Tg fits outside their own cooling window (1,414 rows), density below 0.5 g/cm³ (8), bulk modulus below 0.1 GPa (1), thermal conductivity above 2 W/m/K (41). The rules are physical and were fixed before the full run (change 6).
- **Committed.** `data/split_manifest.csv.gz` and `data/targets.csv.gz`.

## Evaluation

### R1: property prediction (claim met, 5 of 5 on the full test split)

Registered claim: the encoder beats LightGBM on oligomer fingerprints on at least 3 of 5 targets, by test MAE.

| Target | GNN test | LightGBM test | Train mean test | GNN hard | LightGBM hard | Train mean hard |
|---|---|---|---|---|---|---|
| Tg (K) | 63.17 | 77.03 | 125.42 | 90.01 | 110.81 | 139.54 |
| Density (g/cm³) | 0.01351 | 0.02518 | 0.09346 | 0.01915 | 0.03952 | 0.12669 |
| Bulk modulus (GPa) | 0.4142 | 0.4561 | 0.7681 | 0.4223 | 0.5132 | 0.8767 |
| Thermal conductivity (W/m/K) | 0.01736 | 0.02140 | 0.03935 | 0.02013 | 0.02680 | 0.05038 |
| sp_total (MPa^½) | 0.4311 | 0.6296 | 2.5105 | 0.5426 | 0.9119 | 2.7964 |

The registered claim is the full test split: 8,184 units. The hard subset holds the 1,802 test units with no training unit at oligomer Tanimoto 0.6 or above. It was added at G1 (change 4) and is reported outside the claim.

Units with a value for each target (`n_per_target` in `eval/g2_results.json`):

| Target | Test | Hard subset | Calibration |
|---|---|---|---|
| Tg | 4,743 | 1,040 | 5,395 |
| Density | 8,184 | 1,802 | 8,783 |
| Bulk modulus | 8,184 | 1,802 | 8,782 |
| Thermal conductivity | 7,032 | 1,560 | 7,368 |
| sp_total | 6,139 | 1,261 | 6,521 |

Caveat: LightGBM's Tg model stopped early at 57 trees. Its other targets used 1,125 to 4,625 trees (`eval/g2_extra.json`; `evaluate.py --lgbm-dir` checks the counts).

### R2: interval coverage (claim missed on Tg)

Registered claim: test coverage between 87% and 93% for each target.

| Target | Test | Hard subset | MC dropout baseline |
|---|---|---|---|
| Tg | **95.6%** | 92.6% | 51.3% |
| Density | 90.6% | 80.4% | 72.5% |
| Bulk modulus | 87.9% | 86.9% | 28.3% |
| Thermal conductivity | 90.7% | 86.7% | 40.6% |
| sp_total | 91.2% | 85.0% | 59.8% |

Tg falls outside the band on the conservative side, so R2 is missed. The intervals are reported as measured. On the hard subset coverage drops below the band for four targets, density lowest at 80.4%. Treat intervals on unfamiliar chemistry as optimistic.

### Sim2Real: MD Tg against experimental Tg (reported check)

196 polymers from the LAMALAB curated set (Gold and Yellow reliability) after removing any unit seen in train, validation or calibration.

- Spearman ρ between predicted MD Tg and experimental Tg: 0.827.
- MD Tg runs about 140 K hot: mean bias +139.7 K, unmapped MAE 142.1 K (both added to `eval/g2_results.json` at G5 from the same checkpoint, change 12). The usual explanation is the fast cooling rate of MD. This run did not test it.
- After a linear map (slope 0.392, intercept 190.1 K) fitted on a 50/50 cluster split, MAE on the other 98 polymers is 70.6 K.

The encoder ranks real Tg well. Its raw Tg values are on the MD scale and need the map before use as real temperatures.

### R3: solubility parameter of unseen plastics (claim met narrowly)

Registered claims: Spearman ρ ≥ 0.6 against literature Hildebrand δ for the ten held-out plastics, and lower MAE than the train mean.

| Predictor | Spearman ρ | MAE (MPa^½) | Inside literature range |
|---|---|---|---|
| GNN | 0.685 | 2.93 | 2 of 10 |
| LightGBM | 0.818 | 3.05 | 2 of 10 |
| Train mean (17.08) | n/a | 3.17 | 2 of 10 |

- One-sided permutation p for ρ = 0.685 at n = 10 is about 0.018.
- LightGBM ranks the ten better than the GNN (ρ 0.818 against 0.685). The registered claim concerns the GNN alone.
- The GNN underpredicts 8 of 10. PS (13.1 against 18.5) and PMMA (13.6 against 19.0) are about 5.4 MPa^½ low.
- Use `sp_total` for ranking only. Its values sit below the experimental scale.
- PolyOmics holds no `sp_total` for these ten plastics, so there is no simulation ceiling.
- The registered weld rule (|δ_pred − δ_solvent| ≤ 2 and amorphous) suggests chloroform and toluene for PC and nothing for PS, PVC or PMMA, which are solvent-welded in practice. The rule is not guidance and the demo must not present it as such.

### R4: outcome signal in public repair data (claim met, negligible)

Open Repair Alliance ORDS v0.3, powered products. Label: fixed at the event. Train to 31 December 2024 (251,049 records), test on 2025 (97,878 records).

| Model | Brier on 2025 |
|---|---|
| Category base rate | 0.23837 |
| Logistic, category + age band | 0.23820 |
| Gain | 0.00017 (95% bootstrap 0.00007 to 0.00026) |

The claim is met. The effect is negligible. Age is missing for 66% of 2025 records. The fitted table ships as `ords_prior/fix_rate_prior.csv`.

A secondary model adding problem-note text reaches Brier 0.161. Notes are often written after the repair and can leak the outcome, even with outcome words removed. This number is a leakage caution only. The outcome-word filter is English, so notes in other languages can still carry outcome words. Its vocabulary and weights are not published.

### R5: resin marking photos (deferred to 2027)

Gemini (`gemini-3.8-flash`, temperature 0, committed prompt and schema) reads moulded resin markings in phone photos to be taken in Harare. The answer key is the Science Lead's own locked reading of each photo in Sozo Field. Claim: the exact resin family on at least 85% of photos she marks legible. The harness (`scripts/eval_r5.py`) runs once, after collection. No photos were collected before release, so no result exists. R5 carries over unchanged to the 2027 field study (`PREREGISTRATION.md`, change 13).

### R6: material signal across product types (paused)

Registered in change 9. A pre-run audit found a wrong table citation, two mappings that cannot be defended, confounding by product complexity and an anti-conservative bootstrap over 11 correlated folds. R6 has not run (change 11). A redesign will be registered first.

## SozoGraph competence bridge

`lattice/sozograph_bridge.py` maps a resin marking to a family through `data/resin_codes.csv`. It holds a Beta posterior per repair skill domain from a person's dated outcomes, each weighted by Weibull survival since it happened. Methods are ordered by a physics prior times the 10th percentile of competence. Both factors are priors. The bridge has unit tests only. No effect on real people has been measured, and every output carries the label "Physics and skill priors; field-unvalidated in Sozo Lattice v1.2."

## Intended use

- A ranking prior over polymer properties for repair research and for the SozoFix demo.
- A starting point for a field study that records material, method, person and outcome.

## Out of scope

- Safety-critical decisions, food contact, medical devices or structural parts.
- Copolymers, blends, fillers, additives, crystallinity, ageing, metals, wood and textiles.
- Real-temperature Tg without the Sim2Real map.
- Solvent choice from the weld rule.
- Any claim about whether a repair holds in the field.

## Limitations

- Every target is simulated. Experimental values differ, most visibly Tg, which runs about 140 K hot.
- Homopolymers with one repeat unit only. Stereochemistry and tacticity are ignored.
- Intervals cover less on chemistry far from training.
- R3 rests on ten plastics.
- R4's signal is too small to steer a repair.

## Reproduce

`python scripts/evaluate.py --device cpu` recomputes R1, R2 and R3 from a fresh clone and exits non-zero on any mismatch. Optional flags add LightGBM, Sim2Real and R4. Exact download file names, SHA-256 checks, runtimes and pinned versions (`requirements.txt`) are in `README.md`.

## Deferred to 2027

- R5, the resin-marking photo benchmark in Harare (registered, unrun; change 13).
- Field survival claims, including the 30 and 90 day study and the PP/PE against ABS/PS test at 300 followed repairs.
- Measured effects of competence adaptation on real users.
- Phone fractography and the Harare load-cell rig.
- Vision-only material ID on unmarked parts.
- Metals, wood and textiles.
- Live SozoFix writes to the Cloud Run passport.
- OEM claims.

## Licences and attribution

- Code: MIT (`LICENSE`, which states its scope).
- CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/), derived from PolyOmics: `weights/lattice_v1_2_encoder.pt`, `weights/conformal_quantiles.json`, `data/targets.csv.gz`, `data/split_manifest.csv.gz`, `data/heldout_removed.csv`, and the LightGBM release assets `lgbm_tg.txt`, `lgbm_density.txt`, `lgbm_bulk_modulus.txt`, `lgbm_thermal_conductivity.txt` and `lgbm_sp_total.txt`. Source: PolyOmics, © 2026 The RadonPy Consortium, https://huggingface.co/datasets/yhayashi1986/PolyOmics, DOI [10.57967/hf/7475](https://doi.org/10.57967/hf/7475); R. Yoshida, Y. Hayashi, et al., arXiv:2511.11626 (2025). Changes are listed in `NOTICE.md`. The RadonPy Consortium does not endorse this work.
- `ords_prior/`: CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/), derived from the Open Repair Alliance ORDS v0.3 aggregate export `OpenRepairData_v0.3_aggregate_202607_eee.csv`, https://github.com/openrepair/data. The repository's MIT licence does not cover it. Attribution and changes are in `ords_prior/LICENSE`.
- Experimental Tg: S. Kunchapu and K. M. Jablonka, *Curated Glass Transition Temperature for Polymers*, Zenodo v4, DOI [10.5281/zenodo.15210035](https://doi.org/10.5281/zenodo.15210035), CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Evaluation only, not redistributed. The Sim2Real linear map above is fitted on it.
- Full source list and exclusions: `DATA_LICENCES.md`.

## Contact

Sozo Analytics Lab, [rairo@sozofix.tech](mailto:rairo@sozofix.tech).
