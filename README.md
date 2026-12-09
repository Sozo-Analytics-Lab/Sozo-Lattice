# Sozo Lattice v1.2

**A Sim2Real physical prior for repairing plastics.**
Sozo Analytics Lab, Harare. December 2026.

A repair holds or fails on the material first. Sozo Lattice v1.2 reads the material, then ranks how to repair it.

It has two parts:

1. **A polymer property encoder.** A graph neural network trained on molecular dynamics (MD) simulations of 57,287 polymers from PolyOmics. It takes a polymer repeat unit and predicts five properties with a 90% interval.
2. **A SozoGraph competence bridge.** It turns a person's dated repair outcomes into a skill estimate per domain, and combines it with a physics prior to order repair methods.

This is an ambitious baseline. It shows the direction: read the material, then predict repair survival. It makes no frontier claim. Every claim was pre-registered in `PREREGISTRATION.md` before the run, and every result is published, including the misses. We are seeking funding for a full science team to take it to field validation.

The full model card is in `MODEL_CARD.md`.

## The five targets

All five are MD-simulated values from PolyOmics, for single-repeat-unit homopolymers.

| Target | Unit | Why it matters for repair |
|---|---|---|
| `tg` | K | Glass transition. Sets heat-weld and service temperature limits |
| `density` | g/cm³ | Material identity and filler checks |
| `bulk_modulus` | Pa | Stiffness against compression |
| `thermal_conductivity` | W/m/K | How heat spreads during a heat weld |
| `sp_total` | MPa^½ | Hildebrand solubility parameter. Which solvents attack the plastic |

## Results

Numbers come from `eval/*.json`. The test split is 8,184 polymer repeat units, clustered so that no cluster spans two splits. The hard subset is the 1,802 test units with no training unit at oligomer Tanimoto similarity 0.6 or above.

| # | Question | Result |
|---|---|---|
| R1 | Does the encoder learn polymer physics? | **Met, 5 of 5 targets**, on test and on the hard subset |
| R2 | Do the 90% intervals cover 87 to 93%? | **Missed on Tg** (95.6%). Intervals are reported as measured |
| R3 | Does it recover solubility parameters of plastics it never saw? | **Met narrowly** (Spearman 0.685, n = 10) |
| R4 | Is there outcome signal in public repair data? | **Met, negligible effect** (Brier gain 0.00017) |
| R5 | Can a phone photo become a polymer? | **Pending.** Photos are being collected |
| R6 | Do plastics carry repair signal across product types? | **Paused** after audit. Not run |

### R1: test MAE, GNN against LightGBM and the train mean

| Target | GNN | LightGBM | Train mean | GNN, hard subset | LightGBM, hard subset |
|---|---|---|---|---|---|
| Tg (K) | **63.2** | 77.0 | 125.4 | **90.0** | 110.8 |
| Density (g/cm³) | **0.0135** | 0.0252 | 0.0935 | **0.0192** | 0.0395 |
| Bulk modulus (GPa) | **0.414** | 0.456 | 0.768 | **0.422** | 0.513 |
| Thermal conductivity (W/m/K) | **0.0174** | 0.0214 | 0.0393 | **0.0201** | 0.0268 |
| sp_total (MPa^½) | **0.431** | 0.630 | 2.511 | **0.543** | 0.912 |

LightGBM uses oligomer Morgan fingerprints with early stopping on validation. Its Tg model stopped at 57 trees, so the Tg comparison is against a weak tree baseline.

### R2: conformal coverage at nominal 90%

| Target | Test coverage | Hard-subset coverage | MC dropout (v1 method) |
|---|---|---|---|
| Tg | 95.6% | 92.6% | 51.3% |
| Density | 90.6% | 80.4% | 72.5% |
| Bulk modulus | 87.9% | 86.9% | 28.3% |
| Thermal conductivity | 90.7% | 86.7% | 40.6% |
| sp_total | 91.2% | 85.0% | 59.8% |

Tg misses the registered band on the wide side, so R2 is missed. The intervals are published as measured. The MC dropout intervals of v1 cover far less. Coverage drops on unfamiliar chemistry: on the hard subset, density falls to 80.4%.

### Sim2Real: simulated Tg against measured Tg

On 196 polymers with experimental Tg (LAMALAB curated set, Gold and Yellow reliability, none in train, validation or calibration), predicted MD Tg ranks experimental Tg with Spearman 0.83. MD Tg runs hot: the mean bias is +139.7 K and the unmapped MAE is 142.1 K. A linear map fitted on half the clusters brings the MAE on the other half to 70.6 K. It is a reported check outside the claims.

### R3: solubility parameter of ten held-out commodity plastics

PE, PP, PTFE, PS, PVC, PMMA, PC, PET, PA6 and POM, and every unit similar to them, were removed from all splits.

| Predictor | Spearman | MAE (MPa^½) | Inside literature range |
|---|---|---|---|
| GNN | 0.685 | 2.93 | 2 of 10 |
| LightGBM | 0.818 | 3.05 | 2 of 10 |
| Train mean | n/a | 3.17 | 2 of 10 |

Both claims hold, narrowly. The one-sided permutation p for Spearman 0.685 at n = 10 is about 0.018. The GNN underpredicts 8 of 10 plastics; PS and PMMA come out about 5.4 MPa^½ low. Predicted `sp_total` is useful for ranking only. It is off the experimental Hildebrand scale. The registered solvent-weld rule suggests no solvent for PS, PVC or PMMA, which are solvent-welded in practice. The rule is therefore not repair guidance.

### R4: repair outcomes in the Open Repair Alliance data

A logistic model on product category and age band, trained on events to 2024 and tested on 97,878 records from 2025, beats the category base rate on Brier score: 0.23820 against 0.23837. The gain is 0.00017 (95% bootstrap interval 0.00007 to 0.00026). The claim is met. The effect is negligible. Category carries almost all of the signal, and age is missing for 66% of 2025 records.

A secondary model that adds problem-note text reaches Brier 0.161. Volunteers often write notes after the repair, so the text can leak the outcome. Read that number as a leakage caution only.

### R5 and R6

**R5** asks whether Gemini can read the exact resin family from phone photos of moulded resin markings in Harare. The Science Lead's own verified reading of each photo is the answer key. The harness is committed in `scripts/eval_r5.py` and runs once, after collection. It has not run.

**R6** asked whether material properties carry repair signal across product categories. A pre-run audit found a wrong citation, two indefensible category mappings, confounding by product complexity and an anti-conservative bootstrap (change 11 in `PREREGISTRATION.md`). R6 has not run. A redesign will be registered before any run.

## How to reproduce

From a fresh clone, on CPU:

```
pip install torch torch_geometric rdkit lightgbm scikit-learn scipy pandas pyarrow
python scripts/evaluate.py --device cpu
```

This recomputes R1 (GNN and train mean), R2 and R3 (GNN and train mean) from the committed weights, split manifest and targets, prints recomputed against published numbers, and exits non-zero if any row differs beyond a fixed tolerance. Tolerances are stated at the top of `scripts/evaluate.py`: relative 0.1% on MAE, quantiles and Brier scores, 0.2 points on coverage, 0.005 on Spearman, exact on counts.

Optional inputs add the remaining rows:

| Flag | File | Source | Adds |
|---|---|---|---|
| `--lgbm-dir DIR` | `lgbm_<target>.txt` for the five targets, about 28 MB | v1.2.0 release assets | LightGBM rows of R1 and R3 |
| `--lamalab CSV` | `LAMALAB_CURATED_Tg_structured_polymerclass.csv` | Zenodo, DOI 10.5281/zenodo.15210035, CC BY 4.0 | Sim2Real Tg |
| `--ords CSV` | ORDS v0.3 aggregate `eee` export, July 2026, 416,282 rows | Open Repair Alliance, openrepair.org/open-data/downloads, CC BY-SA 4.0 | R4 |
| `--polyomics PARQUET` | `all_data.parquet` | PolyOmics, DOI 10.57967/hf/7475, CC BY 4.0 | R3 MD row (empty by design) |

PolyOmics is not needed for the main check. The targets the model was scored on are committed in `data/targets.csv.gz`. The script prints a note when an input file's SHA-256 differs from the one the published run used. `--skip-text` skips the slow R4 text model. `--smoke` checks the pipeline on 200 units without comparing.

The published GNN run took 1,013 s on a Kaggle Tesla T4 (`scripts/train_g2.py`, commit 44b2659). The full evaluation takes a few minutes on a laptop CPU.

## Repository

| Path | Contents |
|---|---|
| `lattice/polymer.py` | Canonical PSMILES, length-normalised oligomers, fingerprints, periodic graphs |
| `lattice/model.py` | The GATv2 encoder |
| `lattice/targets.py` | Physical quality rules for targets |
| `lattice/sozograph_bridge.py` | Resin marking to family, skill posteriors, method ranking |
| `scripts/` | Split, targets, training, R3 to R6 harnesses, `evaluate.py` |
| `data/` | Split manifest, targets, held-out plastics, literature solubility, resin codes |
| `weights/` | Encoder weights and conformal quantiles |
| `eval/` | Every published result as JSON |
| `ords_prior/` | Fix-rate prior by category and age band (CC BY-SA 4.0) |
| `tests/` | Unit tests: `python -m unittest discover -s tests` |

## Licences

- Code: MIT (`LICENSE`).
- Encoder weights and the split manifest: CC BY 4.0, derived from PolyOmics, © 2026 The RadonPy Consortium, DOI 10.57967/hf/7475. Attribution and changes are in `NOTICE.md`.
- `ords_prior/`: CC BY-SA 4.0, derived from the Open Repair Alliance data. The MIT licence does not cover that folder. See `ords_prior/LICENSE`.
- LAMALAB experimental Tg is used for evaluation only and is not redistributed.
- Every source, and every source we excluded, is listed in `DATA_LICENCES.md`.

## Deferred to 2027

- Field survival claims, including the 30 and 90 day study and the PP/PE against ABS/PS test at 300 followed repairs.
- Measured effects of competence adaptation on real users.
- Phone fractography and the Harare load-cell rig.
- Vision-only material ID on unmarked parts.
- Metals, wood and textiles.
- Live SozoFix writes to the Cloud Run passport.
- OEM claims.

## About v1

Sozo Lattice v1 (April 2026) was trained on QM9 and ZINC250k small molecules with formula proxy labels for durability and sustainability. Those scores carry no measured meaning and are retired. v1.2 replaces them with simulated polymer physics and pre-registered tests. The v1 description remains in the git history.

*Sozo Analytics Lab · [rairo@sozofix.tech](mailto:rairo@sozofix.tech) · [sozofix.tech](https://sozofix.tech)*
