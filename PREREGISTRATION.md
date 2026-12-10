# Pre-registration: Sozo Lattice v1.2

Written 8 December 2026, before any v1.2 model was trained or evaluated. The commit that adds this file is the timestamp. Every result below will be published, including any that miss. Changes after this commit are listed at the bottom with a reason.

## Data preparation

- **Corpus.** PolyOmics `all_data.parquet` (RadonPy Consortium, CC BY 4.0, 176,096 MD records). We keep homopolymers with one repeat unit (`smiles_2` empty).
- **Canonicalisation.**
  - Each repeat unit is parsed with RDKit, with the two `*` attachment points kept as dummy atoms, and written as canonical PSMILES.
  - Duplicates of one canonical PSMILES are merged, taking the median of each target.
  - Units that fail to parse, or do not have exactly two attachment points, are dropped and counted.
  - The RDKit version is recorded in `eval/environment.json`.
- **Oligomers for fingerprints.** Every repeat unit (training units and held-out units alike) is expanded head to tail into an oligomer with about 12 backbone atoms. The unit's second `*` bonds to the next copy's first `*`, in canonical atom order. The copy count is k = ceil(12 / L), where L is the number of backbone atoms on the shortest path between the two `*`, not counting the `*` atoms themselves. The free ends are capped with hydrogen. Canonical SMILES use `isomericSmiles=False`: the model ignores stereochemistry and tacticity. Morgan fingerprints (radius 2, 2,048 bits) are computed on this oligomer. Length-normalising this way makes `*C*`, `*CC*` and `*CCCC*` the same oligomer.
- **Held-out commodity polymers.** PE, PP, PTFE, PS, PVC, PMMA, PC, PET, PA6 and POM are fixed by the PSMILES in `data/heldout.csv`. A training unit is removed from all splits when:
  - its canonical oligomer equals a held-out unit's canonical oligomer, or
  - its oligomer fingerprint has Tanimoto similarity of at least 0.5 to a held-out unit's.
  The removed list is committed with the split manifest.
- **Split.** Butina clustering on oligomer fingerprints, at a Tanimoto distance cutoff of 0.4. Clusters are shuffled with seed 20261208, then assigned greedily to train / validation / calibration / test until each split holds 70 / 10 / 10 / 10% of the units, balanced by unit count.
  - Validation is used for early stopping and every model choice, for the GNN and for LightGBM alike.
  - Calibration is touched only to compute conformal quantiles.
  - Test is touched once, for the reported numbers.
  - The manifest is committed before training.

## R1: does the encoder learn polymer physics?

- **Targets:** `tg`, `density`, `bulk_modulus`, `thermal_conductivity` and `sp_total` (Hildebrand solubility parameter), all from MD.
- **Metric:** MAE on the test split, per target.
- **Baselines:** (a) the train-split mean; (b) LightGBM on oligomer Morgan fingerprints, default hyperparameters, early stopping on validation.
- **Claim:** the GATv2 encoder has lower test MAE than baseline (b) on at least 3 of the 5 targets. If it fails, LightGBM ships as the property model and the loss is reported.
- **Sim2Real check (reported, not a pass/fail claim).** Experimental Tg comes from the LAMALAB curated set (CC BY 4.0): Gold and Yellow reliability only, 275 polymers. Units whose canonical oligomer matches any unit in the train, validation or calibration splits are removed and counted.
  - We report Spearman ρ between predicted simulated Tg and experimental Tg on the whole remaining set.
  - We also report MAE after a linear map, fitted and tested on a 50/50 split of Butina clusters (same oligomer fingerprints, seed 20261208).

## R2: are the intervals honest?

- **Method:** split conformal prediction on the calibration split at nominal 90%, one absolute-residual quantile per target, applied to the test split.
- **Claim:** empirical test coverage between 87% and 93% for each of the 5 targets.
- **Baseline reported beside it:** v1-style MC dropout (20 passes, mean ± 1.645 σ), with coverage on the same test split.

## R3: does the encoder recover the solubility parameters of plastics it never saw?

A plastic's solubility parameter δ is what plastics engineers use to judge which solvents attack it, the first condition for solvent welding. MD `sp_total` is computed on amorphous cells, so it is compared with literature values for the amorphous state.

- **Reference:** `data/solubility_literature.csv`. It holds the recommended Hildebrand δ (MPa^½) for the ten held-out polymers, mostly from Barton's CRC handbooks, with the cross-source range.
- **Prediction:** the encoder's predicted `sp_total` for each held-out polymer. None of them, nor any unit similar to them, is in any training split.
- **Claims (both must hold):**
  - R3.1: Spearman ρ between predicted and recommended δ is ≥ 0.6 across the ten polymers.
  - R3.2: MAE against the recommended values is lower than the train-split mean predictor's MAE.
- **Also reported:**
  - how many of the ten predictions fall inside the literature range;
  - the same metrics for the LightGBM baseline;
  - PolyOmics' own MD `sp_total` for these polymers where present, as the simulation ceiling.
- **Weld guidance in the demo is a rule, not a claim.** A solvent is suggested when |δ_pred − δ_solvent| ≤ 2 MPa^½ and the polymer is not flagged semicrystalline in `data/heldout.csv`.
  - Solvent δ values come from the Hansen handbook: acetone 20.0, chloroform 19.0, THF 19.4, toluene 18.2.
  - Semicrystalline plastics (PE, PP, PTFE, POM, PET, PA6) get no solvent suggestion.
- PolyOmics' χ files (ML-estimated, `Mean` column) are not used in any claim.

## R4: is there outcome signal in public repair data?

- **Data:** the Open Repair Alliance ORDS v0.3 powered-products export (CC BY-SA 4.0). Rows dated 2026 are dropped.
- **Label:** "fixed at the event". `Fixed` = 1; `Repairable` and `End of life` = 0; `Unknown` is dropped. The claim is about same-event fixes, not long-term repairability.
- **Split:** by event date. Train up to 31 December 2024; test on 2025.
- **Primary model (the claim):** logistic regression on metadata only.
  - Features: product category, plus age band on age in years: [0, 3), [3, 6), [6, 11), [11, 21), 21 and over, and missing.
  - **Claim:** a lower Brier score than the category base rate on the 2025 test set, with a bootstrap 95% interval for the difference that excludes zero.
- **Secondary model (reported, not claimed).** Volunteers often write problem notes after the repair, so the text can leak the outcome.
  - The model adds TF-IDF of the problem text after removing a fixed outcome-word list in `eval/ords_outcome_words.txt`, committed with this file.
  - The vocabulary and weights of the text model are not published.

## R5: can a phone photo become a polymer?

- **Data:** 100 photos of moulded resin markings on household plastics, taken in Harare by the Sozo team. EXIF is stripped before analysis.
- **Labels:** the Science Lead labels the resin family and a human-legibility flag from the marking itself. The labels are committed before any model sees the photos.
- **Method:** Gemini (model id, prompt and temperature 0 committed with the labels) reads the marking. The text maps through `data/resin_codes.csv`.
- **Claim:** the exact resin family on at least 85% of photos flagged legible.
- **Also reported:** the share of photos not legible, and the majority-class baseline.

## What v1.2 does not claim

- No field survival or repair-hold result.
- No measured effect of SozoGraph competence adaptation on real people. The bridge ships with unit tests only.
- No claim about metals, wood, textiles, copolymers, fillers or ageing.

## Changes after registration

Changes made at Gate G1 (8 December 2026), before any model was trained. Run data is in `eval/g1_report.json` and `eval/g1_leakage.json`. Training reads targets from `data/targets.csv.gz`, written by `scripts/make_targets.py` with the shared rules in `lattice/targets.py`. The R1 model must not coalesce the parallel edges that vinyl units produce between head and tail, and must not add self-loops beyond the periodic ones.

1. **Repeat-unit source.** The unit is read from PolyOmics' `smiles_1` column. For 28,159 single-unit rows, `smiles_list` omits the `*` attachment points while `smiles_1` carries them.
2. **One repeat unit.** "Homopolymer" now also requires `smiles_list` to hold a single unit. This drops 47 rows that list two units while `smiles_2` is empty.
3. **Ladder polymers.** 519 rows (472 unique units) have four attachment points. They fail the two-attachment rule and are excluded, as the rule already implied. Valid graphs are 99.59% of single-unit rows. `_parse` also rejects disconnected units; none occur.
4. **A harder test subset, reported alongside the main test.** Butina clustering ties each member to its cluster centre, so two near neighbours can still fall in different splits. In a 2,000-unit sample, 77.6% of test units have a training unit at oligomer Tanimoto ≥ 0.6. Every calibration and test unit's exact nearest-training similarity is stored in the manifest (`nearest_train_sim`). R1 and R2 are also reported on the hard subset: the 1,802 of 8,184 test units with no training unit at Tanimoto ≥ 0.6. On that subset, R2 is a stress test under similarity shift, because the calibration quantiles come from the full calibration split. The R1 claim on the full test split is unchanged; the subset results are reported, not claimed.
5. **Sim2Real set.** Of the 275 Gold and Yellow LAMALAB polymers, 269 parse. 73 match a unit in train, validation or calibration and are removed, as registered. The check runs on the remaining 196: 5 in test and 191 not in PolyOmics.

Change made at Gate G2 (9 December 2026), before any full training run and before the test split was read:

6. **Physical quality rules for targets.** A 3-epoch smoke run on a 3,000-unit slice, reported on validation only, exposed failed simulations in PolyOmics. Examples: Tg up to 1.08 × 10^6 K, density near zero, thermal conductivity of 43 W/m/K. These dominate MAE and the training loss. A value is set to missing, while the unit keeps its split, when:
   - a Tg fit lies outside its own simulated cooling window (`tg_min_temp` to `tg_max_temp`): 1,414 rows;
   - density is below 0.5 g/cm³: 8 rows;
   - bulk modulus is below 0.1 GPa: 1 row;
   - thermal conductivity is above 2 W/m/K: 41 rows.

   `sp_total` needs no rule. Tg values inside their window are kept, however high. The rules are physical and were set from the target distributions, not from any model's error. Counts by split are in `eval/targets_report.json`.

Note at Gate G3 (9 December 2026):

7. **R4 rerun.** The first R4 run stopped with a TypeError in the text-cleaning step of the secondary model. That happened after the primary model was fitted and before any number was printed or saved. The fix changed only that step, and the deterministic script (seed 20261208) was run once more.

Change made at Gate G4 (9 December 2026), before any R5 photo was collected:

8. **R5 collection and inference fixed.**
   - Photos are collected in Sozo Field (sozo-field.web.app), campaign `r5-resin-markings`. Only the Science Lead is enrolled in it. No AI runs on it, labels cannot be edited after submission, and location data is stripped. A pending submission can be withdrawn and resubmitted to correct a labelling mistake before export.
   - The Science Lead's labels are exported (`labels.csv`) and committed as `data/r5/labels.csv` before inference. `scripts/eval_r5.py` stops unless the export matches that file byte for byte, and it scores every committed row whatever its review status. It also reports API errors, and it stops if any photo's bytes differ from the `sha256_stored` recorded at upload.
   - Inference uses `gemini-3.8-flash` at temperature 0 with the JSON schema in `scripts/eval_r5.py` and the prompt in `eval/r5_prompt.txt`, both committed here.
   - The transcribed marking maps to a family through `lattice/sozograph_bridge.family_for_marking` over `data/resin_codes.csv`. Blends, polymers outside the table and a lone triangle 7 map to "Other", as in the labelling brief. An empty or unreadable marking maps to "None". ABS has no single repeat unit, so it maps to a family but not to a Lattice prediction.

Change made on 9 December 2026, before any R6 feature was computed and before any R6 outcome was examined:

9. **R6 registered alongside R5.**
   - **R5 stands as registered** and runs if the labelled photos are in before the freeze. Helpers recruited by the Science Lead may take photos. They consent to CC BY 4.0 publication without their names, and send their photos to her. She labels every photo and uploads it to the `r5-resin-markings` campaign herself. If the photos miss the freeze, R5 is reported as not run.
   - **R6: do plastics carry repair signal across product types?**
     - **Composition data:** `data/product_materials.csv`, compiled before this run from two open-access sources and cited per row. Boudewijn et al. 2022 (Sustainability 14(12):7054, Table 6, CC BY 4.0) and Neve et al. 2025 (Recycling 10(4):148, Table 3).
     - **Category coverage:** composition is assigned only where the printed source category clearly names the ORDS product category:
       - Vacuum
       - Coffee maker
       - Iron
       - Toaster
       - Portable radio (source "Radio")
       - Mobile (source "Cellphone")
       - Printer/scanner
       - Desktop computer
       - Flat screen (LCD TV, LCD monitor, Televisions, Monitors)
       - Toy
       - Small home electrical (source "Small household appliances")

       All other categories are excluded from R6.
     - **Combining sources:** each source row is renormalised over its identified polymers, and the rows for a category are averaged with equal weight. "Styrenics" splits into ABS (the share printed in parentheses) and HIPS/PS (the rest).
     - **Material features:** two features, composition-weighted means of Lattice v1.2 predicted Tg and predicted sp_total. Each family uses one repeat unit:
       - HIPS/PS: PS
       - PA: PA6
       - PP, PE, PC and POM: their own repeat units
       - ABS: 0.55 PS + 0.25 PAN + 0.20 polybutadiene
       - PC/ABS: 0.5 PC + 0.5 ABS
       - PPE/PS: PS (PPE has no PolyOmics-trained check here)
       - Other or unidentified: excluded before renormalising
     - **Outcome:** the R4 label (fixed at the event), over every ORDS v0.3 powered record up to 2025 with a known status in the 11 categories.
     - **Test:** leave one category out. For each held-out category, two logistic regressions are fitted on the other ten categories. The baseline uses age band only (the R4 bands). The material model uses age band plus the two standardised material features. Each predicts the held-out category's records.
     - **Claim:** the material model has a lower record-weighted Brier score than the baseline across held-out categories. The 95% bootstrap interval of the difference, resampling categories 2,000 times with seed 20261208, must exclude zero.
     - **Also reported:**
       - the unweighted mean over categories;
       - each category's result;
       - a permutation control, the same test with material features shuffled across categories, 200 times;
       - all five Lattice properties instead of two;
       - the structural-fault subset: records whose problem text contains any word in `eval/structural_fault_words.txt` (English, German and Dutch words for cracks, casings, hinges, handles, lids, clips and plastic).
     - **Limit:** with 11 categories, R6 can show a direction, not establish a law.

Changes made on 9 December 2026, before any R5 photo was collected and before any R6 run:

10. **R5 answer key moves to verification.** Helpers sign in to Sozo Field with their Google accounts and submit photos to `r5-resin-markings` directly, with their own labels; "Not sure" is allowed. The Science Lead, the only enrolled verifier, records her own reading of every photo (marking, resin family, legible). That reading is locked once saved, and it is exported as `lead_*` columns. `scripts/eval_r5.py` uses those columns as the answer key, excludes and counts unverified photos, and reports how often helpers agreed with her. No AI runs on the campaign.

11. **R6 paused after the pre-run audit; it has not run.** The independent audit found four problems:
    - The citation is wrong: the Boudewijn rows come from Table 7, not Table 6.
    - Two mappings cannot be defended: "Small home electrical" is a residual ORDS bucket, and "Flat screen" pools CRT-era rows.
    - Product complexity confounds the claim, because the PP-rich categories are simple appliances.
    - A naive category bootstrap over 11 correlated folds is anti-conservative.

    R6 will not run as registered in change 9. A redesign will be registered as a new change before any run. Its candidate is a within-category contrast: structural against non-structural faults, with category fixed effects.


Change made at Gate G5 (9 December 2026), after every registered result was published. No model was retrained and no registered number changed:

12. **Fields added to `eval/g2_results.json`.** The G5 audit found two Sim2Real numbers quoted in the model card that sat only in `eval/g2_extra.json`.
    - `sim2real_tg.mean_bias_K` (139.66 K) and `sim2real_tg.unmapped_mae_K` (142.07 K) were recomputed on CPU from the committed `weights/lattice_v1_2_encoder.pt` with the same `sim2real` routine, which now also returns them. The rerun reproduced every existing `sim2real_tg` field: n, Spearman ρ and the mapped MAE to the 6th digit, and n_fit and n_eval exactly.
    - `n_per_target` gives the non-missing target count per target for the test split, the hard subset and the calibration split, counted from `data/targets.csv.gz`.
    - `scripts/evaluate.py` checks all of these fields.

Change made at release (10 December 2026). No model was retrained and no registered number changed:

13. **R5 deferred to 2027, unrun.** No field photos were collected before the v1.2 freeze. R5 has not run and no photo or label exists. The registration stands unchanged: the claim, the Science Lead answer key, the label and photo hash lock and the harness `scripts/eval_r5.py` carry over to the 2027 field study. v1.2.0 is released with R1 to R4 as the complete set of results.
