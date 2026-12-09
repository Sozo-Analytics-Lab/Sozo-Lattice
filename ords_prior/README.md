# Repair-outcome prior

`fix_rate_prior.csv`: probability that a powered product is fixed at a repair event, by product category and age band. It is fitted by logistic regression on Open Repair Alliance records with event dates up to 31 December 2024.

Read it with these limits:

- Values come from an additive model (category + age band), not empirical cell rates. Every category therefore shares one age effect. `train_records` shows how much data sits behind each cell; some cells are sparse.
- No intervals are given.
- They describe same-event fixes at community repair events (repair cafés and similar). They say nothing about long-term repairability or field survival.
- On 2025 records the prior barely beats the category average (Brier 0.23820 against 0.23837; see `eval/r4_results.json`). Product category carries almost all of the signal, and age is missing for 66% of 2025 records.

Source: Open Repair Alliance, Open Repair Data Standard v0.3 aggregate export (July 2026), https://github.com/openrepair/data, licensed CC BY-SA 4.0. This folder is a derived work released under the same licence (see `LICENSE` here). The repository's MIT licence does not apply to it.
