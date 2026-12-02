# Evaluation protocol

Written before any model is trained. Any later change to this protocol is recorded in the "Changes" section at the end, with its date and reason.

## 1. Population

- Clean French products with a NOVA group: **296,806 products** (`features.parquet`, `nova_group` not null).
- Unlabeled products are never used for training or evaluation. They are only scored at the end (step 7).
- Labels are used as they are. With visible noise of about 1% (see `notebooks/02_label_noise.ipynb`), no record is relabeled or removed before training.

## 2. Split

**Unit of split: `group_id`.** All records of the same product (same normalized name and first brand) fall on the same side, so that pack sizes and duplicates never appear in both training and test data.

**Final test set.**
- 20% of labeled records, drawn with `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` on `group_id`, stratified by NOVA group; the first fold is the test set.
- The list of test barcodes is written to `data/splits/test_codes.csv` by `src/split.py`, and a summary (size, NOVA distribution, number of groups) to `reports/split_summary.txt`.
- The test set is evaluated **once**, at the end, for all models declared in section 4. No choice (features, hyperparameters, thresholds, models) is made after seeing test results.

**Development set (remaining 80%).**
- 5-fold `StratifiedGroupKFold` on `group_id` (random_state = 42), used for model selection and hyperparameter tuning.
- Every preprocessing step that learns from data (scaling, category baseline, encoders, class weights) is fitted on the training folds only.

## 3. Metrics

| Role | Metric | Why |
|---|---|---|
| **Primary** | Macro F1 | Classes are imbalanced (NOVA 4 = 57% of labeled products, NOVA 2 = 5%); macro F1 gives each class the same weight. |
| Secondary | F1 and recall per class, especially recall of NOVA 4 | The use case is detecting ultra-processed products. |
| Secondary | Confusion matrix, with focus on NOVA 3 vs 4 | 59% of label conflicts are 3 vs 4: expected main source of error. |
| Comparison | MCC and accuracy | Reported by Arora et al. (MCC 0.69, F1 0.84), so needed for comparison. |
| Calibration | Log loss, Brier score, reliability curve | Step 7 uses predicted probabilities, which must mean what they say. |

**Uncertainty.** Test metrics are reported with 95% confidence intervals from a bootstrap that resamples **groups**, not records (1,000 resamples). Differences between two models are tested with a paired bootstrap on the same resamples.

**Decision rule.** Model X is said to beat model Y if the 95% interval of the difference in macro F1 excludes 0. Otherwise the simpler model is preferred.

## 4. Models compared

All models below are declared now and evaluated on the test set at the end.

**Baselines**
1. Majority class (always NOVA 4).
2. Most frequent NOVA of the hybrid category, learned on the training data. Strong baseline: several categories are almost deterministic (water, eggs, ice cream, pastries).
3. Multinomial logistic regression on nutrients (standardized).

**Main model: LightGBM**, with class weights inversely proportional to class frequency, tuned by grouped cross-validation on the development set.

**Feature sets (ablations)**
- **A**: nutrients only.
- **B1**: A + main food group (12 values).
- **B2**: A + hybrid category (43 values).
- Each with and without computed features (energy shares, ratios, `energy_gap`, flags).

The key question is what nutrients add beyond the category: B2 is compared with baseline 2, and A with B1/B2.

## 5. Random vs grouped split

To measure how much a random split overstates performance (the method used by Arora et al.), the final LightGBM is also evaluated with a 5-fold **random** stratified split on the development set. The gap between random and grouped macro F1 estimates the leakage between variants of the same product. This comparison uses the development set only, so the test set remains untouched.

## 6. Test segments reported separately

The model is trained once on the whole development set and predicts the whole test set. Segments are filters applied to these test predictions afterwards: no product is removed and no model is retrained.

- Products without a food group (`unknown`, 45% of clean products).
- Each hybrid category with at least 200 labeled test records.
- NOVA 2, with a **circularity check**: performance of A vs B1/B2 on NOVA 2, computed on all test records and on test records with at least one recognized ingredient. Open Food Facts assigns NOVA 2 from the category when ingredients are missing, so a category-based model could learn that rule rather than a nutrient signal.

## 7. Leakage and circularity safeguards

- **No ingredients or additives as features.** They are the inputs of the NOVA rules, so a model using them would reproduce the rules rather than test whether nutrients carry a signal of processing. They may only appear in a separate, clearly labeled comparison. The number of recognized ingredients is used only to define the test segments of section 6.
- **No cleaning of the test set after the fact.** Products are not removed or relabeled because the model gets them wrong, even when the label looks wrong (label noise is about 1% and biased downward). Suspected label errors are documented separately (section 8), and test metrics are always reported on the full test set.

## 8. After the test evaluation

- Confident errors (predicted probability ≥ 0.9 for a class different from the label) are sampled and checked manually, to separate model errors from label errors. Given that errors lower NOVA (10 of 12 in the manual check), confident "NOVA 4 predicted, lower label" cases are checked first.
- Findings feed step 7 (interpretation and trust) and step 8 (decisions for Open Food Facts).

## Changes

**2026-11-30 — clarifications and one added baseline.** Decided after running the baselines in cross-validation on the development set; the test set was not used.

1. **Added baseline: most frequent NOVA of the main food group (12 values).** It holds the same category information as ablation B1, so B1 can be compared with it as B2 is compared with the hybrid-category baseline. It adds a comparison and changes none of the existing ones. It is evaluated on the test set at the end with the other declared models.
2. **Logistic regression baseline: inputs and weights made explicit.** Inputs are the nutrients and the computed features (the inputs of ablation A with computed features). Missing values are imputed with the training-fold median, with missing-value indicators, then standardized. Class weights are inversely proportional to class frequency (`class_weight="balanced"`). Reason: same inputs and same class weighting as the main model, so that the comparison with LightGBM isolates the effect of the model. The baseline was run with these settings only; no other setting was tried.
3. **Development folds made explicit:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` on `group_id`, with rows sorted by barcode before splitting so that the folds are reproducible (`src/cv.py`).
4. **Correction of a figure in section 3:** among the 296,806 clean labeled products, NOVA 4 is 60%, not 57% (the share among all labeled French products before cleaning). NOVA 2 is 5%. The reasoning is unchanged.

**2026-12-01 — tuned hyperparameters and nutrient-twin segment.** Decided on the development set; the test set was not used.

1. **LightGBM hyperparameters.** Chosen by grouped cross-validation on B2_full (`src/lgbm_tuning.py`, `reports/lgbm_tuning_cv.txt`) among 9 settings: 400 trees, learning rate 0.05, 511 leaves, at least 20 products per leaf. The grid was extended once (255 and 511 leaves) because the first best setting was at its edge. The score was still rising slightly at 511 leaves (+0.006 over 255 leaves); the grid stops there because of computing cost. The same hyperparameters are used for all ablations, so that they differ only in their features.
2. **New segment (section 6): products with and without a nutrient twin.** A twin is a product of another group with exactly the same nutrition table (the 8 nutrients rounded to 2 decimals). 22% of development products have a twin seen in training, mostly standard raw products (oils, sugar, honey, eggs, water) and mostly NOVA 1 and 2 (`src/check_twins.py`, `reports/nutrient_twins.txt`). On the test set, a product is in the "twin" segment if its nutrition table appears in the development set. Reason: separate what the model learns from what it can simply recognize.

**2026-12-02 — random vs grouped split: one model added.** Decided on the development set, before running the comparison; the test set was not used.

1. **Section 5 is run for two models: `lgbm_B2_full` (the final model, as declared) and `lgbm_A_full` (nutrients only).** Reason: the nutrient-only models of Arora et al. use no food category, so A_full is the fairer point of comparison with their results on a random split. Both models use the tuned hyperparameters of the 2026-12-01 entry; only the folds differ. Random folds: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, stratified by NOVA, groups ignored, so that the two splits differ only in the grouping. Script: `src/random_split_cv.py`; results for both models: `reports/random_split_cv.txt`. The decision to include A_full was taken before the run; this entry was written after it.

**2026-12-02 — probability calibration.** Decided after measuring calibration on the development set (`src/calibration.py`, `reports/calibration_cv.txt`, `reports/figures/calibration_reliability.png`); the test set was not used.

1. **Finding.** With `class_weight="balanced"`, the LightGBM probabilities are well calibrated where the model is confident, but not where it hesitates: for products whose probability of a class is between 0.1 and 0.9, NOVA 1 to 3 are overestimated and NOVA 4 is underestimated, by up to 15 to 20 points. Summary metrics hide this because most products have probabilities close to 0 or 1. The theoretical prior correction (multiplying each probability by the share of its class, then renormalizing) overcorrects and is not used.
2. **Added: a fitted recalibration step.** For each LightGBM model, a multinomial logistic regression on the 4 log-probabilities (20 parameters) is fitted on the out-of-fold predictions of the development set, then applied once to that model's test predictions. On the development set, cross-fitted (the corrector of each fold is fitted on the other 4 folds), it reduces the calibration error on uncertain products from 0.104 to 0.011 for B2_full, without lowering macro F1 (0.846 before, 0.849 after).
3. **Test reporting.** Both versions, raw and recalibrated, are reported on the test set for all classification and calibration metrics; no choice between them is made after seeing test results. Step 7 uses the recalibrated probabilities.
4. **Known limitation.** The final model is trained on the whole development set, while the corrector is fitted on predictions of models trained on 80% of it; the test set measures whether the correction still holds.

**2026-12-02 — test evaluation script and segment metric.** Decided before the test evaluation; the test set was not used.

1. **Script.** The test set is evaluated by `src/evaluate_test.py --final`. It refuses to run if the test report already exists, if the repository has uncommitted changes, or if the current commit has not been pushed, and it records the commit hash in the report, so that the evaluated code is the code published on GitHub. A `--dry-run` mode runs the same code on development fold 0 (models trained on folds 1–4) to check it before the one-time run; it uses no test products.
2. **Metric for segments.** In segments, macro F1 is averaged over the classes present in the segment, and accuracy is reported next to it. Reason: a class absent from a segment has no F1 and would count as 0, so a perfect model on a segment with two classes would score 0.5. Overall test metrics keep the 4-class macro F1 of section 3; the comparison with and without a twin also uses it, since both segments contain all 4 classes.
3. **Models shown in segments:** the category baseline, A_full, B1_full, B2_full and the recalibrated B2_full. **Circularity check (section 6):** NOVA 2 recall and F1 of the six LightGBM feature sets, on all test products and on those with at least one recognized ingredient.
4. **Confident errors (section 8)** are taken from the recalibrated B2_full probabilities (≥ 0.9 for a class other than the label), since these are the probabilities for which 0.9 is meant to be read as 90%.
5. **Category segments** use the original category labels, so a category absent from the development set is still counted; the threshold of 200 applies to the number of test products.