# NOVA Basket

How far can we trust nutrient-based predictions of food processing, and how can they help improve an open food database?

## Context

The NOVA classification ranks foods from 1 (unprocessed) to 4 (ultra-processed). Open Food Facts computes it from the ingredient list. Among the 507,537 clean French products without a NOVA group, 93% (~473k) have nutrition facts but no recognized ingredients: their processing level is unknown.

## Related work

- Menichetti et al. (2023, *Nature Communications*) showed with FoodProX that nutrient concentrations predict NOVA on US data.
- Arora et al. (2025, arXiv) applied the same idea to the global Open Food Facts database. With LightGBM on 7–8 nutrients, they report ~85% accuracy and an MCC of 0.69, using stratified cross-validation with no grouping of product variants.

## What this project adds

- **Stricter evaluation**: grouped split by product (same name and brand), so that pack sizes never appear in both training and test data; macro F1 and per-class errors instead of accuracy alone; a measurement of what a random split and identical nutrition tables add to the score.
- **Trust in the predictions**: probability calibration, label noise analysis, and selection bias between labeled and unlabeled products.
- **Decisions**: a prioritized list of products for Open Food Facts contributors to complete, and a data quality report of suspicious entries.
- **Focus on France**: nutrients + food category, analysis by brand and retailer.

## Data

- Open Food Facts product database (Parquet export from Hugging Face), filtered to products sold in France.
- Open Prices (to be added later).

| Products                | Count     | Share |
| ----------------------- | --------- | ----- |
| Products sold in France | 1,295,306 | 100%  |
| with a NOVA group       | 343,991   | 27%   |
| without a NOVA group    | 951,315   | 73%   |

NOVA distribution among labeled products:

| NOVA | Meaning                            | Products | Share |
| ---- | ---------------------------------- | -------- | ----- |
| 1    | Unprocessed or minimally processed | 45,402   | 13%   |
| 2    | Processed culinary ingredients     | 27,786   | 8%    |
| 3    | Processed foods                    | 73,409   | 21%   |
| 4    | Ultra-processed foods              | 197,394  | 57%   |

Classes are imbalanced (NOVA 4 is the majority), so models are evaluated with macro F1 rather than accuracy.

## Data cleaning

Rules were defined from a data quality audit (`notebooks/01_eda.ipynb`) and applied by `src/clean.py`:

| Step                              | Products  |
| --------------------------------- | --------- |
| Products sold in France           | 1,295,306 |
| − obsolete or duplicated barcodes | 28        |
| − missing mandatory nutrients     | 462,403   |
| − physically impossible values    | 6,199     |
| − inconsistent energy             | 22,333    |
| = clean products                  | 804,343   |
| of which with a NOVA group        | 296,806   |

Fiber is not mandatory on EU labels: it is kept when available, with a `fiber_missing` flag.

## Feature engineering

Features are built by `src/features.py` and checked by `src/check_features.py` (`reports/features_check.txt`).

**Food category.** A hybrid category (43 values) uses the Open Food Facts sub-group when it has at least 500 products, and the main food group (12 values) otherwise. Beverage sub-groups that encode an ingredient (sweetened, artificially sweetened, unsweetened) are collapsed into "beverages", since NOVA is computed from ingredients.

**Energy shares** are computed from macronutrients, not from declared energy. The shares of energy from fat, carbohydrates and protein are divided by macronutrient energy (9 × fat + 4 × carbohydrates + 4 × protein). A first version divided by declared energy: 13,754 products (1.7%) had shares summing to more than 120%, mainly because of rounding on near-zero energies, polyols in sugar-free confectionery, labeling tolerances and a few data entry errors. Shares now always lie in [0, 1] and sum to 100%. No product was removed.

**Energy gap.** `energy_gap = (declared energy − macronutrient energy) / macronutrient energy`, left empty when macronutrient energy is below 10 kcal. It is positive for alcohol and fiber, negative for polyols, and its extreme values flag suspicious entries for the data quality report.

**Other features.** Two ratios, `sugars_to_carbs` (share of carbohydrates that are sugars) and `satfat_to_fat` (share of fat that is saturated), a `no_salt` flag and the `fiber_missing` flag.

**Product groups.** `group_id` combines the normalized product name and first brand (lowercase, accents and punctuation removed). Records whose name or brand is empty after normalization fall back to their barcode. This gives 735,272 groups; 8.6% of records share their group with at least one other record. Groups are used for the train/test split, so that variants of the same product never appear on both sides.

## Label quality

NOVA labels in Open Food Facts are computed from ingredient lists, which can be incomplete or badly OCR'd. To measure how much this matters, products were grouped by normalized name and brand (`group_id`), and groups whose labeled records disagree were inspected.

- 9.8% of multi-record groups disagree on NOVA, but a manual check of 40 stratified groups shows that most conflicts (60%) are genuine product variants.
- Estimated visible label noise: about 1% of records in multi-record groups (95% bootstrap interval 0.5–1.5%), weighted by conflict type. This is a lower bound: isolated records (85% of labeled products) cannot be checked this way.
- Errors mostly lower NOVA (10 of 12): missing ingredients hide the markers of ultra-processing.
- OFF assigns NOVA 2 from the category when ingredients are missing, so category-based models are compared with nutrient-only models on that class to detect circularity.

Details: `notebooks/02_label_noise.ipynb`, `reports/label_check_verdicts.csv`.

## Evaluation protocol

The full protocol (`docs/evaluation_protocol.md`) was written and committed before any model training. Later changes are never edited into it: they are added as dated entries in its "Changes" section, each saying what changed, why, and that it was decided on the development set without using the test set.

The test set is 20% of the labeled products, built by `src/split.py` with `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` on `group_id`, stratified by NOVA (first fold). No product group appears on both sides. The test barcodes are versioned in `data/splits/test_codes.csv`, so the test set is fixed and public before any result; it is evaluated only once. Summary: `reports/split_summary.txt`.

| Set                            | Products | Groups  |
| ------------------------------ | -------- | ------- |
| Development (cross-validation) | 237,444  | 215,558 |
| Test (held out)                | 59,362   | 53,890  |

NOVA shares are identical in both sets: 13.0% / 4.8% / 21.9% / 60.2% for NOVA 1 / 2 / 3 / 4.

Model selection uses 5-fold grouped cross-validation on the development set (same seed, rows sorted by barcode, `src/cv.py`). Every development product is predicted once, by a model that never saw its group. Macro F1 comes with a 95% interval from a bootstrap on groups (1,000 draws); two models are compared with a paired bootstrap, and X beats Y only if the interval of the difference excludes 0.

## Test results

The test set was evaluated once, on 2026-12-02, by `src/evaluate_test.py --final` at commit `61f0a92`, after every model and rule had been declared in the protocol. The raw report was published unchanged in the next commit: `reports/test_results.txt`. Each model was trained on the whole development set and predicted the 59,362 test products once.

| Model                                          | Macro F1 (95% CI)   | Accuracy | MCC   | Development macro F1 |
| ---------------------------------------------- | ------------------- | -------- | ----- | -------------------- |
| Always NOVA 4                                  | 0.188 (0.187–0.189) | 0.602    | 0.000 | 0.188                |
| Most frequent NOVA of the food group           | 0.439 (0.434–0.446) | 0.625    | 0.262 | 0.438                |
| Most frequent NOVA of the hybrid category      | 0.606 (0.600–0.612) | 0.699    | 0.431 | 0.606                |
| Logistic regression                            | 0.578 (0.573–0.583) | 0.571    | 0.397 | 0.578                |
| LightGBM A_raw (8 nutrients)                   | 0.815 (0.811–0.819) | 0.823    | 0.698 | 0.819                |
| LightGBM A_full (nutrients only)               | 0.823 (0.819–0.827) | 0.831    | 0.710 | 0.825                |
| LightGBM B2_full (nutrients + category)        | 0.846 (0.842–0.849) | 0.847    | 0.736 | 0.846                |
| LightGBM B2_full, recalibrated                 | 0.849 (0.845–0.852) | 0.855    | 0.742 | 0.849                |

**What the test confirms**

- **Development results were not optimistic.** Test scores match cross-validation within 0.004, although hyperparameters had been chosen on the development folds.
- **Nutrients carry most of the signal.** Without any category, the model reaches 0.823, against 0.606 for the best category rule (+0.240 for B2_full over the category baseline, 95% CI +0.234 to +0.246). Adding the category to nutrients brings only +0.023.
- **Not memorization.** On test products whose nutrition table never appears in the development set, macro F1 is 0.769 with nutrients only and 0.804 with the category.
- **Comparison with Arora et al.** With the same 8 nutrients and the same type of model, A_raw reaches an MCC of 0.698 on a held-out, grouped test set, vs 0.69 reported with random cross-validation on global data.
- **Recalibration holds.** On uncertain products, the calibration error falls from 0.119 to 0.026, and log loss from 0.404 to 0.370, with a small gain in macro F1 (+0.003, 95% CI +0.001 to +0.005).

**NOVA 2 circularity check.** Open Food Facts sometimes assigns NOVA 2 from the category when ingredients are missing, so a model using the category could copy that rule. If it did, the gain from the category on NOVA 2 would vanish on products with recognized ingredients, where the rule does not apply. It does not:

| Recall of NOVA 2         | All test products | At least one recognized ingredient |
| ------------------------ | ----------------- | ---------------------------------- |
| A_full (no category)     | 0.893             | 0.896                              |
| B2_full (with category)  | 0.938             | 0.942                              |
| Gain from the category   | +0.045            | +0.046                             |

**Where the model is weaker**

- Products without a food group (`unknown`, 14% of the test set): macro F1 0.748, vs 0.851 for the others.
- By category, the macro F1 declared in the protocol (averaged over the classes present) turned out to be unstable: a class with a handful of products in a category weighs as much as thousands of others, so the score swings with a few errors (cheese: 0.78 on a development fold, 0.51 on the test set). Categories are better read through the gain in accuracy over the category baseline, i.e. over always predicting the most frequent class of the category (B2_full):

| Category          | Test products | Category baseline | B2_full | Gain     |
| ----------------- | ------------- | ----------------- | ------- | -------- |
| Vegetables        | 1,662         | 41.0%             | 84.4%   | +43.4 pt |
| Legumes           | 519           | 39.7%             | 78.8%   | +39.1 pt |
| Cereals           | 2,593         | 56.8%             | 89.0%   | +32.2 pt |
| Cheese            | 2,179         | 72.9%             | 84.3%   | +11.4 pt |
| One-dish meals    | 3,289         | 72.3%             | 75.8%   | +3.5 pt  |
| Biscuits and cakes| 5,084         | 87.0%             | 90.0%   | +3.0 pt  |
| Ice cream         | 971           | 97.4%             | 97.5%   | +0.1 pt  |

The model adds most where categories mix raw and processed products (vegetables, legumes, cereals), and least where a category is almost entirely ultra-processed (ice cream, biscuits) or where the difference is an additive. One-dish meals, the typical case of a cheap vs a deli lasagna, remain the hardest.

**Confident errors.** 920 test products (1.5%) get a probability of at least 0.9 for a class other than their label; for 614 of them, the model predicts NOVA 4 and the label is lower, the direction of the label errors found in the label quality analysis. They are listed in `reports/test_confident_errors.csv` for the manual check of protocol section 8.

## Development results (cross-validation)

These results guided every choice before the test. The hyperparameters were chosen on the same folds; the test evaluation later showed the resulting optimism to be negligible.

### Baselines

`src/baselines.py`, `reports/baselines_cv.txt`

| Baseline                                               | Macro F1 (95% CI)   | Accuracy | MCC   | Log loss |
| ------------------------------------------------------ | ------------------- | -------- | ----- | -------- |
| Always NOVA 4                                          | 0.188               | 0.602    | 0.000 | 1.050    |
| Most frequent NOVA of the food group (12 values)       | 0.438 (0.435–0.441) | 0.624    | 0.261 | 0.849    |
| Most frequent NOVA of the hybrid category (43 values)  | 0.606 (0.603–0.609) | 0.700    | 0.433 | 0.719    |
| Logistic regression (nutrients + computed features)    | 0.578 (0.576–0.581) | 0.570    | 0.397 | 0.908    |

The category baseline is the one to beat: a model is only useful if it separates products *within* a category.

### LightGBM

Tuned once on the full feature set (`src/lgbm_tuning.py`, `reports/lgbm_tuning_cv.txt`): 400 trees, learning rate 0.05, 511 leaves, at least 20 products per leaf, `class_weight="balanced"`. The number of leaves is the only setting that mattered. The same settings are used for all feature sets (`src/lgbm_ablations.py`, `reports/lgbm_ablations_cv.txt`).

| Features                                   | Macro F1 (95% CI)   | Accuracy | MCC   | Log loss |
| ------------------------------------------ | ------------------- | -------- | ----- | -------- |
| A_raw: 8 nutrients + `fiber_missing`       | 0.819 (0.817–0.821) | 0.826    | 0.701 | 0.464    |
| A_full: A_raw + computed features          | 0.825 (0.823–0.827) | 0.833    | 0.710 | 0.453    |
| B1_raw: A_raw + food group                 | 0.839 (0.837–0.841) | 0.840    | 0.724 | 0.428    |
| B1_full: A_full + food group               | 0.843 (0.841–0.845) | 0.845    | 0.730 | 0.420    |
| B2_raw: A_raw + hybrid category            | 0.843 (0.841–0.844) | 0.843    | 0.729 | 0.418    |
| **B2_full: A_full + hybrid category**      | **0.846 (0.845–0.848)** | **0.849** | **0.736** | **0.410** |

Paired comparisons (difference in macro F1, 95% CI):

| Question                                            | Comparison                    | Difference              |
| --------------------------------------------------- | ----------------------------- | ----------------------- |
| Do nutrients add to the category? (key question)    | B2_full vs category baseline  | +0.240 (+0.237 to +0.244) |
| Does LightGBM beat a linear model on nutrients?     | A_full vs logistic regression | +0.247 (+0.244 to +0.249) |
| Does the category add to nutrients?                 | B2_full vs A_full             | +0.022 (+0.020 to +0.023) |
| Fine vs broad category                              | B2_full vs B1_full            | +0.003 (+0.002 to +0.004) |
| Do computed features help?                          | A_full vs A_raw               | +0.006 (+0.005 to +0.007) |

All differences are statistically significant, but with 237,000 products even +0.003 is: what matters is their size. **Nutrients carry most of the signal**: without any category, the model reaches 0.825, far above the category baseline (0.606); adding the category brings only +0.022. Part of that gain is on NOVA 2, which Open Food Facts sometimes assigns from the category itself; the test set includes a circularity check for this class.

### Where the model fails

Per class, for B2_full:

| NOVA | Products | Recall | F1    |
| ---- | -------- | ------ | ----- |
| 1    | 30,871   | 0.891  | 0.858 |
| 2    | 11,457   | 0.931  | 0.920 |
| 3    | 52,104   | 0.714  | 0.719 |
| 4    | 143,012  | 0.882  | 0.888 |

About 70% of all errors are confusions between NOVA 3 and NOVA 4. This is expected: the difference between a processed and an ultra-processed bread is often an additive (an emulsifier, a flavoring) that leaves the nutrition table unchanged. Processing leaves a clear nutritional signature between the extremes, but a weak one at the 3/4 boundary.

### Nutrient twins: learning or recognizing?

`src/check_twins.py`, `reports/nutrient_twins.txt`

21.7% of development products have a *nutrient twin*: a product of another group, often another brand, with exactly the same nutrition table (8 nutrients to 2 decimals) in another fold. They are mostly standard raw products (oils, sugar, honey, eggs, water) and mostly NOVA 1 and 2. When predicting them, the model may simply recognize a table it has seen.

| Model                    | With twin | Without twin | Gap    |
| ------------------------ | --------- | ------------ | ------ |
| Category baseline        | 0.662     | 0.561        | +0.100 |
| Logistic regression      | 0.660     | 0.509        | +0.151 |
| LightGBM A_full          | 0.913     | 0.772        | +0.141 |
| LightGBM B2_full         | 0.922     | 0.806        | +0.115 |

On tables it has never seen, LightGBM still reaches 0.77 (nutrients only) and 0.81 (with category). Its gap is no larger than that of the logistic regression, which cannot memorize exact tables: twins are mostly easier products, not memorized ones. Recall of NOVA 4 is the same with and without a twin (0.882).

### Random vs grouped split

`src/random_split_cv.py`, `reports/random_split_cv.txt`

The same models were evaluated with a random stratified split, as in most published work. Only the folds change.

| Model   | Grouped | Random | Difference              |
| ------- | ------- | ------ | ----------------------- |
| B2_full | 0.846   | 0.849  | +0.002 (+0.001 to +0.003) |
| A_full  | 0.825   | 0.828  | +0.003 (+0.002 to +0.004) |

With a random split, 13.3% of products have a variant of the same product in training. On them, the score rises by about 0.02; on the others, it does not move. The overall effect is negligible here: the main source of optimism is not variants of the same product but identical nutrition tables across brands (previous section), which no split by product can remove.

### Comparison with Arora et al.

The closest model to theirs is A_raw (LightGBM, the same 8 nutrients, no category). It reaches an MCC of 0.701 with a grouped split, vs 0.69 reported by Arora et al. with a random split on global data: the result is reproduced on French data with a stricter evaluation. Accuracy is a little lower (0.826 vs ~0.85) because class weights trade accuracy on NOVA 4 for recall on the rarer classes. Their F1 is not directly comparable: its type is not stated and no per-class result is reported.

### Calibration

`src/calibration.py`, `reports/calibration_cv.txt`

Step 7 uses predicted probabilities, so they must mean what they say: among products given a 0.7 probability of NOVA 4, about 70% should be NOVA 4. With class weights, the raw probabilities are well calibrated where the model is confident, but not where it hesitates: NOVA 1 to 3 are overestimated and NOVA 4 underestimated by up to 15–20 points. The usual prior correction over-corrects. A small multinomial logistic regression fitted on the log-probabilities (cross-fitted: each fold is corrected by a model fitted on the other four) fixes it:

| B2_full                   | Macro F1 | Log loss | Calibration error, all | Calibration error, uncertain products |
| ------------------------- | -------- | -------- | ---------------------- | ------------------------------------- |
| Raw                       | 0.846    | 0.410    | 0.024                  | 0.104                                 |
| Prior correction          | 0.843    | 0.414    | 0.041                  | 0.083                                 |
| Fitted recalibration      | 0.849    | 0.373    | 0.002                  | 0.011                                 |

Calibration error = expected calibration error (ECE); "all" uses the probability of the predicted class, "uncertain" the probability of each class when it lies between 0.1 and 0.9.

![Reliability curves of B2_full](reports/figures/calibration_reliability.png)

## Limitations

- The model is trained on NOVA-labeled products, which are better documented and more popular than the rest of the database. Performance and calibration may be lower on niche or poorly documented products, such as the unlabeled products scored in step 7.
- Fresh meat/fish and alcoholic beverages are under-represented in the labeled data (they often have no ingredient list), so predictions for these categories should be read with caution.
- Products without a name or brand cannot be grouped (their `group_id` is their barcode), so a few variants of the same product may still fall on both sides of the split.
- Additives and sweeteners are invisible in nutrition facts: a diet soda and a bottle of water have the same nutrients but different NOVA groups, and most errors lie at the NOVA 3/4 boundary.
- Hyperparameters were tuned on the same cross-validation folds that are reported; the test set showed the resulting optimism to be negligible (≤ 0.004 in macro F1).
- Results by category rest on small numbers for the rare classes of each category: their macro F1 is unstable, and gains in accuracy over the category baseline are easier to read.

## Project structure

- `src/download.py`: downloads the raw data
- `src/explore.py`: prints the schema of the raw files
- `src/ingest.py`: extracts French products and the useful columns
- `src/audit.py`: data quality audit of labeled products
- `src/clean.py`: applies the cleaning rules
- `src/features.py`: builds the features and `group_id`
- `src/check_features.py`: checks feature ranges and labeled products by category
- `src/split.py`: builds the fixed, grouped and stratified test set
- `src/cv.py`: shared cross-validation tools (development set, folds, out-of-fold predictions, metrics, bootstrap, paired comparisons)
- `src/baselines.py`: baselines in cross-validation
- `src/lgbm_tuning.py`: LightGBM hyperparameter tuning
- `src/lgbm_ablations.py`: LightGBM feature-set ablations, paired comparisons, nutrient-twin segments
- `src/check_twins.py`: products with an identical nutrition table in another fold
- `src/random_split_cv.py`: random vs grouped split
- `src/calibration.py`: reliability curves, calibration error and recalibration
- `src/evaluate_test.py`: final evaluation on the test set (`--final`, run once) and its rehearsal on a development fold (`--dry-run`)
- `notebooks/01_eda.ipynb`: exploratory analysis and cleaning decisions
- `notebooks/02_label_noise.ipynb`: label conflicts, manual check and noise estimate
- `docs/evaluation_protocol.md`: evaluation protocol, written before any model training, with dated changes
- `reports/`: generated reports (schema, audit, cleaning log, feature checks, label check, split summary, cross-validation results, calibration, test results and confident errors) and `reports/figures/`
- `data/`: raw and processed data and out-of-fold predictions (not versioned, rebuilt by the scripts), except `data/splits/test_codes.csv`, which is versioned
- `requirements.txt`: Python dependencies

## How to reproduce

Requires Python 3.14. On Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On macOS or Linux, activate the environment with `source .venv/bin/activate` instead.

Then run, from the repository root (times on a laptop):

```powershell
python src/download.py
python src/ingest.py
python src/clean.py
python src/features.py
python src/check_features.py
python src/split.py             # ~1 min
python src/baselines.py         # ~1 min
python src/lgbm_tuning.py       # ~30 min
python src/lgbm_ablations.py    # ~1 h 30, needs the baselines' predictions
python src/check_twins.py       # ~1 min
python src/random_split_cv.py   # ~20 min, needs the ablations' predictions
python src/calibration.py       # ~2 min, needs the ablations' predictions
python src/evaluate_test.py --dry-run   # ~30 min, rehearsal on a development fold
```

The final evaluation (`python src/evaluate_test.py --final`) was run once, at commit `61f0a92`. It refuses to run if `reports/test_results.txt` exists, if the repository has uncommitted changes or if the commit is not pushed; to reproduce it, move the published report away first.

`src/split.py` checks its result against the versioned `data/splits/test_codes.csv` and stops if the test set would change.