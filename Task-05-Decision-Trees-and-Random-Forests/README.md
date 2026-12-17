# Task 5: Decision Trees and Random Forests (Heart Disease)

Classification pipeline comparing single Decision Trees (unpruned vs. depth/leaf-pruned) and Random Forests on the UCI Heart Disease dataset using **Scikit-learn**, **Graphviz**, **Pandas**, **Matplotlib**, and **Seaborn**.

## Workflow Overview

- **Data hygiene:** Audited `heart.csv` (`303` rows, `14` columns, `0` missing values), spotted `1` exact duplicate patient record, and removed it before splitting (`302` unique patients: `164` Heart Disease / `54.3%`, `138` No Disease / `45.7%`) to avoid train/test leakage.
- **Overfitting & pruning study:** Swept `max_depth` from `1` to `12` and evaluated cost-complexity pruning (`ccp_alpha`). An unpruned tree reaches `100.0%` training accuracy (`depth=8`, `41` leaves) while dropping to `72.13%` on the test set (`73.50%` in 5-fold CV). Constraining the tree (`max_depth=3`, `min_samples_leaf=5`) cuts the train-test gap and lifts 5-fold CV accuracy to **`80.11%`** (`ROC-AUC = 0.8213`).
- **Tree visualization & Graphviz export:** Exported the pruned tree to standard Graphviz DOT format ([`plots/decision_tree_pruned.dot`](plots/decision_tree_pruned.dot)) via `export_graphviz` and rendered the tree diagram via `plot_tree`.
- **Random Forest & Out-of-Bag validation:** Trained a `200`-tree `RandomForestClassifier` (both default unpruned and depth-regularized `max_depth=5, min_samples_leaf=3`) with `oob_score=True` (`OOB Accuracy = 84.23%`).
- **Feature importance interpretation:** Contrasted training Gini importance (MDI) against test-set permutation importance (`30` repeats) to avoid high-cardinality bias.

## Model Performance Summary

Evaluated on a stratified 80/20 split (`241` train / `61` test) and 5-fold stratified cross-validation (`n = 302`):

| Model | Train Acc | Test Acc | Test F1 | Test ROC-AUC | 5-Fold CV Acc | 5-Fold CV ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Decision Tree (Unpruned)** | 1.0000 | 0.7213 | 0.7606 | 0.7127 | 0.7350 ± 0.0373 | 0.7327 ± 0.0394 |
| **Decision Tree (Pruned, depth=3)** | 0.8465 | 0.7541 | 0.7826 | 0.8144 | 0.8011 ± 0.0328 | 0.8213 ± 0.0499 |
| **Random Forest (Default, n=200)** | 1.0000 | 0.8033 | 0.8378 | 0.8826 | 0.8177 ± 0.0428 | 0.9099 ± 0.0444 |
| **Random Forest (Tuned, depth=5)** | 0.9295 | **0.8197** | **0.8493** | **0.8972** | **0.8375 ± 0.0458** | **0.9113 ± 0.0484** |

## Key Takeaways

1. **Pruning fixes single-tree memorization:** Letting a single tree grow unrestricted (`41` leaves) memorizes noise (`100%` train vs. `72.1%` test). Capping depth at `3` with `min_samples_leaf=5` reduces the tree to `8` leaves, improves CV accuracy by `+6.6` percentage points (`73.5%` → `80.1%`), and yields clear clinical decision rules rooted at chest pain type (`cp <= 0.5`).
2. **Bagging + feature subsampling boosts generalization:** Averaging `200` regularized trees cuts false negatives on the test set from `6` (single trees) down to **`2`** (`93.9%` Recall for Heart Disease) and raises 5-fold CV ROC-AUC from `0.8213` to **`0.9113`**.
3. **MDI vs. Permutation Importance:** Gini MDI ranks `cp` (`0.198`), `thal` (`0.148`), `oldpeak` (`0.116`), `thalach` (`0.103`), and `ca` (`0.102`) highest. On the held-out test set, permutation importance shows **`ca`** (fluoroscopy-colored major vessels) causes the steepest accuracy drop (`0.108 ± 0.039`), followed by `cp` (`0.030`) and `exang` (`0.024`).

## Visual Results

### Overfitting & Cost-Complexity Pruning

![Overfitting and Pruning](plots/02_overfitting_and_pruning.png)

### Pruned Decision Tree Structure (`max_depth=3`)

![Pruned Decision Tree](plots/03_decision_tree_visualization.png)

### ROC Curves & Confusion Matrices

![Model Comparison and ROC](plots/04_model_comparison_and_roc.png)

### Gini MDI vs. Permutation Feature Importance

![Feature Importances](plots/05_feature_importance.png)

### 5-Fold Stratified CV & Out-of-Bag Convergence

![Cross-Validation and OOB](plots/06_cross_validation_and_oob.png)

## Repository Structure

```text
Task-05-Decision-Trees-and-Random-Forests/
├── data/
│   └── heart.csv                                # UCI Heart Disease dataset
├── notebooks/
│   └── heart_disease_trees_and_forests.ipynb    # Executed walkthrough notebook
├── plots/
│   ├── 01_eda_heart_disease.png
│   ├── 02_overfitting_and_pruning.png
│   ├── 03_decision_tree_visualization.png
│   ├── 04_model_comparison_and_roc.png
│   ├── 05_feature_importance.png
│   ├── 06_cross_validation_and_oob.png
│   └── decision_tree_pruned.dot                 # Graphviz DOT export
├── tree_models.py                               # End-to-end training, CV & plot script
├── interview_questions.md                       # Answers to Task 5 interview questions
├── requirements.txt
└── README.md
```

## How to Run

```bash
pip install -r requirements.txt
python tree_models.py
```

To inspect the interactive walkthrough with inline outputs, open `notebooks/heart_disease_trees_and_forests.ipynb` in Jupyter or VS Code.
