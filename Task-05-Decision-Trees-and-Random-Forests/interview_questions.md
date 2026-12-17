# Task 5: Decision Trees and Random Forests — Interview Notes

Short, practical answers to the Task 5 interview questions, grounded in the Heart Disease classification experiments in this repository.

### 1. How does a decision tree work?
A decision tree splits the feature space recursively using simple axis-aligned threshold rules (for example, `cp <= 0.5`, then `oldpeak <= 0.7`).
- At each internal node, CART searches across features and thresholds to pick the split that produces the purest child nodes (lowest weighted impurity).
- Splitting continues until a stopping rule triggers (`max_depth`, `min_samples_leaf`, `min_samples_split`, or pure leaves).
- At inference time, a new patient record follows the matching `True`/`False` branches down to a leaf, which predicts either the majority class (classification) or the mean target value of samples in that leaf (regression).

### 2. What is entropy and information gain?
- **Entropy** measures disorder or class uncertainty in a node $S$:
  $$H(S) = -\sum_{c} p_c \log_2(p_c)$$
  It is `0` when all samples belong to one class and reaches `1.0` for a 50/50 binary split.
- **Information Gain** is how much entropy drops after splitting node $S$ into child nodes $S_L, S_R$:
  $$\text{IG}(S, \text{split}) = H(S) - \left(\frac{|S_L|}{|S|} H(S_L) + \frac{|S_R|}{|S|} H(S_R)\right)$$
- Scikit-learn supports both `"gini"` (default, faster since it avoids logarithms) and `"entropy"` / `"log_loss"`. In practice, both usually produce very similar splits.

### 3. How is a random forest better than a single tree?
A single unpruned decision tree is a **high-variance** learner: a small change in the training sample can flip an early split and reshape the entire tree.
- Here, an unpruned tree memorized `100.0%` of the training set (`depth=8`, `41` leaves) but fell to `72.13%` on the test set (`0.7350 ± 0.0373` in 5-fold CV, `ROC-AUC = 0.7327`).
- A **Random Forest** trains `200` trees on different bootstrap samples and only considers a random subset of $\sqrt{p}$ features at each split, which decorrelates the trees.
- Averaging predictions across those decorrelated trees sharply cuts variance: the tuned Random Forest reached **`81.97%` test accuracy** (`ROC-AUC = 0.8972`) and **`83.75% ± 4.58%` 5-fold CV accuracy** (`ROC-AUC = 0.9113`).

### 4. What is overfitting and how do you prevent it?
Overfitting happens when a model captures noise or rare quirks in the training sample instead of the true underlying pattern, causing a wide gap between training and validation scores.
- **Pre-pruning (early stopping):** Constrain tree complexity during training using `max_depth` (here `max_depth=3` raised 5-fold CV accuracy from `73.50%` to `79.44%`), `min_samples_leaf` (e.g., `5` lifted CV accuracy further to `80.11%`), or `min_samples_split`.
- **Post-pruning (cost-complexity pruning):** Grow the full tree and prune weak branches via `ccp_alpha` guided by cross-validation (best CV alpha here was `0.02209`).
- **Ensembling:** Use bagging / Random Forests so individual overfit errors cancel out when averaged.

### 5. What is bagging?
**Bagging** (Bootstrap Aggregating) trains multiple copies of the same base estimator independently in parallel on different **bootstrap samples** (random draws with replacement of size $N$ from the training set).
- Each bootstrap sample includes roughly `63.2%` of unique training rows, leaving ~`36.8%` as **Out-of-Bag (OOB)** samples that act as a built-in validation check (`OOB accuracy = 84.23%` for our tuned Random Forest).
- Random Forest extends standard bagging by also subsampling features at every split (`max_features="sqrt"`), preventing one dominant predictor like `cp` from making all trees look alike.

### 6. How do you visualize a decision tree?
Two clean options in Python/Scikit-learn:
1. **Graphviz (`export_graphviz`):** Exports the tree into standard `.dot` graph syntax (`plots/decision_tree_pruned.dot`), which `graphviz.Source` can render directly inside a notebook or export to PNG/SVG via the `dot` CLI.
2. **Matplotlib (`sklearn.tree.plot_tree`):** Renders the tree directly onto a Matplotlib figure (`plots/03_decision_tree_visualization.png`) without requiring a separate system binary, showing split conditions, Gini impurity, sample counts, and class distributions at every node.

### 7. How do you interpret feature importance?
- **Gini / Mean Decrease in Impurity (MDI):** Sums the weighted impurity reductions contributed by each feature across all splits in the forest. In our tuned Random Forest, `cp` (`0.1984`), `thal` (`0.1479`), `oldpeak` (`0.1157`), `thalach` (`0.1031`), and `ca` (`0.1021`) hold the largest shares.
- **Caveat:** MDI is computed on training splits and tends to favor continuous or high-cardinality features (such as `chol` or `thalach`) over binary/low-cardinality predictors.
- **Permutation Importance:** Shuffles one feature at a time on the held-out test set and measures the drop in accuracy. On the test set, **`ca`** (fluoroscopy-colored major vessels) caused the largest drop (`0.1077 ± 0.0390`), followed by `cp` (`0.0295`) and `exang` (`0.0240`), confirming which predictors generalize best out-of-sample.

### 8. What are the pros and cons of random forests?
**Pros:**
- Strong out-of-the-box accuracy on tabular data with minimal hyperparameter tuning.
- Handles non-linear interactions and mixed feature scales without requiring normalization or standardization.
- Resistant to overfitting compared to single unpruned trees, and provides free Out-of-Bag validation plus feature importance estimates.

**Cons:**
- Loses the clear rule-by-rule interpretability of a single shallow decision tree.
- Larger memory footprint and slower inference when deploying hundreds of trees.
- Cannot extrapolate beyond the target range seen in training (especially noticeable in `RandomForestRegressor`), and can be outperformed by gradient boosting (XGBoost/LightGBM) on structured tabular benchmarks.
