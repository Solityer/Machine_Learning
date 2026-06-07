"""
random_forest.py
================
From-scratch implementation of a Random Forest classifier.

Design decisions:
- Standard bootstrap sampling (sampling n samples with replacement).
- Class imbalance is handled via BALANCED CLASS WEIGHTS in the Gini criterion:
  w_k = n_total / (2 * n_class_k)  for k in {0, 1}
  This up-weights the minority (positive) class without changing the
  bootstrap distribution, so OOB error remains a valid model-selection signal.
- Each tree uses only a random subset of features at each split node
  (controlled by max_features – passed to DecisionTreeClassifierFromScratch).
- OOB (Out-of-Bag) error: the ~36.8% of training samples not selected by a
  given bootstrap are used to estimate generalisation error without a
  separate validation set.
- Feature importances: average of per-tree Gini-based importances.

Note: sklearn's RandomForestClassifier / DecisionTreeClassifier are NOT used.
"""

import numpy as np
from typing import Optional, List, Dict, Any
from .decision_tree import DecisionTreeClassifierFromScratch


class RandomForestClassifierFromScratch:
    """
    Random Forest binary classifier built from scratch.

    Parameters
    ----------
    n_estimators : int
        Number of decision trees.
    max_depth : int or None
        Maximum depth of each tree.
    min_samples_split : int
        Minimum samples to split an internal node.
    min_samples_leaf : int
        Minimum samples at a leaf node.
    min_impurity_decrease : float
        Minimum Gini gain to perform a split.
    max_features : "sqrt", "log2", int, float, or None
        Features to consider per node split (passed to each tree).
    class_weight : "balanced" or None
        "balanced" → compute balanced sample weights automatically.
        None       → uniform weights (no class-weight adjustment).
    random_state : int or None
        Master seed; each tree gets a derived seed for reproducibility.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: Optional[int] = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        min_impurity_decrease: float = 0.0,
        max_features="sqrt",
        class_weight: Optional[str] = "balanced",
        random_state: Optional[int] = None,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_impurity_decrease = min_impurity_decrease
        self.max_features = max_features
        self.class_weight = class_weight
        self.random_state = random_state

        # Fitted attributes
        self.trees_: List[DecisionTreeClassifierFromScratch] = []
        self.oob_indices_: List[np.ndarray] = []  # OOB sample indices per tree
        self.oob_error_: Optional[float] = None
        self.feature_importances_: Optional[np.ndarray] = None
        self._class_weights: Optional[Dict[int, float]] = None
        self._n_train: int = 0

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestClassifierFromScratch":
        """
        Fit the random forest on training data.

        Steps
        -----
        1. Compute balanced class weights (if class_weight="balanced").
        2. For each tree:
           a. Draw a bootstrap sample (standard: n samples with replacement).
           b. Record OOB indices.
           c. Train a DecisionTree on the bootstrap sample with sample weights.
        3. Aggregate OOB predictions across trees → OOB error.
        4. Average per-tree feature importances.
        """
        n_train, n_features = X.shape
        self._n_train = n_train
        rng = np.random.RandomState(self.random_state)

        # ---- Compute sample weights ----
        sample_weight_full = self._compute_sample_weights(y)

        # ---- Storage for OOB aggregation ----
        # oob_prob_sum[i] accumulates predicted probability vectors for sample i
        oob_prob_sum = np.zeros((n_train, 2), dtype=np.float64)
        oob_count = np.zeros(n_train, dtype=np.int32)

        # ---- Aggregate feature importances ----
        feat_imp_sum = np.zeros(n_features, dtype=np.float64)

        self.trees_ = []
        self.oob_indices_ = []

        for t in range(self.n_estimators):
            tree_seed = int(rng.randint(0, 2**31 - 1))

            # ---- Bootstrap sampling ----
            bootstrap_idx, oob_idx = self._bootstrap_sample(n_train, rng)

            X_boot = X[bootstrap_idx]
            y_boot = y[bootstrap_idx]
            sw_boot = sample_weight_full[bootstrap_idx]

            # ---- Train tree ----
            tree = DecisionTreeClassifierFromScratch(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                min_impurity_decrease=self.min_impurity_decrease,
                max_features=self.max_features,
                random_state=tree_seed,
            )
            tree.fit(X_boot, y_boot, sample_weight=sw_boot)

            # ---- OOB predictions ----
            if len(oob_idx) > 0:
                oob_proba = tree.predict_proba(X[oob_idx])  # (|oob|, 2)
                oob_prob_sum[oob_idx] += oob_proba
                oob_count[oob_idx] += 1

            # ---- Accumulate feature importances ----
            feat_imp_sum += tree.feature_importances_

            self.trees_.append(tree)
            self.oob_indices_.append(oob_idx)

            if (t + 1) % 10 == 0 or (t + 1) == self.n_estimators:
                print(f"  [RF] Tree {t+1:>3d}/{self.n_estimators} trained  "
                      f"(depth={tree.get_depth()}, leaves={tree.count_leaves()}, "
                      f"oob_n={len(oob_idx)})")

        # ---- Compute OOB error ----
        self.oob_error_ = self.compute_oob_error(y, oob_prob_sum, oob_count)

        # ---- Average feature importances ----
        self.feature_importances_ = feat_imp_sum / self.n_estimators

        return self

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Return average predicted probabilities across all trees.
        Shape: (n_samples, 2). Column 1 = P(class=1).
        """
        proba_sum = np.zeros((len(X), 2), dtype=np.float64)
        for tree in self.trees_:
            proba_sum += tree.predict_proba(X)
        return proba_sum / self.n_estimators

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return predicted class labels (0 or 1) via majority vote."""
        avg_proba = self.predict_proba(X)
        return np.argmax(avg_proba, axis=1).astype(int)

    # ------------------------------------------------------------------
    # OOB error
    # ------------------------------------------------------------------

    def compute_oob_error(
        self,
        y_train: np.ndarray,
        oob_prob_sum: np.ndarray,
        oob_count: np.ndarray,
    ) -> float:
        """
        Compute OOB error from accumulated OOB probability sums.

        Samples that were never OOB (oob_count == 0) are excluded.

        OOB error = 1 - accuracy of majority-vote OOB predictions.
        """
        valid = oob_count > 0
        if not np.any(valid):
            print("[RF] Warning: No OOB samples found.")
            return float("nan")

        n_valid = int(np.sum(valid))
        # Average probability for each OOB sample
        avg_proba = oob_prob_sum[valid] / oob_count[valid, np.newaxis]
        oob_pred = np.argmax(avg_proba, axis=1)
        oob_accuracy = float(np.mean(oob_pred == y_train[valid]))
        oob_error = 1.0 - oob_accuracy

        print(f"  [RF] OOB: {n_valid}/{len(y_train)} samples evaluated, "
              f"OOB error = {oob_error:.6f} (OOB accuracy = {oob_accuracy:.6f})")
        return oob_error

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _bootstrap_sample(
        self,
        n: int,
        rng: np.random.RandomState,
    ):
        """
        Standard bootstrap: draw n samples with replacement.
        OOB samples = unique indices NOT selected.
        Expected OOB fraction ≈ 1 - (1 - 1/n)^n ≈ 36.8%.
        """
        bootstrap_idx = rng.choice(n, size=n, replace=True)
        # np.setdiff1d gives unique indices not in bootstrap
        oob_idx = np.setdiff1d(np.arange(n), bootstrap_idx)
        return bootstrap_idx, oob_idx

    def _compute_sample_weights(self, y: np.ndarray) -> np.ndarray:
        """
        Compute per-sample weights for class-balanced Gini criterion.

        With class_weight="balanced":
            w_k = n_total / (2 * n_class_k)
        This gives equal total weight to each class, so the Gini criterion
        treats each class symmetrically even when n_class_0 >> n_class_1.

        With class_weight=None: uniform weights (all 1.0).
        """
        n_total = len(y)
        sample_weight = np.ones(n_total, dtype=np.float64)

        if self.class_weight == "balanced":
            classes, counts = np.unique(y, return_counts=True)
            self._class_weights = {}
            for cls, cnt in zip(classes, counts):
                w = n_total / (2.0 * cnt)
                self._class_weights[int(cls)] = w
                sample_weight[y == cls] = w
            print(f"  [RF] Balanced class weights: "
                  f"{self._class_weights}  "
                  f"(handles class imbalance in Gini criterion)")
        else:
            self._class_weights = {0: 1.0, 1: 1.0}

        return sample_weight

    def get_params(self) -> Dict[str, Any]:
        """Return model parameters as a dict."""
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
            "min_samples_leaf": self.min_samples_leaf,
            "min_impurity_decrease": self.min_impurity_decrease,
            "max_features": self.max_features,
            "class_weight": self.class_weight,
            "random_state": self.random_state,
        }
