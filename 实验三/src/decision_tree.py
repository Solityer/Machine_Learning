"""
decision_tree.py
================
From-scratch implementation of a binary CART Decision Tree classifier.

Features:
- Gini impurity criterion (vectorised with NumPy for speed)
- Support for numerical features (thresholds via sorted unique values)
- One-hot encoded binary features handled identically to numerical ones
- Optional sample_weight for class-weighted Gini (handles class imbalance)
- Parameters: max_depth, min_samples_split, min_samples_leaf,
              min_impurity_decrease, max_features
- Node stores: split feature, threshold, class probabilities, predicted class
- Feature importance tracking (Gini-based)

Note: sklearn's DecisionTreeClassifier / RandomForestClassifier are NOT used
for training.
"""

import numpy as np
from typing import Optional


# ---------------------------------------------------------------------------
# Node data structure
# ---------------------------------------------------------------------------

class _Node:
    """A node in the decision tree."""
    __slots__ = [
        "feature_idx",   # index of feature to split on (None for leaf)
        "threshold",     # split threshold (feature <= threshold → left)
        "left",          # left child _Node
        "right",         # right child _Node
        "value",         # predicted class (int): majority weighted class
        "proba",         # np.ndarray [P(class=0), P(class=1)] at this node
        "n_samples",     # number of samples reaching this node
        "impurity",      # Gini impurity at this node
        "depth",         # depth of this node in the tree
    ]

    def __init__(self):
        self.feature_idx = None
        self.threshold = None
        self.left = None
        self.right = None
        self.value = 0
        self.proba = np.array([0.5, 0.5])
        self.n_samples = 0
        self.impurity = 0.0
        self.depth = 0


# ---------------------------------------------------------------------------
# Decision Tree
# ---------------------------------------------------------------------------

class DecisionTreeClassifierFromScratch:
    """
    Binary CART Decision Tree (Gini impurity).

    Parameters
    ----------
    max_depth : int or None
        Maximum tree depth. None means unlimited.
    min_samples_split : int
        Minimum number of samples required to split a node.
    min_samples_leaf : int
        Minimum number of samples required in each leaf after a split.
    min_impurity_decrease : float
        Minimum Gini gain required to perform a split.
    max_features : int, float, "sqrt", "log2", or None
        Number of features to consider at each split:
        - None  : all features
        - "sqrt": sqrt(n_features)
        - "log2": log2(n_features)
        - int   : exact number
        - float : fraction of n_features
    random_state : int or None
    """

    def __init__(
        self,
        max_depth: Optional[int] = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        min_impurity_decrease: float = 0.0,
        max_features=None,
        random_state: Optional[int] = None,
    ):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_impurity_decrease = min_impurity_decrease
        self.max_features = max_features
        self.random_state = random_state

        self.root_: Optional[_Node] = None
        self.n_features_: int = 0
        self.feature_importances_: Optional[np.ndarray] = None
        self._rng = np.random.RandomState(random_state)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "DecisionTreeClassifierFromScratch":
        """
        Fit the tree to training data.

        Parameters
        ----------
        X : (n_samples, n_features) float array
        y : (n_samples,) int array  (binary: 0 or 1)
        sample_weight : (n_samples,) float array or None
            Per-sample weights for weighted Gini computation.
            Used for class-weighted training to handle imbalance.
        """
        self.n_features_ = X.shape[1]
        self.feature_importances_ = np.zeros(self.n_features_, dtype=np.float64)

        if sample_weight is None:
            sample_weight = np.ones(len(y), dtype=np.float64)
        else:
            sample_weight = np.asarray(sample_weight, dtype=np.float64).copy()

        self.root_ = self._build_tree(X, y, sample_weight, depth=0)

        # Normalise feature importances
        total_imp = self.feature_importances_.sum()
        if total_imp > 0:
            self.feature_importances_ /= total_imp

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return predicted class labels (0 or 1) for each sample."""
        return np.array([self._predict_one(x, self.root_) for x in X], dtype=int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Return probability estimates for each sample.
        Shape: (n_samples, 2) where column 1 = P(class=1).
        """
        return np.array(
            [self._proba_one(x, self.root_) for x in X], dtype=np.float64
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _resolve_max_features(self, n_features: int) -> int:
        """Compute actual number of features to consider at each split."""
        mf = self.max_features
        if mf is None:
            return n_features
        if mf == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if mf == "log2":
            return max(1, int(np.log2(n_features)))
        if isinstance(mf, float) and 0.0 < mf <= 1.0:
            return max(1, int(mf * n_features))
        if isinstance(mf, int):
            return max(1, min(mf, n_features))
        raise ValueError(f"Unsupported max_features value: {mf!r}")

    @staticmethod
    def _gini_from_weights(w0: float, w1: float) -> float:
        """Compute Gini impurity given weighted class totals."""
        total = w0 + w1
        if total <= 0:
            return 0.0
        p0, p1 = w0 / total, w1 / total
        return 1.0 - p0 * p0 - p1 * p1

    def _best_split(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_indices: np.ndarray,
        sample_weight: np.ndarray,
    ):
        """
        Find the best split using fully-vectorised Gini impurity computation.

        Returns
        -------
        best_feature : int or None
        best_threshold : float or None
        best_gain : float   (Gini gain of the best split)
        """
        n = len(y)
        # Total weighted class counts
        total_w = sample_weight.sum()
        total_w1 = float((sample_weight * (y == 1)).sum())
        total_w0 = total_w - total_w1

        current_gini = self._gini_from_weights(total_w0, total_w1)

        best_gain = self.min_impurity_decrease - 1e-12  # must strictly exceed
        best_feature = None
        best_threshold = None

        for feat_idx in feature_indices:
            feat_vals = X[:, feat_idx]

            # Sort by feature value
            sorted_idx = np.argsort(feat_vals, kind="quicksort")
            sorted_x = feat_vals[sorted_idx]
            sorted_w = sample_weight[sorted_idx]
            sorted_y_bin = (y[sorted_idx] == 1).astype(np.float64)

            # Cumulative weight and weighted class-1 count going left
            cum_w = np.cumsum(sorted_w)           # total weight in left partition
            cum_w1 = np.cumsum(sorted_w * sorted_y_bin)  # class-1 weight in left

            # Partitions at positions 1..n-1 (left has i samples, right has n-i)
            left_w = cum_w[:-1]
            left_w1 = cum_w1[:-1]
            left_w0 = left_w - left_w1
            left_count = np.arange(1, n, dtype=np.float64)

            right_w = total_w - left_w
            right_w1 = total_w1 - left_w1
            right_w0 = right_w - right_w1
            right_count = n - left_count

            # Valid split positions: both sides meet min_samples_leaf
            # and adjacent feature values must differ (distinct threshold)
            valid = (
                (left_count >= self.min_samples_leaf)
                & (right_count >= self.min_samples_leaf)
                & (sorted_x[:-1] != sorted_x[1:])
            )

            if not np.any(valid):
                continue

            # Vectorised Gini computation
            with np.errstate(divide="ignore", invalid="ignore"):
                p1_l = np.where(left_w > 0, left_w1 / left_w, 0.0)
                p0_l = np.where(left_w > 0, left_w0 / left_w, 0.0)
                p1_r = np.where(right_w > 0, right_w1 / right_w, 0.0)
                p0_r = np.where(right_w > 0, right_w0 / right_w, 0.0)

            g_left = 1.0 - p0_l * p0_l - p1_l * p1_l
            g_right = 1.0 - p0_r * p0_r - p1_r * p1_r

            # Weighted Gini after split (weighted by total weight on each side)
            weighted_gini_after = (left_w * g_left + right_w * g_right) / total_w
            gain = current_gini - weighted_gini_after

            # Zero out invalid positions
            gain_masked = np.where(valid, gain, -np.inf)
            best_pos = int(np.argmax(gain_masked))

            if gain_masked[best_pos] > best_gain:
                best_gain = float(gain_masked[best_pos])
                best_feature = int(feat_idx)
                # Threshold is midpoint between the two adjacent values
                best_threshold = float(
                    (sorted_x[best_pos] + sorted_x[best_pos + 1]) / 2.0
                )

        return best_feature, best_threshold, best_gain

    def _build_tree(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray,
        depth: int,
    ) -> _Node:
        """
        Recursively build the decision tree.

        Stopping conditions:
        1. max_depth reached
        2. Too few samples to split (< min_samples_split)
        3. Node is pure (all samples have the same label)
        4. No valid split found (all features constant, or gain < threshold)
        """
        node = _Node()
        node.n_samples = len(y)
        node.depth = depth

        # Compute weighted class probabilities for this node
        total_w = sample_weight.sum()
        w1 = float((sample_weight * (y == 1)).sum())
        w0 = total_w - w1
        if total_w > 0:
            node.proba = np.array([w0 / total_w, w1 / total_w], dtype=np.float64)
        else:
            node.proba = np.array([0.5, 0.5], dtype=np.float64)
        node.value = int(np.argmax(node.proba))
        node.impurity = self._gini_from_weights(w0, w1)

        # ---- Stopping conditions ----
        if (
            (self.max_depth is not None and depth >= self.max_depth)
            or node.n_samples < self.min_samples_split
            or len(np.unique(y)) == 1
        ):
            return node  # leaf

        # ---- Select random feature subset ----
        n_features = X.shape[1]
        n_select = self._resolve_max_features(n_features)
        feature_indices = self._rng.choice(n_features, size=n_select, replace=False)

        # ---- Find best split ----
        best_feature, best_threshold, best_gain = self._best_split(
            X, y, feature_indices, sample_weight
        )

        if best_feature is None:
            return node  # no valid split → leaf

        # ---- Accumulate feature importance ----
        # Contribution = gain * n_samples (unnormalised; normalised after fit)
        self.feature_importances_[best_feature] += best_gain * node.n_samples

        # ---- Split data and recurse ----
        left_mask = X[:, best_feature] <= best_threshold
        right_mask = ~left_mask

        node.feature_idx = best_feature
        node.threshold = best_threshold
        node.left = self._build_tree(
            X[left_mask], y[left_mask], sample_weight[left_mask], depth + 1
        )
        node.right = self._build_tree(
            X[right_mask], y[right_mask], sample_weight[right_mask], depth + 1
        )
        return node

    def _predict_one(self, x: np.ndarray, node: _Node) -> int:
        """Traverse tree for one sample and return the predicted class."""
        while node.left is not None:  # not a leaf
            if x[node.feature_idx] <= node.threshold:
                node = node.left
            else:
                node = node.right
        return node.value

    def _proba_one(self, x: np.ndarray, node: _Node) -> np.ndarray:
        """Traverse tree for one sample and return the leaf's class probabilities."""
        while node.left is not None:  # not a leaf
            if x[node.feature_idx] <= node.threshold:
                node = node.left
            else:
                node = node.right
        return node.proba

    # ------------------------------------------------------------------
    # Tree introspection
    # ------------------------------------------------------------------

    def get_depth(self) -> int:
        """Return the actual depth of the fitted tree."""
        return self._node_depth(self.root_)

    def _node_depth(self, node: Optional[_Node]) -> int:
        if node is None:
            return 0
        if node.left is None:
            return node.depth
        return max(self._node_depth(node.left), self._node_depth(node.right))

    def count_leaves(self) -> int:
        """Count the number of leaf nodes."""
        return self._count_leaves(self.root_)

    def _count_leaves(self, node: Optional[_Node]) -> int:
        if node is None:
            return 0
        if node.left is None:
            return 1
        return self._count_leaves(node.left) + self._count_leaves(node.right)
