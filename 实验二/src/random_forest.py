"""
random_forest.py - 从零实现随机森林（含 OOB error 模型选择）

实现内容：
1. DecisionTree（CART，Gini 不纯度，numpy 向量化加速）
   - 随机特征选择（max_features='sqrt' 或 'log2'）
   - 深度控制（max_depth）

2. RandomForestFromScratch
   - Bootstrap 采样
   - OOB（Out-of-Bag）样本记录与误差计算
   - predict_proba()：返回正类概率（用于 AUPRC 计算）

禁止直接调用 sklearn.ensemble.RandomForestClassifier。
"""

import numpy as np
from pathlib import Path


# ──────────────────────── 决策树节点 ────────────────────────

class _Node:
    """决策树节点（内部节点或叶节点）。"""
    __slots__ = ("feature", "threshold", "left", "right",
                 "value", "pos_prob", "is_leaf")

    def __init__(self):
        self.feature   = None    # 分裂特征索引
        self.threshold = None    # 分裂阈值
        self.left      = None    # 左子树（feature <= threshold）
        self.right     = None    # 右子树
        self.value     = None    # 叶节点预测类别
        self.pos_prob  = None    # 叶节点正类（+1）比例（用于 predict_proba）
        self.is_leaf   = False


# ──────────────────────── 决策树 ────────────────────────

class DecisionTree:
    """
    二分类 CART 决策树（标签 {-1, +1}）。

    分裂准则：Gini 不纯度，向量化计算（效率较高）。
    随机特征选择：每个节点随机抽取 k 个特征，k 由 max_features 控制。
    """

    def __init__(self, max_depth=None, max_features="sqrt",
                 min_samples_split=2, min_samples_leaf=1,
                 random_state=None):
        self.max_depth         = max_depth
        self.max_features      = max_features
        self.min_samples_split = min_samples_split
        self.min_samples_leaf  = min_samples_leaf
        self.random_state      = random_state
        self.root_             = None
        self.n_features_       = None
        self._rng              = np.random.default_rng(random_state)

    # ── 内部辅助 ──

    def _n_select_features(self, n_features: int) -> int:
        """根据 max_features 计算每次分裂选择的特征数。"""
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        elif self.max_features == "log2":
            return max(1, int(np.log2(n_features)))
        elif isinstance(self.max_features, int):
            return min(n_features, self.max_features)
        else:
            return n_features   # None: 使用全部

    @staticmethod
    def _gini(n_pos: int, n_neg: int) -> float:
        """计算 Gini 不纯度：1 - sum(p_k^2)"""
        n = n_pos + n_neg
        if n == 0:
            return 0.0
        p = n_pos / n
        return 1.0 - p * p - (1 - p) * (1 - p)

    def _best_split(self, X: np.ndarray, y: np.ndarray) -> tuple:
        """
        向量化查找最优分裂点。

        算法：
          对每个候选特征，按特征值排序后，
          利用 numpy cumsum 一次性计算所有分裂点的 Gini 增益，O(n * k)。

        返回 (feature_idx, threshold, gain)，
        若无有效分裂则返回 (None, None, -1.0)。
        """
        n, n_features = X.shape
        if n < self.min_samples_split:
            return None, None, -1.0

        # 随机选择候选特征
        k = self._n_select_features(n_features)
        feat_idx = self._rng.choice(n_features, size=k, replace=False)

        # 全局 Gini（父节点）
        n_pos_total = int(np.sum(y == 1))
        n_neg_total = n - n_pos_total
        parent_gini = self._gini(n_pos_total, n_neg_total)

        best_gain   = 0.0
        best_feat   = None
        best_thresh = None

        min_leaf = max(self.min_samples_leaf, 1)

        for feat in feat_idx:
            x_col = X[:, feat]
            order = np.argsort(x_col, kind="quicksort")
            x_sorted = x_col[order]
            y_sorted  = y[order]

            # 累积正类计数（左侧）
            left_pos = np.cumsum(y_sorted == 1)   # 第 k 个位置 = 前 k+1 个样本的正类数
            left_neg = np.arange(1, n + 1) - left_pos  # 总计 - 正类

            right_pos = n_pos_total - left_pos
            right_neg = n_neg_total - left_neg

            n_left  = np.arange(1, n + 1, dtype=float)
            n_right = n - n_left

            # 只考虑满足最小叶大小且特征值有变化的切分点
            # 切分点在位置 k 和 k+1 之间（k 取 0..n-2）
            valid = (
                (n_left[:-1] >= min_leaf) &
                (n_right[:-1] >= min_leaf) &
                (x_sorted[1:] > x_sorted[:-1])   # 特征值需不同
            )
            if not np.any(valid):
                continue

            # 计算 Gini 增益（向量化）
            p_left  = left_pos[:-1]  / n_left[:-1]
            p_right = right_pos[:-1] / n_right[:-1]
            g_left  = 1.0 - p_left**2 - (1.0 - p_left)**2
            g_right = 1.0 - p_right**2 - (1.0 - p_right)**2
            gain    = parent_gini - (n_left[:-1] * g_left + n_right[:-1] * g_right) / n

            # 只在有效切分点中找最大增益
            gain_masked = np.where(valid, gain, -1.0)
            best_k = int(np.argmax(gain_masked))

            if gain_masked[best_k] > best_gain:
                best_gain   = float(gain_masked[best_k])
                best_feat   = int(feat)
                best_thresh = float((x_sorted[best_k] + x_sorted[best_k + 1]) / 2.0)

        return best_feat, best_thresh, best_gain

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int) -> _Node:
        """递归构建决策树。"""
        node = _Node()
        n_pos = int(np.sum(y == 1))
        n_neg = len(y) - n_pos

        # 叶节点条件：达到最大深度、样本太少、或样本全同类
        at_max_depth    = (self.max_depth is not None and depth >= self.max_depth)
        too_few_samples = (len(y) < self.min_samples_split)
        pure            = (n_pos == 0 or n_neg == 0)

        if at_max_depth or too_few_samples or pure:
            node.is_leaf  = True
            node.value    = 1 if n_pos >= n_neg else -1
            node.pos_prob = n_pos / len(y) if len(y) > 0 else 0.5
            return node

        # 寻找最优分裂
        feat, thresh, gain = self._best_split(X, y)

        if feat is None or gain <= 0.0:
            node.is_leaf  = True
            node.value    = 1 if n_pos >= n_neg else -1
            node.pos_prob = n_pos / len(y)
            return node

        # 分裂
        left_mask  = X[:, feat] <= thresh
        right_mask = ~left_mask

        node.is_leaf   = False
        node.feature   = feat
        node.threshold = thresh
        node.left      = self._build(X[left_mask],  y[left_mask],  depth + 1)
        node.right     = self._build(X[right_mask], y[right_mask], depth + 1)
        return node

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DecisionTree":
        """训练决策树。"""
        self.n_features_ = X.shape[1]
        self.root_ = self._build(X, y.astype(float), depth=0)
        return self

    def _predict_one(self, x: np.ndarray) -> tuple:
        """对单个样本递归预测，返回 (label, pos_prob)。"""
        node = self.root_
        while not node.is_leaf:
            if x[node.feature] <= node.threshold:
                node = node.left
            else:
                node = node.right
        return node.value, node.pos_prob

    def predict(self, X: np.ndarray) -> np.ndarray:
        """批量预测类别标签。"""
        return np.array([self._predict_one(x)[0] for x in X], dtype=float)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """预测正类（+1）概率（叶节点正类比例）。"""
        return np.array([self._predict_one(x)[1] for x in X], dtype=float)


# ──────────────────────── 随机森林 ────────────────────────

class RandomForestFromScratch:
    """
    从零实现的随机森林分类器。

    特性：
    - Bootstrap 采样构建每棵树
    - 记录每棵树的 OOB（Out-of-Bag）样本，用于计算 OOB 误差
    - OOB 误差不需要单独的验证集，是模型选择的内置代理指标
    - predict_proba()：正类概率均值（用于 AUPRC 计算）

    OOB error 作为模型选择指标的优点：
    - 利用了全部训练数据（无需额外划分）
    - 对未见样本的无偏估计
    - 可替代交叉验证，计算效率更高

    参数：
        n_estimators : 树的数量
        max_depth    : 每棵树的最大深度（None 表示不限）
        max_features : 每个节点候选特征数（'sqrt', 'log2'）
        min_samples_split : 节点分裂的最小样本数
        random_state : 随机种子
    """

    def __init__(self, n_estimators: int = 30, max_depth=5,
                 max_features: str = "sqrt", min_samples_split: int = 4,
                 random_state: int = 42):
        self.n_estimators      = n_estimators
        self.max_depth         = max_depth
        self.max_features      = max_features
        self.min_samples_split = min_samples_split
        self.random_state      = random_state

        self.trees_       = []          # 训练好的树列表
        self._oob_error   = None        # OOB 误差（越低越好）
        self._oob_score   = None        # OOB 准确率
        self._oob_proba   = None        # OOB 正类概率（用于 OOB AUPRC）
        self._fitted      = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestFromScratch":
        """
        训练随机森林。

        Bootstrap 采样：
          每棵树从训练集中有放回地采样 n 个样本（n = len(X)）。
          约 36.8% 的样本不会被采到，称为 OOB 样本，用于评估该树的泛化性能。
        """
        n = len(X)
        y = y.astype(float)
        rng = np.random.default_rng(self.random_state)

        self.trees_ = []
        # OOB 追踪：[正类票数, 总票数]
        oob_pos_votes = np.zeros(n, dtype=float)
        oob_total     = np.zeros(n, dtype=int)

        for t in range(self.n_estimators):
            # ── Bootstrap 采样 ──
            boot_idx = rng.integers(0, n, size=n)
            oob_idx  = np.setdiff1d(np.arange(n), boot_idx)

            X_boot = X[boot_idx]
            y_boot = y[boot_idx]

            # ── 训练一棵决策树 ──
            tree = DecisionTree(
                max_depth=self.max_depth,
                max_features=self.max_features,
                min_samples_split=self.min_samples_split,
                random_state=int(rng.integers(0, 2**31)),
            )
            tree.fit(X_boot, y_boot)
            self.trees_.append(tree)

            # ── 在 OOB 样本上预测（不参与该树的训练） ──
            if len(oob_idx) > 0:
                oob_proba = tree.predict_proba(X[oob_idx])
                oob_pred  = np.where(oob_proba >= 0.5, 1.0, -1.0)
                for k, idx in enumerate(oob_idx):
                    oob_total[idx]     += 1
                    oob_pos_votes[idx] += float(oob_pred[k] == 1)

        # ── 汇总 OOB 预测 ──
        valid = oob_total > 0
        if np.sum(valid) > 0:
            # 多数票决定最终 OOB 预测
            oob_final = np.where(
                oob_pos_votes[valid] / oob_total[valid] >= 0.5, 1.0, -1.0
            )
            self._oob_error  = float(np.mean(oob_final != y[valid]))
            self._oob_score  = 1.0 - self._oob_error
            # OOB 正类概率（用于 OOB AUPRC，可选）
            self._oob_proba  = np.full(n, np.nan)
            self._oob_proba[valid] = oob_pos_votes[valid] / oob_total[valid]
            self._oob_labels = y.copy()

        self._fitted = True
        return self

    @property
    def oob_error(self) -> float:
        """Out-of-Bag 误差（1 - OOB 准确率）。越低越好。"""
        if self._oob_error is None:
            raise RuntimeError("模型未训练或 OOB 数据不足")
        return self._oob_error

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        预测正类（+1）概率：所有树预测的正类概率的均值。
        用于计算 AUPRC。
        """
        if not self._fitted:
            raise RuntimeError("模型未训练")
        # shape: (n_estimators, n_samples)
        all_proba = np.stack([t.predict_proba(X) for t in self.trees_], axis=0)
        return all_proba.mean(axis=0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """多数票预测类别标签 {+1, -1}。"""
        proba = self.predict_proba(X)
        return np.where(proba >= 0.5, 1.0, -1.0)

    def get_params(self) -> dict:
        return {
            "n_estimators":      self.n_estimators,
            "max_depth":         self.max_depth,
            "max_features":      self.max_features,
            "min_samples_split": self.min_samples_split,
        }


# ──────────────────────── OOB 参数选择 ────────────────────────

def rf_oob_model_selection(X_train: np.ndarray, y_train: np.ndarray,
                            param_grid: list,
                            random_state: int = 42,
                            verbose: bool = True) -> tuple:
    """
    使用 OOB 误差在参数网格上进行随机森林模型选择。

    参数：
        X_train    : 训练特征矩阵
        y_train    : 训练标签
        param_grid : 参数组合列表，每项为 dict
        random_state : 随机种子

    返回：
        best_params  (dict)    : OOB 误差最低的参数组合
        best_model   (RF)      : 对应的 RF 模型（已训练）
        results_list (list)    : 所有组合的 {params, oob_error} 列表
    """
    results_list = []
    best_oob     = float("inf")
    best_params  = None
    best_model   = None

    print(f"\n=== RF OOB 模型选择（{len(param_grid)} 组参数）===")
    for idx, params in enumerate(param_grid):
        rf = RandomForestFromScratch(random_state=random_state, **params)
        rf.fit(X_train, y_train)
        oob_err = rf.oob_error

        result_entry = {"params": dict(params), "oob_error": round(oob_err, 5)}
        results_list.append(result_entry)

        if verbose:
            print(f"  [{idx+1:2d}/{len(param_grid)}] {params}  OOB_error={oob_err:.4f}")

        if oob_err < best_oob:
            best_oob    = oob_err
            best_params = dict(params)
            best_model  = rf

    print(f"\n最佳参数: {best_params}  OOB_error={best_oob:.4f}")
    return best_params, best_model, results_list
