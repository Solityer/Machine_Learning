"""
models.py
=========
机器学习模型实现：
  1. SoftmaxLogisticRegression  — numpy 手写 softmax 多分类逻辑回归
  2. GaussianGenerativeClassifier — 手写高斯概率生成模型（GDA/LDA 风格）

所有模型均不依赖 sklearn 的 fit() 接口完成核心训练。
"""

import numpy as np


# ═══════════════════════════════════════════════════════════════════
# 1. Softmax Logistic Regression（多分类逻辑回归）
# ═══════════════════════════════════════════════════════════════════

class SoftmaxLogisticRegression:
    """
    使用梯度下降手写实现的 Softmax 多分类逻辑回归。

    支持：
      - 全批量 (full-batch) 或 Mini-batch 梯度下降
      - L2 正则化
      - Early stopping（基于验证损失）
      - 训练损失和验证损失历史记录
    """

    def __init__(
        self,
        learning_rate: float = 0.1,
        epochs: int = 500,
        batch_size: int | None = None,
        lambda_l2: float = 1e-4,
        early_stopping_patience: int = 20,
        random_seed: int = 42,
        verbose: bool = True,
        verbose_interval: int = 50,
        grad_clip: float = 5.0,
    ):
        """
        参数
        ----
        learning_rate         : 学习率
        epochs                : 最大训练轮数
        batch_size            : mini-batch 大小；None 表示 full-batch
        lambda_l2             : L2 正则化系数
        early_stopping_patience: 验证损失不改善的容忍轮数（-1 表示禁用）
        random_seed           : 随机种子
        verbose               : 是否打印训练过程
        verbose_interval      : 每隔多少轮打印一次
        """
        self.lr = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.lambda_l2 = lambda_l2
        self.patience = early_stopping_patience
        self.rng = np.random.default_rng(random_seed)
        self.verbose = verbose
        self.verbose_interval = verbose_interval
        self.grad_clip = grad_clip

        # 训练后赋值
        self.W = None          # 权重矩阵 (n_features, n_classes)
        self.b = None          # 偏置向量 (n_classes,)
        self.train_losses = []
        self.val_losses = []
        self.n_classes_ = None
        self.classes_ = None

    # ── 前向传播 ──────────────────────────────────────────────────────────
    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        """
        数值稳定的 softmax：减去每行最大值再做 exp。

        公式(1)：softmax(z_k) = exp(z_k - max(z)) / Σ_j exp(z_j - max(z))
        """
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp_z = np.exp(shifted)
        return exp_z / exp_z.sum(axis=1, keepdims=True)

    def _forward(self, X: np.ndarray) -> np.ndarray:
        """计算 softmax 概率，形状 (n, n_classes)。"""
        logits = X @ self.W + self.b   # (n, n_classes)
        return self._softmax(logits)

    # ── 损失函数 ──────────────────────────────────────────────────────────
    def _cross_entropy_loss(self, probs: np.ndarray, y: np.ndarray) -> float:
        """
        交叉熵损失 + L2 正则。

        公式(2)：L = -1/N Σ_i Σ_k y_ik * log(p_ik) + λ/2 ||W||²
        """
        n = len(y)
        # one-hot 向量
        y_oh = self._one_hot(y)
        # 数值稳定：clip 避免 log(0)
        probs_clipped = np.clip(probs, 1e-12, 1.0)
        ce = -np.sum(y_oh * np.log(probs_clipped)) / n
        l2 = 0.5 * self.lambda_l2 * np.sum(self.W ** 2)
        return ce + l2

    # ── 梯度计算 ──────────────────────────────────────────────────────────
    def _gradients(self, X: np.ndarray, y: np.ndarray, probs: np.ndarray):
        """
        计算 W 和 b 的梯度。

        公式(3)：∂L/∂W = 1/N X^T (P - Y) + λW
                 ∂L/∂b = 1/N Σ(P - Y)
        """
        n = len(y)
        y_oh = self._one_hot(y)
        delta = (probs - y_oh) / n          # (n, n_classes)
        dW = X.T @ delta + self.lambda_l2 * self.W
        db = delta.sum(axis=0)
        return dW, db

    # ── 辅助函数 ──────────────────────────────────────────────────────────
    def _one_hot(self, y: np.ndarray) -> np.ndarray:
        """将整数标签转为 one-hot 矩阵。"""
        n = len(y)
        oh = np.zeros((n, self.n_classes_))
        oh[np.arange(n), y] = 1.0
        return oh

    # ── 训练 ─────────────────────────────────────────────────────────────
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> "SoftmaxLogisticRegression":
        """
        训练模型。

        参数
        ----
        X_train : 训练特征 (n_train, n_features)
        y_train : 训练标签 (n_train,)
        X_val   : 验证特征（可选，用于 early stopping 和绘制验证损失）
        y_val   : 验证标签（可选）
        """
        n_train, n_features = X_train.shape
        self.classes_ = np.unique(y_train)
        self.n_classes_ = len(self.classes_)

        # 参数初始化（小随机数）
        self.W = self.rng.normal(0, 0.01, (n_features, self.n_classes_))
        self.b = np.zeros(self.n_classes_)
        self.train_losses = []
        self.val_losses   = []

        best_val_loss = float("inf")
        best_W = self.W.copy()
        best_b = self.b.copy()
        no_improve = 0

        for epoch in range(1, self.epochs + 1):
            # Mini-batch 或 full-batch
            if self.batch_size is None or self.batch_size >= n_train:
                batches = [(X_train, y_train)]
            else:
                idx = self.rng.permutation(n_train)
                batches = [
                    (X_train[idx[s: s + self.batch_size]],
                     y_train[idx[s: s + self.batch_size]])
                    for s in range(0, n_train, self.batch_size)
                ]

            # 遍历 mini-batch
            for X_b, y_b in batches:
                probs_b = self._forward(X_b)
                dW, db = self._gradients(X_b, y_b, probs_b)
                # 梯度裁剪（防止梯度爆炸）
                if self.grad_clip > 0:
                    dW_norm = np.linalg.norm(dW)
                    if dW_norm > self.grad_clip:
                        dW = dW * self.grad_clip / dW_norm
                # 梯度下降更新
                # 公式(4)：W ← W - η * ∂L/∂W
                self.W -= self.lr * dW
                self.b -= self.lr * db

            # 记录训练损失（在整个训练集上计算）
            probs_train = self._forward(X_train)
            train_loss = self._cross_entropy_loss(probs_train, y_train)
            self.train_losses.append(train_loss)

            # 记录验证损失
            if X_val is not None and y_val is not None:
                probs_val = self._forward(X_val)
                val_loss = self._cross_entropy_loss(probs_val, y_val)
                self.val_losses.append(val_loss)

                # Early stopping
                if self.patience > 0:
                    if val_loss < best_val_loss - 1e-6:
                        best_val_loss = val_loss
                        best_W = self.W.copy()
                        best_b = self.b.copy()
                        no_improve = 0
                    else:
                        no_improve += 1
                        if no_improve >= self.patience:
                            if self.verbose:
                                print(
                                    f"  [EarlyStopping] epoch={epoch}, "
                                    f"val_loss={val_loss:.4f}, 停止训练"
                                )
                            # 恢复最优参数
                            self.W = best_W
                            self.b = best_b
                            break

            if self.verbose and epoch % self.verbose_interval == 0:
                val_info = (
                    f", val_loss={self.val_losses[-1]:.4f}" if self.val_losses else ""
                )
                print(
                    f"  [Epoch {epoch:4d}/{self.epochs}] "
                    f"train_loss={train_loss:.4f}{val_info}"
                )

        print(f"[INFO] 逻辑回归训练完成，共 {len(self.train_losses)} 轮。")
        return self

    # ── 预测 ─────────────────────────────────────────────────────────────
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """返回各类别的概率，形状 (n, n_classes)。"""
        return self._forward(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """返回预测类别标签（整数）。"""
        probs = self.predict_proba(X)
        return probs.argmax(axis=1)


# ═══════════════════════════════════════════════════════════════════
# 2. Gaussian Generative Classifier（高斯概率生成模型）
# ═══════════════════════════════════════════════════════════════════

class GaussianGenerativeClassifier:
    """
    手写高斯概率生成模型（Gaussian Discriminant Analysis 风格）。

    - 支持 shared covariance（类似 LDA）或 per-class covariance（类似 QDA）
    - 协方差矩阵正则化：Σ_k = Σ_k + ε * I
    - 使用对数概率进行预测，避免数值下溢
    - 不调用任何外部模型的 fit() 接口
    """

    def __init__(
        self,
        shared_covariance: bool = True,
        epsilon: float = 1e-4,
    ):
        """
        参数
        ----
        shared_covariance : True 表示所有类别共享同一协方差矩阵（LDA 风格）
        epsilon           : 协方差矩阵对角线正则化系数（防止奇异）
        """
        self.shared_covariance = shared_covariance
        self.epsilon = epsilon

        # 训练后赋值
        self.classes_ = None
        self.priors_ = {}       # 类别先验 P(y=k)
        self.means_ = {}        # 类别均值向量 μ_k
        self.covs_ = {}         # 类别协方差矩阵 Σ_k
        self.shared_cov_ = None # 共享协方差矩阵（若 shared_covariance=True）
        self.n_features_ = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GaussianGenerativeClassifier":
        """
        估计模型参数：类别先验、均值、协方差矩阵。

        公式(5)：P(y=k) = N_k / N
        公式(6)：μ_k = 1/N_k Σ_{i: y_i=k} x_i
        公式(7)：Σ_k = 1/N_k Σ_{i: y_i=k} (x_i - μ_k)(x_i - μ_k)^T  + ε * I
        """
        n_samples, self.n_features_ = X.shape
        self.classes_ = np.unique(y)

        # 估计每个类别的先验、均值、协方差
        for cls in self.classes_:
            idx = (y == cls)
            X_cls = X[idx]
            N_k = len(X_cls)

            # 类别先验：P(y=k) = N_k / N
            self.priors_[cls] = N_k / n_samples

            # 类别均值：μ_k
            self.means_[cls] = X_cls.mean(axis=0)

            # 类别协方差：Σ_k（带偏公式）+ 正则化
            diff = X_cls - self.means_[cls]
            cov_k = (diff.T @ diff) / N_k
            cov_k += self.epsilon * np.eye(self.n_features_)
            self.covs_[cls] = cov_k

        # 若使用共享协方差（加权平均）
        if self.shared_covariance:
            shared = np.zeros((self.n_features_, self.n_features_))
            for cls in self.classes_:
                weight = self.priors_[cls]
                shared += weight * self.covs_[cls]
            # 共享协方差 = Σ_k weight_k * Σ_k（已含正则项）
            self.shared_cov_ = shared
            for cls in self.classes_:
                self.covs_[cls] = self.shared_cov_

        print(f"[INFO] 高斯生成模型训练完成，类别: {list(self.classes_)}")
        for cls in self.classes_:
            print(f"  P(y={cls}) = {self.priors_[cls]:.4f}, μ_{cls} shape={self.means_[cls].shape}")
        return self

    def _log_gaussian(self, x: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> float:
        """
        计算多元高斯分布的对数概率密度（log-likelihood）。

        公式(8)：log p(x | μ, Σ) = -d/2 log(2π) - 1/2 log|Σ| - 1/2 (x-μ)^T Σ^{-1} (x-μ)
        """
        d = len(mean)
        diff = x - mean

        # 用 Cholesky 分解提高数值稳定性
        try:
            L = np.linalg.cholesky(cov)
            # log|Σ| = 2 Σ log(diag(L))
            log_det = 2.0 * np.sum(np.log(np.diag(L)))
            # Σ^{-1}(x-μ) via solving L L^T v = diff
            v = np.linalg.solve(L, diff)
            mahal = np.dot(v, v)
        except np.linalg.LinAlgError:
            # 回退到直接逆矩阵
            sign, log_det = np.linalg.slogdet(cov)
            if sign <= 0:
                log_det = -np.inf
            cov_inv = np.linalg.pinv(cov)
            mahal = diff @ cov_inv @ diff

        log_prob = -0.5 * (d * np.log(2 * np.pi) + log_det + mahal)
        return log_prob

    def _log_posteriors(self, X: np.ndarray) -> np.ndarray:
        """
        计算每个样本属于每个类别的（未归一化）对数后验概率。

        公式(9)：log P(y=k | x) ∝ log P(y=k) + log p(x | y=k)

        返回形状 (n, n_classes)。
        使用向量化 Cholesky 分解，对每个类别一次性计算所有样本的 Mahalanobis 距离。
        """
        n = len(X)
        n_cls = len(self.classes_)
        log_post = np.zeros((n, n_cls))

        for j, cls in enumerate(self.classes_):
            log_prior = np.log(self.priors_[cls])
            mean = self.means_[cls]
            cov  = self.covs_[cls]
            d = len(mean)

            try:
                L = np.linalg.cholesky(cov)
                log_det = 2.0 * np.sum(np.log(np.diag(L)))
                # 向量化：solve L v = (X - mean)^T，对所有样本一次完成
                # diff: (n, d)
                diff = X - mean          # (n, d)
                # solve L v = diff.T  →  v: (d, n), then mahal = col_norms²
                V = np.linalg.solve(L, diff.T)  # (d, n)
                mahal = np.sum(V ** 2, axis=0)  # (n,)
            except np.linalg.LinAlgError:
                sign, log_det = np.linalg.slogdet(cov)
                if sign <= 0:
                    log_det = 1e10  # 极大值使该类得分很低
                cov_inv = np.linalg.pinv(cov)
                diff = X - mean
                mahal = np.sum(diff @ cov_inv * diff, axis=1)

            log_post[:, j] = log_prior - 0.5 * (d * np.log(2 * np.pi) + log_det + mahal)

        return log_post

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        公式(10)：ŷ = argmax_k [log P(y=k) + log p(x | y=k)]
        """
        log_post = self._log_posteriors(X)
        idx = log_post.argmax(axis=1)
        return self.classes_[idx]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        返回归一化的后验概率（softmax on log posteriors）。
        形状 (n, n_classes)。
        """
        log_post = self._log_posteriors(X)
        # 数值稳定 softmax
        log_post -= log_post.max(axis=1, keepdims=True)
        probs = np.exp(log_post)
        probs /= probs.sum(axis=1, keepdims=True)
        return probs

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """返回对数后验概率矩阵，形状 (n, n_classes)。"""
        return self._log_posteriors(X)
