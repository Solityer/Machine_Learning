"""
svm_smo.py - 基于 SMO 算法的 SVM 实现

实现了以下内容：
- 三种核函数：线性核、RBF 核、多项式核
- SMO（Sequential Minimal Optimization）训练算法
- 类别不平衡处理：class_weight='balanced'（对正类使用更大的 C）
- 支持 decision_function() 输出原始分数（用于 AUPRC 计算）

核心 SMO 流程（Platt 简化版）：
  1. 初始化所有 alpha = 0，b = 0，维护决策函数值向量 f
  2. 外层循环：遍历全部样本检查 KKT 条件
  3. 对违反 KKT 条件的样本 i：
     a. 用第二选择准则（最大化 |E_i - E_j|）选择 j
     b. 计算约束边界 L、H（考虑 class_weight 带来的 per-sample C）
     c. 计算二阶导 eta = K_ii + K_jj - 2*K_ij
     d. 更新 alpha_j，截断到 [L, H]
     e. 更新 alpha_i（满足等式约束 sum(alpha_k * y_k) = 0）
     f. 更新偏置 b（基于支持向量条件）
     g. 增量更新决策函数向量 f（O(n) 向量化操作）
  4. 若连续 max_passes 轮无任何更新，停止迭代

禁止直接调用 sklearn.svm.SVC.fit()，所有训练逻辑均为自行实现。
"""

import numpy as np
from pathlib import Path


# ──────────────────────── 核函数 ────────────────────────

def linear_kernel_matrix(X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
    """
    线性核：K(x_i, x_j) = x_i · x_j
    使用矩阵乘法高效计算 Gram 矩阵。
    """
    return X1 @ X2.T                                    # (n1, n2)


def rbf_kernel_matrix(X1: np.ndarray, X2: np.ndarray, gamma: float = 0.1) -> np.ndarray:
    """
    RBF（高斯）核：K(x_i, x_j) = exp(-gamma * ||x_i - x_j||^2)

    使用展开公式高效计算：
      ||x_i - x_j||^2 = ||x_i||^2 + ||x_j||^2 - 2 x_i·x_j
    """
    sq1  = np.sum(X1 ** 2, axis=1, keepdims=True)      # (n1, 1)
    sq2  = np.sum(X2 ** 2, axis=1, keepdims=True).T    # (1,  n2)
    dist = sq1 + sq2 - 2.0 * (X1 @ X2.T)              # (n1, n2)
    dist = np.maximum(dist, 0.0)                        # 防止数值误差产生负值
    return np.exp(-gamma * dist)


def poly_kernel_matrix(X1: np.ndarray, X2: np.ndarray,
                       gamma: float = 0.01, degree: int = 3,
                       coef0: float = 1.0) -> np.ndarray:
    """
    多项式核：K(x_i, x_j) = (gamma * x_i·x_j + coef0)^degree
    """
    return (gamma * (X1 @ X2.T) + coef0) ** degree


def compute_kernel_matrix(X1: np.ndarray, X2: np.ndarray,
                           kernel: str, gamma: float = 0.1,
                           degree: int = 3, coef0: float = 1.0) -> np.ndarray:
    """统一核矩阵计算接口。"""
    if kernel == "linear":
        return linear_kernel_matrix(X1, X2)
    elif kernel == "rbf":
        return rbf_kernel_matrix(X1, X2, gamma=gamma)
    elif kernel in ("poly", "polynomial"):
        return poly_kernel_matrix(X1, X2, gamma=gamma, degree=degree, coef0=coef0)
    else:
        raise ValueError(f"未知核函数：{kernel}。支持：linear, rbf, poly")


# ──────────────────────── SVM（SMO 训练） ────────────────────────

class SVM_SMO:
    """
    基于 SMO 算法的支持向量机。

    参数：
        C           : 惩罚系数（正则化强度的倒数），越大越倾向拟合训练集
        kernel      : 核函数类型，'linear' / 'rbf' / 'poly'
        gamma       : RBF 和多项式核的 gamma 参数
        degree      : 多项式核的次数
        coef0       : 多项式核的偏置项
        tol         : KKT 条件检查的容差
        max_passes  : 连续无更新的最大轮数（终止条件）
        class_weight: 'balanced' 则用类别频率自动调整 C
    """

    def __init__(self, C: float = 1.0, kernel: str = "rbf",
                 gamma: float = 0.1, degree: int = 3, coef0: float = 1.0,
                 tol: float = 1e-3, max_passes: int = 5, max_iter: int = 50,
                 class_weight: str = "balanced",
                 random_state: int = 42):
        self.C            = C
        self.kernel       = kernel
        self.gamma        = gamma
        self.degree       = degree
        self.coef0        = coef0
        self.tol          = tol
        self.max_passes   = max_passes
        self.max_iter     = max_iter   # 总外层迭代上限（防止长时间运行）
        self.class_weight = class_weight
        self.random_state = random_state

        # 训练后填充
        self.alpha_  = None
        self.b_      = 0.0
        self.X_train_= None
        self.y_train_= None
        self.C_arr_  = None     # 每个样本的 C（考虑类别权重）
        self.n_support_vectors_ = 0
        self.n_iter_  = 0
        self.iter_changes_: list = []    # 每轮 alpha 更新次数
        self._fitted  = False

    # ── 核矩阵 ──

    def _kernel(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        return compute_kernel_matrix(
            X1, X2,
            kernel=self.kernel, gamma=self.gamma,
            degree=self.degree, coef0=self.coef0
        )

    # ── 类别权重 -> per-sample C ──

    def _compute_C_array(self, y: np.ndarray) -> np.ndarray:
        """
        根据 class_weight='balanced' 计算每个样本的惩罚系数 C_i。
        balanced: C_i = C * n / (2 * count(class_i))
        这样正类（少数类）得到更高的 C，减少错分正类的代价。
        """
        if self.class_weight == "balanced":
            n = len(y)
            n_pos = np.sum(y == 1)
            n_neg = np.sum(y == -1)
            w_pos = n / (2.0 * n_pos) if n_pos > 0 else 1.0
            w_neg = n / (2.0 * n_neg) if n_neg > 0 else 1.0
            C_arr = np.where(y == 1, self.C * w_pos, self.C * w_neg)
        else:
            C_arr = np.full(len(y), self.C, dtype=np.float64)
        return C_arr

    # ── 训练（核心 SMO 逻辑） ──

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SVM_SMO":
        """
        使用 SMO 算法训练 SVM。

        SMO 关键步骤（见代码内注释）：
        - KKT 条件：对样本 i，令 r_i = y_i * f(x_i)
          满足 KKT 当且仅当：
            若 alpha_i == 0   => r_i >= 1 - tol
            若 0 < alpha_i < C => |r_i - 1| <= tol
            若 alpha_i == C   => r_i <= 1 + tol
        - 违反 KKT 则尝试优化该 alpha_i 及一个配对的 alpha_j
        """
        np.random.seed(self.random_state)
        n = X.shape[0]
        y = y.astype(np.float64)

        # 1. 计算 per-sample C（处理类别不平衡）
        C_arr = self._compute_C_array(y)

        # 2. 预计算核矩阵 K[i,j] = k(x_i, x_j)，O(n^2 * d)
        print(f"  预计算核矩阵 ({n}×{n}, kernel={self.kernel}) ...", end=" ", flush=True)
        K = self._kernel(X, X)  # shape (n, n)
        print("完成")

        # 3. 初始化
        alpha = np.zeros(n, dtype=np.float64)   # 拉格朗日乘子
        b     = 0.0                              # 偏置

        # f[i] = sum_j alpha[j]*y[j]*K[j,i] + b （决策函数值，增量维护）
        f = np.full(n, b, dtype=np.float64)

        passes = 0         # 连续无更新轮数
        iter_count = 0     # 总外层迭代次数

        # ── 主循环 ──
        while passes < self.max_passes and iter_count < self.max_iter:
            num_changed = 0

            for i in range(n):
                # ── 计算样本 i 的误差 ──
                E_i = f[i] - y[i]

                # ── 检查 KKT 条件 ──
                # r_i = y[i] * f[i]；KKT 违反判断（软间隔）
                r_i = y[i] * f[i]
                kkt_violated = (
                    (r_i < 1.0 - self.tol and alpha[i] < C_arr[i]) or
                    (r_i > 1.0 + self.tol and alpha[i] > 0.0)
                )
                if not kkt_violated:
                    continue

                # ── 第二选择准则：选择使 |E_i - E_j| 最大的 j ──
                E_all = f - y  # 所有样本的误差向量
                if E_i >= 0.0:
                    j = int(np.argmin(E_all))   # E_j 最小（最负）
                else:
                    j = int(np.argmax(E_all))   # E_j 最大（最正）
                if j == i:
                    # 退化情况：随机选一个不同的 j
                    j = (i + 1) % n

                E_j = f[j] - y[j]

                # ── 保存旧 alpha ──
                a_i_old = alpha[i]
                a_j_old = alpha[j]

                # ── 计算约束边界 L 和 H ──
                # 约束来自：等式 sum alpha_k*y_k=0 以及 0<=alpha_k<=C_k
                # 这里 C_arr[i] 和 C_arr[j] 可能不同（class_weight）
                if y[i] != y[j]:
                    # 不同符号：alpha_j - alpha_i = 常数
                    L = max(0.0, a_j_old - a_i_old)
                    H = min(C_arr[j], C_arr[i] + a_j_old - a_i_old)
                else:
                    # 相同符号：alpha_i + alpha_j = 常数
                    S = a_i_old + a_j_old
                    L = max(0.0, S - C_arr[i])
                    H = min(C_arr[j], S)

                if L >= H - 1e-10:
                    continue

                # ── 计算二阶导 eta（目标函数关于 alpha_j 的曲率的负值） ──
                # eta = K_ii + K_jj - 2*K_ij（正常情况下 eta > 0）
                eta = K[i, i] + K[j, j] - 2.0 * K[i, j]
                if eta <= 1e-10:
                    # eta <= 0 表示目标函数在 alpha_j 方向无极大值（退化）
                    # 此处简化处理：跳过该对
                    continue

                # ── 更新 alpha_j（未截断） ──
                # 公式：alpha_j_new = alpha_j + y_j*(E_i - E_j) / eta
                a_j_new = a_j_old + y[j] * (E_i - E_j) / eta

                # ── 截断到 [L, H] ──
                a_j_new = float(np.clip(a_j_new, L, H))

                # 变化量过小则跳过
                if abs(a_j_new - a_j_old) < 1e-5:
                    continue

                # ── 更新 alpha_i（由等式约束推导） ──
                # delta_j = a_j_new - a_j_old
                # alpha_i_new = alpha_i_old + y_i*y_j*(a_j_old - a_j_new)
                a_i_new = a_i_old + y[i] * y[j] * (a_j_old - a_j_new)
                a_i_new = float(np.clip(a_i_new, 0.0, C_arr[i]))

                delta_i = a_i_new - a_i_old
                delta_j = a_j_new - a_j_old

                # ── 更新偏置 b ──
                # 条件：若 alpha 严格在 (0, C)，样本在间隔边界上，y*f = 1
                b1 = b - E_i - y[i] * delta_i * K[i, i] - y[j] * delta_j * K[i, j]
                b2 = b - E_j - y[i] * delta_i * K[i, j] - y[j] * delta_j * K[j, j]

                if 0.0 < a_i_new < C_arr[i]:
                    b_new = b1
                elif 0.0 < a_j_new < C_arr[j]:
                    b_new = b2
                else:
                    b_new = (b1 + b2) / 2.0

                # ── 增量更新决策函数向量 f（O(n) 向量化） ──
                # f_k += delta_i*y_i*K[i,k] + delta_j*y_j*K[j,k] + (b_new - b)
                f += delta_i * y[i] * K[i, :] + delta_j * y[j] * K[j, :] + (b_new - b)

                # ── 存储更新结果 ──
                alpha[i] = a_i_new
                alpha[j] = a_j_new
                b        = b_new
                num_changed += 1

            iter_count += 1
            self.iter_changes_.append(num_changed)

            if num_changed == 0:
                passes += 1
            else:
                passes = 0  # 有更新则重置计数器

        # ── 保存训练结果 ──
        sv_mask = alpha > 1e-8    # 支持向量：alpha > 0
        self.alpha_               = alpha
        self.b_                   = b
        self.X_train_             = X
        self.y_train_             = y
        self.C_arr_               = C_arr
        self.n_support_vectors_   = int(np.sum(sv_mask))
        self.n_iter_              = iter_count
        self._fitted              = True

        print(f"  SMO 完成: {iter_count} 轮迭代, "
              f"支持向量: {self.n_support_vectors_}/{n} "
              f"({100*self.n_support_vectors_/n:.1f}%)")
        return self

    # ── 预测 ──

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """
        计算原始决策分数：f(x) = sum_i alpha_i * y_i * K(x_i, x) + b

        返回：实数分数向量，正值预测为 +1，负值预测为 -1。
        用于 Precision-Recall 曲线和 AUPRC 计算（比硬标签更有信息量）。
        """
        if not self._fitted:
            raise RuntimeError("模型未训练，请先调用 fit()")
        # K_pred[k, i] = k(X[k], X_train[i])，shape (m, n)
        K_pred = self._kernel(X, self.X_train_)
        # scores = K_pred @ (alpha * y) + b
        return K_pred @ (self.alpha_ * self.y_train_) + self.b_

    def predict(self, X: np.ndarray) -> np.ndarray:
        """预测类别标签 {+1, -1}。"""
        scores = self.decision_function(X)
        return np.where(scores >= 0.0, 1, -1).astype(np.float64)

    def get_params(self) -> dict:
        """返回模型超参数字典（用于保存和记录）。"""
        return {
            "C":            self.C,
            "kernel":       self.kernel,
            "gamma":        self.gamma,
            "degree":       self.degree,
            "tol":          self.tol,
            "max_passes":   self.max_passes,
            "class_weight": self.class_weight,
        }
