"""Crop yield regression models: Ridge Baseline vs. Gradient Boosted Regression Trees (pure NumPy)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class StandardScaler:
    def fit(self, X: np.ndarray) -> "StandardScaler":
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        self.std_ = np.where(std < 1e-8, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class RidgeRegression:
    """Closed-form L2-regularized linear regression baseline."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.w: np.ndarray | None = None
        self.b: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeRegression":
        n, d = X.shape
        self.b = float(np.mean(y))
        yc = y - self.b
        A = X.T @ X + self.alpha * np.eye(d)
        self.w = np.linalg.solve(A, X.T @ yc)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.w is not None
        return X @ self.w + self.b


@dataclass
class _RegNode:
    is_leaf: bool
    value: float = 0.0
    feature: int = -1
    threshold: float = 0.0
    left: "_RegNode | None" = None
    right: "_RegNode | None" = None


class GradientBoostedRegressor:
    """MSE Gradient Boosted Decision Trees for crop-yield forecasting."""

    def __init__(
        self,
        n_estimators: int = 80,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        l2_lambda: float = 1.5,
        min_samples_leaf: int = 5,
        seed: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.l2_lambda = l2_lambda
        self.min_samples_leaf = min_samples_leaf
        self.seed = seed
        self.base_value = 0.0
        self.trees: list[_RegNode] = []

    def _fit_node(self, X: np.ndarray, r: np.ndarray, depth: int) -> _RegNode:
        n = len(r)
        s = float(r.sum())
        leaf_val = s / (n + self.l2_lambda)
        if depth >= self.max_depth or n < 2 * self.min_samples_leaf:
            return _RegNode(is_leaf=True, value=leaf_val)

        parent_score = (s * s) / (n + self.l2_lambda)
        best_gain = 1e-6
        best_feat = -1
        best_thr = 0.0

        for f in range(X.shape[1]):
            col = X[:, f]
            thrs = np.unique(np.quantile(col, np.linspace(0.15, 0.85, 10)))
            for thr in thrs:
                left_mask = col <= thr
                nl = int(left_mask.sum())
                nr = n - nl
                if nl < self.min_samples_leaf or nr < self.min_samples_leaf:
                    continue
                sl = float(r[left_mask].sum())
                sr = s - sl
                gain = (sl * sl) / (nl + self.l2_lambda) + (sr * sr) / (nr + self.l2_lambda) - parent_score
                if gain > best_gain:
                    best_gain = gain
                    best_feat = f
                    best_thr = float(thr)

        if best_feat == -1:
            return _RegNode(is_leaf=True, value=leaf_val)

        lm = X[:, best_feat] <= best_thr
        return _RegNode(
            is_leaf=False,
            feature=best_feat,
            threshold=best_thr,
            left=self._fit_node(X[lm], r[lm], depth + 1),
            right=self._fit_node(X[~lm], r[~lm], depth + 1),
        )

    @staticmethod
    def _predict_tree(node: _RegNode, X: np.ndarray) -> np.ndarray:
        out = np.empty(X.shape[0], dtype=float)

        def _walk(curr: _RegNode, idx: np.ndarray) -> None:
            if len(idx) == 0:
                return
            if curr.is_leaf:
                out[idx] = curr.value
                return
            lm = X[idx, curr.feature] <= curr.threshold
            _walk(curr.left, idx[lm])  # type: ignore[arg-type]
            _walk(curr.right, idx[~lm])  # type: ignore[arg-type]

        _walk(node, np.arange(X.shape[0]))
        return out

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GradientBoostedRegressor":
        self.base_value = float(np.mean(y))
        preds = np.full(len(y), self.base_value, dtype=float)
        self.trees = []
        for _ in range(self.n_estimators):
            residuals = y - preds
            tree = self._fit_node(X, residuals, 0)
            self.trees.append(tree)
            preds += self.learning_rate * self._predict_tree(tree, X)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds = np.full(X.shape[0], self.base_value, dtype=float)
        for tree in self.trees:
            preds += self.learning_rate * self._predict_tree(tree, X)
        return preds


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / max(1e-12, ss_tot)
    return {"mae": round(mae, 4), "rmse": round(rmse, 4), "r2": round(r2, 4)}
