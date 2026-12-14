# -*- coding: utf-8 -*-
"""NumPy-only second-order gradient boosted decision trees.

Follows the XGBoost-style course derivation: logistic first/second derivatives,
regularized leaf weights, gain-based CART splits, shrinkage and histogram search.
"""
import numpy as np
import pandas as pd


def _sigmoid(x):
    x = np.clip(x, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-x))


class BaselineModel:
    def __init__(self, n_estimators=3, max_depth=2, learning_rate=0.22,
                 max_bins=32, reg_lambda=1.0, gamma=0.0,
                 row_subsample=0.55, col_subsample=0.55, min_child_weight=2.0,
                 random_state=42):
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.max_bins = int(max_bins)
        self.reg_lambda = float(reg_lambda)
        self.gamma = float(gamma)
        self.row_subsample = float(row_subsample)
        self.col_subsample = float(col_subsample)
        self.min_child_weight = float(min_child_weight)
        self.random_state = int(random_state)
        self.cat_cols = ["protocol_type", "service", "flag"]
        self.feature_names = None
        self.categories = {}
        self.bin_edges = []
        self.trees = []
        self.base_score = 0.0

    def _raw_matrix_fit(self, X):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_names)
        X = X.copy()
        self.feature_names = list(X.columns)
        pieces, names = [], []
        self.numeric_medians = {}
        for col in self.feature_names:
            if col in self.cat_cols:
                vals = X[col].fillna("__MISSING__").astype(str).to_numpy()
                cats = sorted(set(vals.tolist()))
                self.categories[col] = cats
                mapping = {v: i for i, v in enumerate(cats)}
                codes = np.array([mapping.get(v, -1) for v in vals], dtype=np.int32)
                for k, cat in enumerate(cats):
                    pieces.append((codes == k).astype(np.float32))
                    names.append(col + "=" + cat)
            else:
                vals = pd.to_numeric(X[col], errors="coerce").to_numpy(dtype=np.float32)
                vals[~np.isfinite(vals)] = np.nan
                med = float(np.nanmedian(vals)) if np.isfinite(vals).any() else 0.0
                self.numeric_medians[col] = med
                vals = np.where(np.isfinite(vals), vals, med).astype(np.float32)
                pieces.append(vals)
                names.append(col)
        self.expanded_names = names
        return np.column_stack(pieces).astype(np.float32, copy=False)

    def _raw_matrix_predict(self, sample):
        vals = []
        for col in self.feature_names:
            v = sample.get(col, None)
            if col in self.cat_cols:
                s = "__MISSING__" if v is None else str(v)
                for cat in self.categories[col]:
                    vals.append(1.0 if s == cat else 0.0)
            else:
                try:
                    z = float(v)
                    vals.append(z if np.isfinite(z) else self.numeric_medians[col])
                except (TypeError, ValueError):
                    vals.append(self.numeric_medians[col])
        return np.asarray(vals, dtype=np.float32)

    def _fit_bins(self, X):
        self.bin_edges = []
        for j in range(X.shape[1]):
            col = X[:, j]
            uniq = np.unique(col)
            if len(uniq) <= 1:
                e = np.empty(0, dtype=np.float32)
            elif len(uniq) <= self.max_bins:
                e = (uniq[:-1] + uniq[1:]) * 0.5
            else:
                qs = np.linspace(0.0, 1.0, self.max_bins + 1)[1:-1]
                e = np.unique(np.quantile(col, qs).astype(np.float32))
            self.bin_edges.append(e)
        return self._transform_bins(X)

    def _transform_bins(self, X):
        out = np.empty(X.shape, dtype=np.uint8)
        for j, e in enumerate(self.bin_edges):
            out[:, j] = np.searchsorted(e, X[:, j], side="right").astype(np.uint8)
        return out

    def _build_tree(self, bins, grad, hess, rng):
        n, p = bins.shape
        row_n = max(1000, int(n * self.row_subsample))
        rows = rng.choice(n, size=min(n, row_n), replace=False)
        features = rng.choice(p, size=max(1, int(p * self.col_subsample)), replace=False)
        nodes = []

        def grow(idx, depth):
            node_id = len(nodes)
            G = float(grad[idx].sum())
            H = float(hess[idx].sum())
            weight = -G / (H + self.reg_lambda)
            nodes.append([-1, 0, -1, -1, float(weight)])
            if depth >= self.max_depth or len(idx) < 64:
                return node_id
            best_gain, best_f, best_b = self.gamma, -1, -1
            for f in features:
                b = bins[idx, f].astype(np.int32, copy=False)
                maxb = int(b.max()) + 1
                gh = np.bincount(b, weights=grad[idx], minlength=maxb)
                hh = np.bincount(b, weights=hess[idx], minlength=maxb)
                if len(gh) < 2:
                    continue
                gl = np.cumsum(gh)[:-1]
                hl = np.cumsum(hh)[:-1]
                gr, hr = G - gl, H - hl
                valid = (hl >= self.min_child_weight) & (hr >= self.min_child_weight)
                if not valid.any():
                    continue
                gains = 0.5 * (gl*gl/(hl+self.reg_lambda) + gr*gr/(hr+self.reg_lambda)
                               - G*G/(H+self.reg_lambda)) - self.gamma
                gains[~valid] = -np.inf
                k = int(np.argmax(gains))
                if gains[k] > best_gain:
                    best_gain, best_f, best_b = float(gains[k]), int(f), k
            if best_f < 0:
                return node_id
            mask = bins[idx, best_f] <= best_b
            left_idx, right_idx = idx[mask], idx[~mask]
            if len(left_idx) == 0 or len(right_idx) == 0:
                return node_id
            left = grow(left_idx, depth + 1)
            right = grow(right_idx, depth + 1)
            nodes[node_id] = [best_f, best_b, left, right, float(weight)]
            return node_id

        grow(rows, 0)
        return np.asarray(nodes, dtype=np.float64)

    @staticmethod
    def _tree_predict_one(b, tree):
        node = 0
        while True:
            f = int(tree[node, 0])
            if f < 0:
                return float(tree[node, 4])
            node = int(tree[node, 2] if b[f] <= tree[node, 1] else tree[node, 3])

    @staticmethod
    def _tree_predict_batch(bins, tree):
        out = np.empty(len(bins), dtype=np.float64)
        stack = [(0, np.arange(len(bins), dtype=np.int32))]
        while stack:
            node, idx = stack.pop()
            f = int(tree[node, 0])
            if f < 0:
                out[idx] = tree[node, 4]
                continue
            mask = bins[idx, f] <= tree[node, 1]
            if mask.any():
                stack.append((int(tree[node, 2]), idx[mask]))
            if (~mask).any():
                stack.append((int(tree[node, 3]), idx[~mask]))
        return out

    def fit(self, X, y):
        y = np.asarray(y, dtype=np.float64)
        Xraw = self._raw_matrix_fit(X)
        self.binned = self._fit_bins(Xraw)
        prior = np.clip(y.mean(), 1e-5, 1.0 - 1e-5)
        self.base_score = float(np.log(prior / (1.0 - prior)))
        margin = np.full(len(y), self.base_score, dtype=np.float64)
        rng = np.random.default_rng(self.random_state)
        self.trees = []
        for _ in range(self.n_estimators):
            prob = _sigmoid(margin)
            grad = prob - y
            hess = np.maximum(prob * (1.0 - prob), 1e-6)
            tree = self._build_tree(self.binned, grad, hess, rng)
            self.trees.append(tree)
            margin += self.learning_rate * self._tree_predict_batch(self.binned, tree)
        return self

    def predict_probability(self, sample: dict) -> float:
        raw = self._raw_matrix_predict(sample)
        b = np.empty(len(raw), dtype=np.uint8)
        for j, e in enumerate(self.bin_edges):
            b[j] = np.searchsorted(e, raw[j], side="right")
        margin = self.base_score
        for tree in self.trees:
            margin += self.learning_rate * self._tree_predict_one(b, tree)
        return float(np.clip(_sigmoid(margin), 0.0, 1.0))
