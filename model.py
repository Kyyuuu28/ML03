# -*- coding: utf-8 -*-
"""NumPy-only second-order gradient boosted decision trees.

Two cache-free inference modes share the same trained trees:
  baseline  : expand selected features, bin, then ordinary tree traversal
  compiled  : precompiled nodes over only the raw fields used by splits
"""
import math
import numpy as np
import pandas as pd


def _sigmoid(x):
    x = np.clip(x, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-x))


class Model:
    def __init__(self, n_estimators=2, max_depth=2, learning_rate=0.22,
                 max_bins=16, reg_lambda=1.0, gamma=0.0,
                 row_subsample=0.08, col_subsample=0.30, min_child_weight=2.0,
                 random_state=31415, inference_mode="compiled"):
        if inference_mode not in ("baseline", "compiled"):
            raise ValueError("inference_mode must be 'baseline' or 'compiled'")
        self.inference_mode = inference_mode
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
        self._compiled_trees = []
        self._required_fields = []

    # ---------- shared training-time preprocessing ----------
    def _raw_matrix_fit(self, X):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_names)
        self.feature_names = list(X.columns)
        self.numeric_medians = {}
        numeric_cols = [c for c in self.feature_names if c not in self.cat_cols]
        try:
            numeric = X[numeric_cols].to_numpy(dtype=np.float32, copy=True)
        except (TypeError, ValueError):
            numeric = X[numeric_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
        finite = np.isfinite(numeric)
        safe = np.where(finite, numeric, np.nan)
        with np.errstate(all="ignore"):
            medians = np.nanmedian(safe, axis=0)
        medians = np.where(np.isfinite(medians), medians, 0.0).astype(np.float32)
        numeric = np.where(finite, numeric, medians[None, :]).astype(np.float32, copy=False)
        for i, col in enumerate(numeric_cols):
            self.numeric_medians[col] = float(medians[i])
        numeric_pos = {c: i for i, c in enumerate(numeric_cols)}

        cat_info = {}
        total_features = len(numeric_cols)
        for col in self.feature_names:
            if col in self.cat_cols:
                vals = X[col].fillna("__MISSING__").astype(str).to_numpy()
                cats = sorted(pd.unique(vals).tolist())
                codes = pd.Categorical(vals, categories=cats).codes.astype(np.int16, copy=False)
                self.categories[col] = cats
                cat_info[col] = (codes, len(cats))
                total_features += len(cats)
        matrix = np.empty((len(X), total_features), dtype=np.float32)
        names, is_cat = [], []
        offset = 0
        for col in self.feature_names:
            if col in self.cat_cols:
                codes, count = cat_info[col]
                matrix[:, offset:offset + count] = 0.0
                valid = codes >= 0
                rows = np.flatnonzero(valid)
                matrix[rows, offset + codes[valid]] = 1.0
                names.extend(col + "=" + cat for cat in self.categories[col])
                is_cat.extend([True] * count)
                offset += count
            else:
                matrix[:, offset] = numeric[:, numeric_pos[col]]
                names.append(col)
                is_cat.append(False)
                offset += 1
        self.expanded_names = names
        self.is_cat_feature = np.asarray(is_cat, dtype=bool)
        return matrix

    def _fit_bins(self, X):
        self.bin_edges = []
        qs = np.linspace(0.0, 1.0, self.max_bins + 1)[1:-1]
        for j in range(X.shape[1]):
            if self.is_cat_feature[j]:
                e = np.asarray([0.5], dtype=np.float32)
            else:
                col = X[:, j]
                uniq = np.unique(col)
                if len(uniq) <= 1:
                    e = np.empty(0, dtype=np.float32)
                elif len(uniq) <= self.max_bins:
                    e = (uniq[:-1] + uniq[1:]) * 0.5
                else:
                    e = np.unique(np.quantile(col, qs).astype(np.float32))
            self.bin_edges.append(e)
        return self._transform_bins(X)

    def _transform_bins(self, X):
        out = np.empty(X.shape, dtype=np.uint8)
        for j, e in enumerate(self.bin_edges):
            if self.is_cat_feature[j]:
                out[:, j] = X[:, j].astype(np.uint8, copy=False)
            else:
                out[:, j] = np.searchsorted(e, X[:, j], side="right").astype(np.uint8)
        return out

    # ---------- tree building (unchanged) ----------
    def _build_tree(self, bins, grad, hess, rng):
        n, p = bins.shape
        row_n = max(1000, int(n * self.row_subsample))
        rows = rng.choice(n, size=min(n, row_n), replace=False)
        features = np.arange(p, dtype=np.int32)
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

    # ---------- compiled cache-free inference ----------
    def _compile_predictor(self):
        """Compile tree nodes and raw-field conversions for cache-free inference."""
        required = []
        required_map = {}
        compiled = []

        for tree in self.trees:
            nodes = []
            for row in tree:
                f = int(row[0])
                if f < 0:
                    nodes.append((-1, -1, 0.0, -1, -1, float(row[4])))
                    continue

                expanded = self.expanded_names[f]
                if "=" in expanded and expanded.split("=", 1)[0] in self.cat_cols:
                    col, cat = expanded.split("=", 1)
                    kind = 1
                else:
                    col, cat = expanded, None
                    kind = 0

                if col not in required_map:
                    required_map[col] = len(required)
                    if kind:
                        cats = self.categories[col]
                        category_codes = {value: i for i, value in enumerate(cats)}
                        required.append((col, 1, 0.0, category_codes))
                    else:
                        required.append((col, 0, self.numeric_medians.get(col, 0.0), None))

                value_index = required_map[col]
                category_code = -1
                if kind:
                    category_code = required[value_index][3].get(cat, -1)
                threshold = float(self.bin_edges[f][int(row[1])])
                nodes.append((value_index, category_code, threshold,
                              int(row[2]), int(row[3]), float(row[4])))
            compiled.append(tuple(nodes))

        self._compiled_trees = tuple(compiled)
        self._required_fields = tuple(required)

    def _predict_compiled(self, sample):
        """Run the precompiled trees directly; no memoization or expanded matrix."""
        values = [0.0] * len(self._required_fields)
        get = sample.get

        for i, (col, kind, median, category_codes) in enumerate(self._required_fields):
            raw = get(col)
            if kind:
                value = "__MISSING__" if raw is None else str(raw)
                values[i] = category_codes.get(value, -1)
            else:
                try:
                    value = float(raw)
                    values[i] = value if math.isfinite(value) else median
                except (TypeError, ValueError):
                    values[i] = median

        margin = self.base_score
        for nodes in self._compiled_trees:
            node = 0
            while True:
                feature_index, category_code, threshold, left, right, weight = nodes[node]
                if feature_index < 0:
                    margin += self.learning_rate * weight
                    break
                value = values[feature_index]
                if category_code >= 0:
                    node = right if value == category_code else left
                else:
                    node = left if value < threshold else right

        if margin >= 0.0:
            return 1.0 / (1.0 + math.exp(-min(margin, 35.0)))
        exp_margin = math.exp(max(margin, -35.0))
        return exp_margin / (1.0 + exp_margin)

    # ---------- baseline cache-free inference ----------
    def _predict_baseline(self, sample):
        """Expand selected features in the same order as bin_edges, bin, then traverse."""
        vals = []
        for expanded in self.expanded_names:
            if "=" in expanded and expanded.split("=", 1)[0] in self.cat_cols:
                col, category = expanded.split("=", 1)
                raw = sample.get(col, None)
                value = "__MISSING__" if raw is None else str(raw)
                vals.append(1.0 if value == category else 0.0)
            else:
                try:
                    value = float(sample.get(expanded, None))
                    vals.append(value if math.isfinite(value) else self.numeric_medians[expanded])
                except (TypeError, ValueError):
                    vals.append(self.numeric_medians[expanded])
        raw = np.asarray(vals, dtype=np.float32)
        bins = np.empty(len(raw), dtype=np.uint8)
        for j, edges in enumerate(self.bin_edges):
            bins[j] = np.searchsorted(edges, raw[j], side="right")
        margin = self.base_score
        for tree in self.trees:
            margin += self.learning_rate * self._tree_predict_one(bins, tree)
        return float(np.clip(_sigmoid(margin), 0.0, 1.0))

    # ---------- public API ----------
    def fit(self, X, y):
        y = np.asarray(y, dtype=np.float64)
        Xraw = self._raw_matrix_fit(X)
        rng = np.random.default_rng(self.random_state)
        keep = max(1, int(Xraw.shape[1] * self.col_subsample))
        selected = np.sort(rng.choice(Xraw.shape[1], size=keep, replace=False))
        Xraw = Xraw[:, selected]
        self.expanded_names = [self.expanded_names[i] for i in selected]
        self.is_cat_feature = self.is_cat_feature[selected]
        self.binned = self._fit_bins(Xraw)
        prior = np.clip(y.mean(), 1e-5, 1.0 - 1e-5)
        self.base_score = float(np.log(prior / (1.0 - prior)))
        margin = np.full(len(y), self.base_score, dtype=np.float64)
        self.trees = []
        for _ in range(self.n_estimators):
            prob = _sigmoid(margin)
            grad = prob - y
            hess = np.maximum(prob * (1.0 - prob), 1e-6)
            tree = self._build_tree(self.binned, grad, hess, rng)
            self.trees.append(tree)
            margin += self.learning_rate * self._tree_predict_batch(self.binned, tree)
        if self.inference_mode == "compiled":
            self._compile_predictor()
        return self

    def predict_probability(self, sample: dict) -> float:
        if self.inference_mode == "compiled":
            return self._predict_compiled(sample)
        return self._predict_baseline(sample)