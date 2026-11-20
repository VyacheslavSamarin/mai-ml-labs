"""Учебные реализации. NumPy выполняет матричные операции, SciPy оптимизирует логлосс."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.spatial.distance import cdist


class KNN:
    def __init__(self, task, n_neighbors=5, weights="uniform", p=2):
        self.task = task
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.p = p

    def fit(self, X, y):
        self.X_ = np.asarray(X, dtype=float)
        if self.task == "classification":
            self.classes_, self.y_ = np.unique(y, return_inverse=True)
        else:
            self.y_ = np.asarray(y, dtype=float)
        return self

    def predict(self, X):
        parts = []
        for start in range(0, len(X), 128):
            # Сортировка стабильна при равных расстояниях, память ограничена размером блока.
            distances = cdist(np.asarray(X[start:start + 128]), self.X_, "minkowski", p=self.p)
            neighbors = np.argsort(distances, axis=1, kind="stable")[:, :self.n_neighbors]
            nearest = np.take_along_axis(distances, neighbors, axis=1)
            weights = np.ones_like(nearest)
            if self.weights == "distance":
                zeros = nearest == 0
                weights = np.divide(1, nearest, out=np.zeros_like(nearest), where=~zeros)
                weights = np.where(zeros.any(axis=1, keepdims=True), zeros, weights)
            values = self.y_[neighbors]
            if self.task == "classification":
                votes = (weights[:, :, None] * (values[:, :, None] == np.arange(len(self.classes_)))).sum(axis=1)
                parts.append(self.classes_[votes.argmax(axis=1)])
            else:
                parts.append(np.average(values, axis=1, weights=weights))
        return np.concatenate(parts)


class Linear:
    def fit(self, X, y):
        # Центрирование отделяет свободный член от коэффициентов.
        X = np.asarray(X, dtype=float)
        center = X.mean(axis=0)
        self.coef_ = np.linalg.lstsq(X - center, y - np.mean(y), rcond=None)[0]
        self.intercept_ = np.mean(y) - center @ self.coef_
        return self

    def predict(self, X):
        return X @ self.coef_ + self.intercept_


class Logistic:
    def __init__(self, C=1.0):
        self.C = C

    def fit(self, X, y):
        self.classes_, indices = np.unique(y, return_inverse=True)
        design = np.column_stack((np.asarray(X, dtype=float), np.ones(len(X))))
        labels = np.eye(len(self.classes_))[indices]
        shape = (design.shape[1], len(self.classes_))
        alpha = 1 / (self.C * len(X))

        def objective(flat):
            weights = flat.reshape(shape)
            scores = design @ weights
            log_prob = scores - logsumexp(scores, axis=1, keepdims=True)
            loss = -(labels * log_prob).sum(axis=1).mean() + 0.5 * alpha * np.square(weights[:-1]).sum()
            gradient = design.T @ (np.exp(log_prob) - labels) / len(X)
            gradient[:-1] += alpha * weights[:-1]
            return loss, gradient.ravel()

        solution = minimize(objective, np.zeros(shape).ravel(), jac=True, method="L-BFGS-B",
                            options={"maxiter": 4000, "ftol": 1e-11, "gtol": 1e-6})
        if not solution.success:
            raise RuntimeError(solution.message)
        self.weights_ = solution.x.reshape(shape)
        return self

    def predict(self, X):
        scores = np.asarray(X) @ self.weights_[:-1] + self.weights_[-1]
        return self.classes_[scores.argmax(axis=1)]


@dataclass
class Node:
    value: np.ndarray | float
    feature: int = 0
    threshold: float = 0.0
    left: "Node | None" = None
    right: "Node | None" = None


class Tree:
    """CART с Gini или суммой квадратов ошибок и бинарными разбиениями."""

    def __init__(self, task, max_depth=None, min_samples_leaf=1, max_features=None, random_state=42):
        self.task = task
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.rng_ = np.random.default_rng(self.random_state)
        if self.task == "classification":
            self.classes_, labels = np.unique(y, return_inverse=True)
            targets = np.eye(len(self.classes_))[labels]
        else:
            targets = np.asarray(y, dtype=float)
        self.root_ = self._grow(X, targets, 0)
        return self

    def _split(self, X, y):
        n, d = X.shape
        if self.max_features == "sqrt":
            candidates = self.rng_.permutation(d)
            feature_budget = max(1, int(np.sqrt(d)))
        elif self.max_features == 0.5:
            candidates = self.rng_.permutation(d)
            feature_budget = max(1, d // 2)
        else:
            candidates = np.arange(d)
            feature_budget = d

        # Сумма взвешенных нечистот эквивалентна максимизации суммы ниже.
        if y.ndim == 2:
            parent = np.square(y.sum(axis=0)).sum() / n
        else:
            parent = 0.0
            y = y - y.mean()
        # Разрешаем нулевой прирост: выигрыш может появиться в дочерних узлах.
        best_gain, best = -np.inf, None
        min_leaf = self.min_samples_leaf
        for tested, feature in enumerate(candidates, 1):
            order = np.argsort(X[:, feature], kind="stable")
            values = X[order, feature]
            cuts = np.flatnonzero(values[:-1] < values[1:]) + 1
            cuts = cuts[(cuts >= min_leaf) & (cuts <= n - min_leaf)]
            if cuts.size:
                cumulative = y[order].cumsum(axis=0)
                left = cumulative[cuts - 1]
                right = cumulative[-1] - left
                if y.ndim == 2:
                    left = np.square(left).sum(axis=1)
                    right = np.square(right).sum(axis=1)
                else:
                    left = np.square(left)
                    right = np.square(right)
                gains = left / cuts + right / (n - cuts) - parent
                winner = gains.argmax()
                if gains[winner] > best_gain:
                    cut = cuts[winner]
                    best_gain = gains[winner]
                    lower, upper = values[cut - 1], values[cut]
                    midpoint = lower / 2 + upper / 2
                    # При округлении вверх порог должен остаться строго меньше upper.
                    best = (feature, midpoint if midpoint < upper else lower)
            if tested >= feature_budget and best is not None:
                break
        return best

    def _grow(self, X, y, depth):
        node = Node(y.mean(axis=0))
        if len(y) < 2 * self.min_samples_leaf or np.all(y == y[0]):
            return node
        if self.max_depth is not None and depth >= self.max_depth:
            return node
        split = self._split(X, y)
        if split is not None:
            node.feature, node.threshold = split
            left = X[:, node.feature] <= node.threshold
            node.left = self._grow(X[left], y[left], depth + 1)
            node.right = self._grow(X[~left], y[~left], depth + 1)
        return node

    def _leaves(self, X):
        def find_leaf(row):
            node = self.root_
            while node.left is not None:
                node = node.left if row[node.feature] <= node.threshold else node.right
            return node

        return [find_leaf(row) for row in np.asarray(X)]

    def predict_proba(self, X):
        return np.asarray([node.value for node in self._leaves(X)])

    def predict(self, X):
        values = self.predict_proba(X)
        if self.task == "classification":
            return self.classes_[values.argmax(axis=1)]
        return values


class Forest:
    def __init__(self, task, n_estimators=100, max_depth=None, min_samples_leaf=1,
                 max_features=None, random_state=42):
        self.task = task
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, X, y):
        rng = np.random.default_rng(self.random_state)
        X, y = np.asarray(X), np.asarray(y)
        self.trees_ = []
        if self.task == "classification":
            self.classes_ = np.unique(y)
        for _ in range(self.n_estimators):
            rows = rng.integers(len(X), size=len(X))
            tree = Tree(self.task, self.max_depth, self.min_samples_leaf,
                        self.max_features, int(rng.integers(2**31)))
            self.trees_.append(tree.fit(X[rows], y[rows]))
        return self

    def predict(self, X):
        if self.task == "regression":
            return np.mean([tree.predict(X) for tree in self.trees_], axis=0)
        probabilities = np.zeros((len(X), len(self.classes_)))
        for tree in self.trees_:
            columns = np.searchsorted(self.classes_, tree.classes_)
            probabilities[:, columns] += tree.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]


class Boosting:
    def __init__(self, task, n_estimators=100, learning_rate=0.1, max_depth=3,
                 min_samples_leaf=1, random_state=42):
        self.task = task
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state

    def _tree(self, X, residual):
        return Tree("regression", self.max_depth, self.min_samples_leaf,
                    random_state=self.random_state).fit(X, residual)

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        self.stages_ = []
        if self.task == "regression":
            self.start_ = y.mean()
            scores = np.full(len(X), self.start_)
            for _ in range(self.n_estimators):
                tree = self._tree(X, y - scores)
                scores += self.learning_rate * tree.predict(X)
                self.stages_.append([tree])
            return self

        self.classes_, indices = np.unique(y, return_inverse=True)
        n_classes = len(self.classes_)
        targets = np.eye(n_classes)[indices]
        self.start_ = np.log(targets.mean(axis=0))
        scores = np.tile(self.start_, (len(X), 1))
        for _ in range(self.n_estimators):
            prob = np.exp(scores - logsumexp(scores, axis=1, keepdims=True))
            residuals = targets - prob
            stage = []
            for k in range(n_classes):
                tree = self._tree(X, residuals[:, k])
                leaves = tree._leaves(X)
                groups = {}
                for i, leaf in enumerate(leaves):
                    groups.setdefault(id(leaf), []).append(i)
                # Один шаг Ньютона в листе для многоклассового логлосса.
                for rows in groups.values():
                    p = prob[rows, k]
                    curvature = (p * (1 - p)).sum()
                    update = residuals[rows, k].sum() / curvature if curvature > 1e-12 else 0.0
                    leaves[rows[0]].value = update * (n_classes - 1) / n_classes
                scores[:, k] += self.learning_rate * np.asarray([leaf.value for leaf in leaves])
                stage.append(tree)
            self.stages_.append(stage)
        return self

    def predict(self, X):
        if self.task == "regression":
            return self.start_ + self.learning_rate * sum(stage[0].predict(X) for stage in self.stages_)
        scores = np.tile(self.start_, (len(X), 1))
        for stage in self.stages_:
            scores += self.learning_rate * np.column_stack([tree.predict(X) for tree in stage])
        return self.classes_[scores.argmax(axis=1)]
