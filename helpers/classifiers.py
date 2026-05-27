import math
import numpy as np
import pandas as pd
from collections import Counter


def clf_prepare(df: pd.DataFrame, target_col: str) -> tuple[pd.DataFrame, pd.Series]:
    num_feature_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns if c != target_col
    ]
    sub = df[num_feature_cols + [target_col]].dropna()
    X = sub[num_feature_cols].reset_index(drop=True)
    y = sub[target_col].reset_index(drop=True)
    return X, y


def clf_majority_vote(results: dict) -> tuple:
    votes = Counter(results.values())
    winner = sorted(votes.keys(), key=lambda k: (-votes[k], str(k)))[0]
    grouped = {}
    for name, cls in results.items():
        grouped.setdefault(cls, []).append(name)
    return winner, grouped


def _euclidean(a, b) -> float:
    return sum((float(ai) - float(bi)) ** 2 for ai, bi in zip(a, b)) ** 0.5


def _manhattan(a, b) -> float:
    return sum(abs(float(ai) - float(bi)) for ai, bi in zip(a, b))


# ── k-NN ──────────────────────────────────────────────────────────────────────

def knn_predict(X_train: pd.DataFrame, y_train: pd.Series,
                x_new: list, k: int, dist_metric: str) -> tuple:
    dist_fn = _euclidean if dist_metric == "euklidesowa" else _manhattan
    k = min(k, len(X_train))
    dists = []
    for i in range(len(X_train)):
        d = dist_fn(X_train.iloc[i].tolist(), x_new)
        dists.append((d, y_train.iloc[i]))
    dists.sort(key=lambda t: t[0])
    neighbors = dists[:k]
    votes = Counter(nb[1] for nb in neighbors)
    max_votes = max(votes.values())
    candidates = [cls for cls, cnt in votes.items() if cnt == max_votes]
    if len(candidates) == 1:
        winner = candidates[0]
    else:
        avg_dist = {}
        for cls in candidates:
            ds = [d for d, c in neighbors if c == cls]
            avg_dist[cls] = sum(ds) / len(ds)
        winner = min(candidates, key=lambda c: (avg_dist[c], str(c)))
    return winner, {"votes": dict(votes)}


def knn_loo(X: pd.DataFrame, y: pd.Series, k: int, dist_metric: str) -> float:
    correct = 0
    n = len(X)
    for i in range(n):
        X_tr = X.drop(index=i).reset_index(drop=True)
        y_tr = y.drop(index=i).reset_index(drop=True)
        pred, _ = knn_predict(X_tr, y_tr, X.iloc[i].tolist(), k, dist_metric)
        if pred == y.iloc[i]:
            correct += 1
    return correct / n


# ── Naive Bayes ───────────────────────────────────────────────────────────────

def nb_fit(X: pd.DataFrame, y: pd.Series, eps: float) -> dict:
    classes = sorted(y.unique(), key=str)
    n = len(y)
    priors, means, variances = {}, {}, {}
    for cls in classes:
        mask = y == cls
        subset = X[mask]
        priors[cls] = mask.sum() / n
        means[cls] = {c: float(subset[c].mean()) for c in X.columns}
        variances[cls] = {
            c: max(float(((subset[c] - subset[c].mean()) ** 2).mean()), eps)
            for c in X.columns
        }
    return {"classes": classes, "priors": priors, "means": means, "vars": variances, "eps": eps}


def nb_predict(model: dict, x_new: list) -> tuple:
    cols = list(model["means"][model["classes"][0]].keys())
    log_scores = {}
    for cls in model["classes"]:
        log_p = math.log(model["priors"][cls])
        for j, col in enumerate(cols):
            mu = model["means"][cls][col]
            sigma2 = model["vars"][cls][col]
            sigma = sigma2 ** 0.5
            xi = float(x_new[j])
            exponent = -0.5 * ((xi - mu) / sigma) ** 2
            pdf = math.exp(exponent) / (sigma * (2 * math.pi) ** 0.5)
            pdf = max(pdf, 1e-300)
            log_p += math.log(pdf)
        log_scores[cls] = log_p
    winner = max(log_scores, key=log_scores.get)
    return winner, {"log_scores": log_scores}


def nb_loo(X: pd.DataFrame, y: pd.Series, eps: float) -> float:
    correct = 0
    n = len(X)
    for i in range(n):
        X_tr = X.drop(index=i).reset_index(drop=True)
        y_tr = y.drop(index=i).reset_index(drop=True)
        model = nb_fit(X_tr, y_tr, eps)
        pred, _ = nb_predict(model, X.iloc[i].tolist())
        if pred == y.iloc[i]:
            correct += 1
    return correct / n


# ── Decision Tree ─────────────────────────────────────────────────────────────

class TreeNode:
    def __init__(self):
        self.feature = None
        self.threshold = None
        self.is_leaf = False
        self.label = None
        self.left = None
        self.right = None


def _dt_entropy(y: pd.Series) -> float:
    n = len(y)
    if n == 0:
        return 0.0
    counts = Counter(y)
    h = 0.0
    for cnt in counts.values():
        p = cnt / n
        if p > 0:
            h -= p * math.log2(p)
    return h


def _dt_best_split(X: pd.DataFrame, y: pd.Series, max_features: int = None) -> tuple:
    best_ig, best_col, best_thresh = -1.0, None, None
    h_parent = _dt_entropy(y)
    n = len(y)
    cols = X.columns.tolist()
    if max_features is not None and max_features < len(cols):
        chosen = np.random.choice(len(cols), max_features, replace=False)
        cols = [cols[i] for i in chosen]
    for col in cols:
        thresholds = sorted(X[col].unique())
        for thresh in thresholds:
            mask = X[col] <= thresh
            n_l, n_r = mask.sum(), (~mask).sum()
            if n_l == 0 or n_r == 0:
                continue
            ig = h_parent - (n_l / n) * _dt_entropy(y[mask]) - (n_r / n) * _dt_entropy(y[~mask])
            if ig > best_ig:
                best_ig, best_col, best_thresh = ig, col, thresh
    return best_col, best_thresh, best_ig


def dt_build(X: pd.DataFrame, y: pd.Series,
             max_depth: int, min_samples_split: int, depth: int = 0,
             max_features: int = None) -> TreeNode:
    node = TreeNode()
    if len(y.unique()) == 1 or depth >= max_depth or len(y) < min_samples_split:
        node.is_leaf = True
        node.label = sorted(Counter(y).items(), key=lambda t: (-t[1], str(t[0])))[0][0]
        return node
    col, thresh, ig = _dt_best_split(X, y, max_features)
    if col is None or ig <= 0:
        node.is_leaf = True
        node.label = sorted(Counter(y).items(), key=lambda t: (-t[1], str(t[0])))[0][0]
        return node
    node.feature = col
    node.threshold = thresh
    mask = X[col] <= thresh
    node.left = dt_build(X[mask].reset_index(drop=True), y[mask].reset_index(drop=True),
                         max_depth, min_samples_split, depth + 1, max_features)
    node.right = dt_build(X[~mask].reset_index(drop=True), y[~mask].reset_index(drop=True),
                          max_depth, min_samples_split, depth + 1, max_features)
    return node


def dt_predict_single(node: TreeNode, x: dict):
    if node.is_leaf:
        return node.label
    if x[node.feature] <= node.threshold:
        return dt_predict_single(node.left, x)
    return dt_predict_single(node.right, x)


def dt_loo(X: pd.DataFrame, y: pd.Series, max_depth: int, min_samples_split: int) -> float:
    correct = 0
    n = len(X)
    for i in range(n):
        X_tr = X.drop(index=i).reset_index(drop=True)
        y_tr = y.drop(index=i).reset_index(drop=True)
        tree = dt_build(X_tr, y_tr, max_depth, min_samples_split)
        pred = dt_predict_single(tree, X.iloc[i].to_dict())
        if pred == y.iloc[i]:
            correct += 1
    return correct / n


# ── Random Forest ─────────────────────────────────────────────────────────────

def rf_fit(X: pd.DataFrame, y: pd.Series,
           n_trees: int, max_depth: int, min_samples_split: int) -> list:
    trees = []
    n = len(X)
    max_features = max(1, int(X.shape[1] ** 0.5))
    for i in range(n_trees):
        np.random.seed(i)
        idx = np.random.choice(n, n, replace=True)
        X_boot = X.iloc[idx].reset_index(drop=True)
        y_boot = y.iloc[idx].reset_index(drop=True)
        trees.append(dt_build(X_boot, y_boot, max_depth, min_samples_split, max_features=max_features))
    return trees


def rf_predict_single(trees: list, x: dict) -> tuple:
    votes = Counter(dt_predict_single(t, x) for t in trees)
    winner = sorted(votes.keys(), key=lambda k: (-votes[k], str(k)))[0]
    return winner, {"votes": dict(votes)}


def rf_loo(X: pd.DataFrame, y: pd.Series,
           n_trees: int, max_depth: int, min_samples_split: int) -> float:
    correct = 0
    n = len(X)
    for i in range(n):
        X_tr = X.drop(index=i).reset_index(drop=True)
        y_tr = y.drop(index=i).reset_index(drop=True)
        trees = rf_fit(X_tr, y_tr, n_trees, max_depth, min_samples_split)
        pred, _ = rf_predict_single(trees, X.iloc[i].to_dict())
        if pred == y.iloc[i]:
            correct += 1
    return correct / n


# ── Logistic Regression ───────────────────────────────────────────────────────

def _lr_sigmoid(z: float) -> float:
    z = max(-500.0, min(500.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def _lr_fit_binary(X: pd.DataFrame, y_binary: list,
                   lr: float, max_iters: int, tol: float) -> tuple:
    n, m = len(X), X.shape[1]
    cols = X.columns.tolist()
    w = [0.0] * m
    b = 0.0
    for _ in range(max_iters):
        grad_w = [0.0] * m
        grad_b = 0.0
        for i in range(n):
            xi = X.iloc[i].tolist()
            z = sum(w[j] * float(xi[j]) for j in range(m)) + b
            y_hat = _lr_sigmoid(z)
            err = y_hat - y_binary[i]
            for j in range(m):
                grad_w[j] += err * float(xi[j])
            grad_b += err
        grad_w = [g / n for g in grad_w]
        grad_b /= n
        new_w = [w[j] - lr * grad_w[j] for j in range(m)]
        new_b = b - lr * grad_b
        if max(abs(new_w[j] - w[j]) for j in range(m)) < tol and abs(new_b - b) < tol:
            w, b = new_w, new_b
            break
        w, b = new_w, new_b
    return w, b


def lr_fit_ovr(X: pd.DataFrame, y: pd.Series,
               lr: float, max_iters: int, tol: float) -> dict:
    classes = sorted(y.unique(), key=str)
    weights, biases = {}, {}
    for cls in classes:
        y_bin = [1 if v == cls else 0 for v in y]
        w, b = _lr_fit_binary(X, y_bin, lr, max_iters, tol)
        weights[cls] = w
        biases[cls] = b
    return {"classes": classes, "weights": weights, "biases": biases}


def lr_predict_single(model: dict, x_new: list) -> tuple:
    scores = {}
    for cls in model["classes"]:
        w = model["weights"][cls]
        b = model["biases"][cls]
        z = sum(w[j] * float(x_new[j]) for j in range(len(w))) + b
        scores[cls] = _lr_sigmoid(z)
    winner = max(scores, key=scores.get)
    return winner, {"scores": scores}


def lr_loo(X: pd.DataFrame, y: pd.Series, lr: float, max_iters: int, tol: float) -> float:
    correct = 0
    n = len(X)
    for i in range(n):
        X_tr = X.drop(index=i).reset_index(drop=True)
        y_tr = y.drop(index=i).reset_index(drop=True)
        model = lr_fit_ovr(X_tr, y_tr, lr, max_iters, tol)
        pred, _ = lr_predict_single(model, X.iloc[i].tolist())
        if pred == y.iloc[i]:
            correct += 1
    return correct / n
