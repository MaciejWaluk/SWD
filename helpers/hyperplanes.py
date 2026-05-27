import numpy as np
import pandas as pd
from collections import Counter


def axp_prepare(df, target_col):
    num_feature_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != target_col]
    sub = df[num_feature_cols + [target_col]].dropna()
    X = sub[num_feature_cols].reset_index(drop=True)
    y = sub[target_col].reset_index(drop=True)
    return X, y


def axp_best_split(X, y, active_indices):
    # Klucz porównania: (czystość, liczba dominującej klasy) — preferuj strony jednoklasowe
    best = None  # (purity, main_count, col, threshold, direction, separated_list, main_class)

    for col in X.columns:
        vals = sorted(set(float(X.iloc[i][col]) for i in active_indices))
        if len(vals) < 2:
            continue
        for t in vals[:-1]:
            for direction, pred in [
                ("gt", lambda i, col=col, t=t: float(X.iloc[i][col]) > t),
                ("le", lambda i, col=col, t=t: float(X.iloc[i][col]) <= t),
            ]:
                side = [i for i in active_indices if pred(i)]
                if not side:
                    continue
                counts = Counter(y.iloc[i] for i in side)
                main_cls, main_cnt = counts.most_common(1)[0]
                purity = main_cnt / len(side)
                key = (purity, main_cnt)
                if best is None or key > (best[0], best[1]):
                    best = (purity, main_cnt, col, t, direction, side, main_cls)

    if best is None:
        return None
    purity, main_cnt, col, t, direction, separated, main_class = best
    return {
        "feature": col, "threshold": t, "direction": direction,
        "separated": separated, "score": main_cnt,
        "n_separated": len(separated), "main_class": main_class,
    }


def axp_fit(X, y, max_iters=50):
    n = len(X)
    active = list(range(n))
    hyperplanes = []
    codes = [[] for _ in range(n)]
    hit_limit = False

    for step in range(max_iters):
        if not active:
            break
        split = axp_best_split(X, y, active)
        if split is None:
            break
        sep_set = set(split["separated"])
        for i in range(n):
            codes[i].append(1 if i in sep_set else 0)
        hyperplanes.append({k: split[k] for k in
                            ["feature", "threshold", "direction", "n_separated", "main_class"]})
        active = [i for i in active if i not in sep_set]
        if step == max_iters - 1 and active:
            hit_limit = True

    return hyperplanes, codes, active, hit_limit


def axp_check_separability(codes, y):
    mapping = {}
    for i, code in enumerate(codes):
        key = tuple(code)
        mapping.setdefault(key, set()).add(y.iloc[i])
    conflicts = {k: v for k, v in mapping.items() if len(v) > 1}
    return len(conflicts) == 0, len(conflicts), mapping
