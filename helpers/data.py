import io
import pandas as pd
import numpy as np


def detect_separator(text: str) -> str:
    lines = [l for l in text.splitlines() if l.strip() and not l.strip().startswith("#")]
    if not lines:
        return ","
    sample = lines[0]
    counts = {"\t": sample.count("\t"), ";": sample.count(";"), " ": sample.count(" ")}
    return max(counts, key=counts.get)


def parse_text_data(text: str, has_header: bool) -> pd.DataFrame:
    lines = [l for l in text.splitlines() if not l.strip().startswith("#")]
    clean = "\n".join(lines)
    sep = detect_separator(clean)
    df = pd.read_csv(
        io.StringIO(clean),
        sep=sep,
        header=0 if has_header else None,
        engine="python",
        skipinitialspace=True,
    )
    if not has_header:
        df.columns = [f"col_{i+1}" for i in range(df.shape[1])]
    # try numeric conversion per column
    for c in df.columns:
        try:
            df[c] = pd.to_numeric(df[c])
        except (ValueError, TypeError):
            pass
    return df


def text_to_numeric(df: pd.DataFrame, col: str, method: str) -> tuple[pd.DataFrame, dict]:
    """Replace text categories with integers. Returns modified df and mapping dict."""
    df = df.copy()
    vals = df[col].astype(str)
    if method == "Kolejność alfabetyczna":
        categories = sorted(vals.unique())
    else:
        seen = []
        for v in vals:
            if v not in seen:
                seen.append(v)
        categories = seen
    mapping = {cat: i + 1 for i, cat in enumerate(categories)}
    df[col] = vals.map(mapping)
    return df, mapping


def discretize(df: pd.DataFrame, col: str, n_bins: int) -> pd.DataFrame:
    """Discretize real column into n_bins equal-width bins. Bins: (a, b], except first [a, b]."""
    df = df.copy()
    col_vals = df[col].dropna().astype(float)
    min_v, max_v = col_vals.min(), col_vals.max()
    width = (max_v - min_v) / n_bins
    def assign_bin(x):
        if pd.isna(x):
            return np.nan
        x = float(x)
        if x == min_v:
            return 1
        bin_idx = int((x - min_v) / width)
        if bin_idx >= n_bins:
            bin_idx = n_bins - 1
        return bin_idx + 1
    df[col] = df[col].apply(assign_bin)
    return df


def standardize(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """(value - mean) / std  – computed manually without sklearn."""
    df = df.copy()
    vals = df[col].dropna().astype(float)
    n = len(vals)
    mean = sum(vals) / n
    variance = sum((v - mean) ** 2 for v in vals) / n
    std = variance ** 0.5
    if std == 0:
        df[col] = 0.0
    else:
        df[col] = df[col].apply(lambda x: (float(x) - mean) / std if pd.notna(x) else np.nan)
    return df


def rescale(df: pd.DataFrame, col: str, a: float, b: float) -> pd.DataFrame:
    """Linear rescale from original <min,max> to <a,b>."""
    df = df.copy()
    vals = df[col].dropna().astype(float)
    min_v, max_v = vals.min(), vals.max()
    rng = max_v - min_v
    if rng == 0:
        df[col] = (a + b) / 2
    else:
        df[col] = df[col].apply(
            lambda x: a + (float(x) - min_v) * (b - a) / rng if pd.notna(x) else np.nan
        )
    return df


def highlight_outliers(df: pd.DataFrame, col: str, pct: float):
    """Return (min_indices, max_indices) sets for bottom/top pct% of values."""
    vals = df[col].dropna().astype(float).sort_values()
    n = len(vals)
    k = max(1, int(np.ceil(n * pct / 100)))
    min_idx = set(vals.iloc[:k].index)
    max_idx = set(vals.iloc[-k:].index)
    return min_idx, max_idx
