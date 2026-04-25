import numpy as np
import pandas as pd
from scipy.stats import beta


def empirical_prior_from_data(df, hit_col="hit"):
    """
    用整体数据估一个弱 Empirical Bayes prior
    """
    k = df[hit_col].sum()
    n = len(df)
    p = k / max(n, 1)

    strength = 10.0
    alpha = p * strength + 1.0
    beta_ = (1 - p) * strength + 1.0
    return alpha, beta_


def bayes_posterior_stats(k, n, alpha, beta_, ci=0.95):
    """
    返回 posterior mean + credible interval
    """
    a = k + alpha
    b = (n - k) + beta_

    mean = a / (a + b)
    lo = beta.ppf((1 - ci) / 2, a, b)
    hi = beta.ppf(1 - (1 - ci) / 2, a, b)
    return mean, lo, hi


def add_bayes_winrate(
    df,
    group_cols=("symbol", "side", "T_minutes", "delta"),
    hit_col="hit",
    ci=0.95,
):
    """
    给每个事件条件加：
    - p_bayes
    - ci_lo / ci_hi
    - n_samples
    """
    df = df.copy()

    alpha0, beta0 = empirical_prior_from_data(df, hit_col)

    rows = []
    for keys, g in df.groupby(list(group_cols)):
        n = len(g)
        k = g[hit_col].sum()

        p_bayes, lo, hi = bayes_posterior_stats(
            k, n, alpha0, beta0, ci=ci
        )

        row = dict(zip(group_cols, keys))
        row.update(
            {
                "n_samples": int(n),
                "n_hits": int(k),
                "p_bayes": float(p_bayes),
                "ci_lo": float(lo),
                "ci_hi": float(hi),
                "ci_width": float(hi - lo),
            }
        )
        rows.append(row)

    return pd.DataFrame(rows)
