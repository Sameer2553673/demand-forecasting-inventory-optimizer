import numpy as np
import pandas as pd
from scipy.stats import norm

HOLDING_RATE = 0.25   # per year, share of unit cost
P = 2                 # protection period in weeks (review period + lead time)


def build_arrays(test, policy):
    """Turn test-period forecasts into product x week arrays for fast simulation."""
    def wide(col):
        return test.pivot(index="item_id", columns="wm_yr_wk", values=col)

    D_df, MA_df, LG_df = wide("sales"), wide("ma_4"), wide("lightgbm")
    items = D_df.dropna().index.intersection(MA_df.dropna().index).intersection(LG_df.dropna().index)
    p = policy.set_index("item_id").loc[items]
    return {
        "D": D_df.loc[items].to_numpy(float),
        "MA": MA_df.loc[items].to_numpy(float),
        "LG": LG_df.loc[items].to_numpy(float),
        "cost": p["unit_cost"].to_numpy(),
        "margin": (p["price"] - p["unit_cost"]).to_numpy(),
        "sigma": p["sigma_week"].to_numpy(),
        "abc": p["ABC"].to_numpy(),
    }


def simulate(D, S, f):
    """Weekly review: receive last week's order, order up to S, meet demand."""
    n, T = D.shape
    on_hand = np.maximum(S[:, 0] - f[:, 0], 0)
    arriving = np.zeros(n)
    sold = np.zeros((n, T))
    end_inv = np.zeros((n, T))
    for t in range(T):
        on_hand = on_hand + arriving
        arriving = np.maximum(S[:, t] - on_hand, 0).round()
        sold[:, t] = np.minimum(on_hand, D[:, t])
        on_hand = on_hand - sold[:, t]
        end_inv[:, t] = on_hand
    return sold, D - sold, end_inv


def evaluate(a, S, f):
    D = a["D"]
    sold, lost, inv = simulate(D, S, f)
    inv_value = (inv * a["cost"][:, None]).sum(axis=0).mean()
    holding = inv_value * HOLDING_RATE * D.shape[1] / 52
    lost_margin = (lost * a["margin"][:, None]).sum()
    metrics = {
        "Fill rate": sold.sum() / D.sum(),
        "Stockout weeks": (lost > 0.5).mean(),
        "Avg inventory ($)": inv_value,
        "Holding cost ($)": holding,
        "Lost margin ($)": lost_margin,
        "Total cost ($)": holding + lost_margin,
    }
    fill_by_abc = {g: sold[a["abc"] == g].sum() / D[a["abc"] == g].sum() for g in "ABC"}
    return metrics, fill_by_abc


def smart_targets(a, service_levels):
    """LightGBM forecast + safety stock sized by each product's ABC service level and uncertainty."""
    sl = pd.Series(a["abc"]).map(service_levels).to_numpy()
    ss = norm.ppf(sl) * a["sigma"] * np.sqrt(P)
    return a["LG"] * P + ss[:, None], a["LG"]


def rule_targets(a, weeks_cover):
    """Uniform rule: keep N weeks of the 4-week average for every product."""
    return a["MA"] * weeks_cover, a["MA"]