"""Rule-based decision support built on model outputs (transparent, auditable)."""
import pandas as pd

ACTIONS = {
    "Deficit": "Plan inbound supply (NFA buffer release / inter-provincial transfer) and prioritise input support to raise yields.",
    "Surplus": "Plan outbound logistics/storage, link farmers to buyers, and monitor farmgate price floors.",
    "Balanced": "Maintain current production support; monitor monthly for drift.",
}


def build(sd: pd.DataFrame, clusters: pd.DataFrame) -> pd.DataFrame:
    d = sd.join(clusters[["cluster", "yield_cv", "avg_yield"]])
    deficit = (-d.balance_ratio).clip(lower=0)
    surplus = d.balance_ratio.clip(lower=0)
    cv = (d.yield_cv - d.yield_cv.min()) / (d.yield_cv.max() - d.yield_cv.min() + 1e-9)
    d["priority_score"] = (100 * (0.7 * deficit / (deficit.max() + 1e-9)
                                  + 0.2 * surplus / (surplus.max() + 1e-9) + 0.1 * cv)).round(1)
    d["recommended_action"] = d.status.map(ACTIONS)
    d.loc[d.yield_cv > d.yield_cv.quantile(0.75), "recommended_action"] += \
        " High yield volatility: consider crop insurance and irrigation review."
    return d.sort_values("priority_score", ascending=False)


def report_md(horizon: int, bt: pd.DataFrame, dec: pd.DataFrame) -> str:
    m = bt.groupby("model")["MAPE_%"].mean().round(2)
    lines = ["# Agricultural Supply-Demand Decision Report",
             f"\nForecast horizon: next {horizon} quarters\n",
             "## Model evaluation (mean MAPE %, hold-out)", m.to_string(),
             "\n## Priority provinces\n",
             dec[["status", "balance_mt", "priority_score", "cluster"]].round(2).to_markdown()
             if _has_tabulate() else dec[["status", "balance_mt", "priority_score", "cluster"]].round(2).to_string(),
             "\n## Recommended actions\n"]
    lines += [f"- **{p}** ({r.status}): {r.recommended_action}" for p, r in dec.iterrows()]
    lines.append("\n_Forecasts are model estimates, not observed results._")
    return "\n".join(lines)


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False
