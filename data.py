"""Data loading and SYNTHETIC sample-data generation.

Replace the sample with real data (e.g., PSA OpenSTAT / BAS rice & corn
production, PAGASA rainfall, DA price monitoring) using the same columns.
"""
import numpy as np
import pandas as pd

REQUIRED = ["province", "year", "quarter", "area_harvested_ha", "production_mt",
            "rainfall_mm", "farmgate_price_php_kg", "consumption_mt"]

# province: (base yield mt/ha, base area ha/qtr, mean rain mm/qtr, population)
_PROV = {
    "Nueva Ecija": (4.6, 60000, 300, 2.3e6), "Isabela": (4.3, 55000, 280, 1.7e6),
    "Pangasinan": (4.1, 50000, 320, 3.0e6), "Iloilo": (3.9, 40000, 350, 2.5e6),
    "Cotabato": (3.8, 38000, 310, 1.4e6), "Bulacan": (4.2, 22000, 290, 3.8e6),
    "Leyte": (3.4, 25000, 380, 1.9e6), "Davao del Sur": (3.7, 18000, 330, 2.2e6),
    "Ilocos Norte": (4.4, 12000, 220, 0.6e6), "Palawan": (3.2, 20000, 340, 1.1e6),
    "Camarines Sur": (3.3, 24000, 400, 2.1e6), "Bukidnon": (3.6, 16000, 300, 1.5e6),
}


def generate_sample(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    season = np.array([0.88, 1.12, 1.00, 0.97])  # Q1 dry .. Q2 wet harvest
    rows = []
    for p, (by, ba, rm, pop) in _PROV.items():
        vol = rng.uniform(0.03, 0.09)
        for t, (y, q) in enumerate((y, q) for y in range(2012, 2025) for q in range(1, 5)):
            rain = max(40, rm * (1.25 if q in (2, 3) else 0.75) + rng.normal(0, 40))
            yld = by * (1 + 0.012 * t / 4) * season[q - 1] * (1 + 0.0003 * (rain - rm)) \
                  * (1 + rng.normal(0, vol))
            area = ba * rng.uniform(0.9, 1.1) * (1.3 if q in (2, 4) else 0.7)
            prod = yld * area
            price = 17 + 0.35 * t / 4 - 2.5 * (yld / by - 1) + rng.normal(0, 0.6)
            cons = pop * 0.032 * (1.008 ** (t / 4)) * rng.uniform(0.97, 1.03)
            rows.append([p, y, q, round(area), round(prod), round(rain, 1),
                         round(price, 2), round(cons)])
    return pd.DataFrame(rows, columns=REQUIRED)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df = df.copy()
    df["date"] = pd.PeriodIndex(df["year"].astype(str) + "Q" + df["quarter"].astype(str),
                                freq="Q").to_timestamp()
    df["yield_mt_ha"] = df["production_mt"] / df["area_harvested_ha"]
    return df.sort_values(["province", "date"]).reset_index(drop=True)


def load(file=None) -> pd.DataFrame:
    return prepare(pd.read_csv(file) if file is not None else generate_sample())


if __name__ == "__main__":
    generate_sample().to_csv("data/sample_rice_production.csv", index=False)
