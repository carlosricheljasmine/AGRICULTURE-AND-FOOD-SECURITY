import numpy as np
import pandas as pd
import os

def generate_agri_data(seed=42, output_path="data/agri_supply_demand_data.csv"):
    np.random.seed(seed)
    
    regions = [
        {"region": "North_Valley", "lat": 16.5, "lon": 120.6, "soil_index": 0.82, "base_rainfall": 180, "population_m": 2.4},
        {"region": "Central_Plains", "lat": 15.4, "lon": 120.9, "soil_index": 0.91, "base_rainfall": 160, "population_m": 4.8},
        {"region": "Eastern_Highlands", "lat": 14.8, "lon": 121.5, "soil_index": 0.68, "base_rainfall": 240, "population_m": 1.3},
        {"region": "Southern_Basin", "lat": 13.9, "lon": 121.2, "soil_index": 0.85, "base_rainfall": 195, "population_m": 3.5},
        {"region": "Western_Coast", "lat": 15.0, "lon": 120.1, "soil_index": 0.74, "base_rainfall": 210, "population_m": 1.9},
        {"region": "Metro_Hub", "lat": 14.6, "lon": 121.0, "soil_index": 0.40, "base_rainfall": 170, "population_m": 13.5},
    ]
    
    crops = [
        {"crop": "Rice", "base_yield_t_ha": 4.5, "area_k_ha": 120, "per_capita_kg_mo": 9.5, "spoilage_rate": 0.03, "price_per_ton": 420},
        {"crop": "Maize", "base_yield_t_ha": 3.8, "area_k_ha": 85, "per_capita_kg_mo": 3.2, "spoilage_rate": 0.04, "price_per_ton": 310},
        {"crop": "Vegetables", "base_yield_t_ha": 12.0, "area_k_ha": 25, "per_capita_kg_mo": 5.5, "spoilage_rate": 0.18, "price_per_ton": 650},
    ]
    
    dates = pd.date_range(start="2019-01-01", end="2026-12-01", freq="MS")
    records = []
    
    for reg in regions:
        for crop in crops:
            # Metro hub has minimal farmland
            area_factor = 0.05 if reg["region"] == "Metro_Hub" else np.random.uniform(0.7, 1.3)
            cultivated_area = crop["area_k_ha"] * 1000 * area_factor
            
            for idx, dt in enumerate(dates):
                month = dt.month
                # Seasonal cycle (wet/dry monsoon pattern)
                seasonality = np.sin(2 * np.pi * (month - 3) / 12.0)
                rainfall = max(20, reg["base_rainfall"] + 90 * seasonality + np.random.normal(0, 25))
                temp_c = 27.5 + 2.5 * np.cos(2 * np.pi * (month - 5) / 12.0) + np.random.normal(0, 0.8)
                
                # Slight upward tech trend + climate shock noise
                tech_trend = 1.0 + 0.0015 * idx
                climate_penalty = 0.85 if (rainfall > 310 or rainfall < 50) else 1.0
                
                yield_t_ha = (
                    crop["base_yield_t_ha"]
                    * reg["soil_index"]
                    * tech_trend
                    * climate_penalty
                    * (1 + 0.12 * seasonality + np.random.normal(0, 0.05))
                )
                yield_t_ha = max(0.5, round(yield_t_ha, 3))
                
                gross_production_tons = cultivated_area * yield_t_ha
                net_supply_tons = gross_production_tons * (1 - crop["spoilage_rate"])
                
                # Demand driven by population + seasonal holiday spikes (Nov-Dec)
                holiday_boost = 1.15 if month in [11, 12] else 1.0
                demand_tons = (
                    reg["population_m"] * 1e6 * crop["per_capita_kg_mo"] / 1000.0
                ) * holiday_boost * np.random.uniform(0.96, 1.04)
                
                records.append({
                    "date": dt.strftime("%Y-%m-%d"),
                    "year": dt.year,
                    "month": month,
                    "region": reg["region"],
                    "lat": reg["lat"],
                    "lon": reg["lon"],
                    "crop": crop["crop"],
                    "soil_index": reg["soil_index"],
                    "rainfall_mm": round(rainfall, 1),
                    "temp_c": round(temp_c, 2),
                    "cultivated_area_ha": round(cultivated_area, 1),
                    "yield_t_ha": yield_t_ha,
                    "gross_production_tons": round(gross_production_tons, 1),
                    "net_supply_tons": round(net_supply_tons, 1),
                    "demand_tons": round(demand_tons, 1),
                    "surplus_deficit_tons": round(net_supply_tons - demand_tons, 1),
                    "price_per_ton": crop["price_per_ton"]
                })
                
    df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Dataset generated successfully: {output_path} ({len(df)} rows)")
    return df

if __name__ == "__main__":
    generate_agri_data()
