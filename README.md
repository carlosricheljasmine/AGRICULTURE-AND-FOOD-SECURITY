# Advanced Agriculture and Food Security Decision Support System

**Proposed research title:** Crop Yield Forecasting and Agricultural Supply-Demand Optimization Using Time-Series Modeling and Clustering with an Interactive Agribusiness Decision Support Dashboard

## Features
- Streamlit interactive dashboard with crop and region filters.
- Weather, soil pH, fertilizer, planted-area, production, demand, price, transport-cost, and storage-capacity variables.
- Forecast model comparison: linear trend, ARIMA, Exponential Smoothing, and Random Forest.
- Chronological holdout evaluation using MAE, RMSE, and MAPE.
- Multi-year yield forecast with approximate residual-based prediction bands.
- K-Means regional clustering.
- Linear-programming distribution prototype with supply, demand, storage, and transport-cost constraints.
- SQLite user registration and login with salted PBKDF2 password hashes.
- CSV download for filtered data.

## Project structure
```text
Agri_Food_Security_Advanced/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/agriculture_data.csv
└── src/
    ├── __init__.py
    ├── auth.py
    ├── forecasting.py
    ├── analytics.py
    └── optimization.py
```

## Run on Windows
1. Install Python 3.10 or newer.
2. Extract this ZIP.
3. Open Command Prompt inside the extracted folder.
4. Run:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   streamlit run app.py
   ```
5. In the app, register your own username and password, then log in.

## Run on macOS/Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Upload to GitHub
Create a repository, extract the ZIP, and upload the contents of this folder. Keep `app.py`, `requirements.txt`, `README.md`, `data/`, and `src/` at the repository root. Do not upload `.venv/`, generated SQLite databases, passwords, or private data.

## Deploy
For Streamlit Community Cloud, connect the GitHub repository and set the main file path to `app.py`. The local SQLite authentication is suitable for a classroom prototype only. For multi-user cloud deployment, use a managed database and production-grade authentication/secrets.

## Data dictionary
| Field | Description |
|---|---|
| year | Annual observation year |
| region | Agricultural region/district |
| crop | Crop type |
| yield_t_ha | Crop yield, tonnes per hectare |
| production_tons | Estimated production, tonnes |
| demand_tons | Estimated demand, tonnes |
| rainfall_mm | Annual rainfall, mm |
| temperature_c | Average temperature, °C |
| soil_ph | Soil pH |
| fertilizer_kg_ha | Fertilizer application, kg/ha |
| planted_area_ha | Planted area, hectares |
| farmgate_price_per_ton | Indicative farm-gate price per tonne |
| transport_cost_per_ton | Illustrative transport cost per tonne |
| storage_capacity_tons | Illustrative storage capacity, tonnes |

## Research cautions
The bundled CSV is synthetic demonstration data and must not be represented as official agricultural statistics. Replace it with validated records and document sources, units, collection dates, missing-data treatment, and geographic coverage.

The model comparison uses a chronological two-observation holdout. This is a teaching baseline, not a robust validation study; use rolling-origin backtesting and compare against naïve baselines for formal research. Prediction bands are approximate residual-based ranges, not calibrated confidence intervals. The distribution optimization is a simplified linear program; it uses estimated regional surplus, deficits, storage limits, and transport costs, but not a full route network, spoilage, vehicle capacity, contracts, or dynamic prices.

## Suggested research extensions
- Add verified weather station, soil laboratory, fertilizer, and farm survey datasets.
- Add crop calendars, irrigation, pests, and extreme-weather indicators.
- Use rolling-origin validation and report MAE, RMSE, MAPE, and prediction interval coverage.
- Add distance matrices, road capacity, vehicle types, fuel costs, storage losses, and price floors/ceilings to the optimization.
- Replace local SQLite authentication for public deployment and add role-based access, audit logs, backups, and secure secret management.
