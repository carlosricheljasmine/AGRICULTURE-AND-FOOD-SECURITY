# Crop Yield Forecasting and Agricultural Supply-Demand Optimization

An educational research prototype for the proposed study:

**Crop Yield Forecasting and Agricultural Supply-Demand Optimization Using Time-Series Modeling and Clustering with an Interactive Agribusiness Decision Support Dashboard**

## Features
- Interactive Streamlit dashboard
- Crop and regional filters
- Annual crop-yield trend visualization
- Baseline time-series trend forecast
- Regional production-versus-demand comparison
- K-means clustering of regions by yield and supply-demand balance
- CSV-based sample dataset

## Project structure
```text
agri_food_security_dashboard/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   └── agriculture_data.csv
└── src/
    ├── __init__.py
    ├── forecasting.py
    ├── clustering.py
    └── optimization.py
```

## Run locally
1. Install Python 3.10 or newer.
2. Extract this ZIP folder.
3. Open a terminal in the project folder.
4. Create and activate a virtual environment (recommended):
   - Windows: `python -m venv .venv` then `.venv\\Scripts\\activate`
   - macOS/Linux: `python3 -m venv .venv` then `source .venv/bin/activate`
5. Install dependencies: `pip install -r requirements.txt`
6. Start the app: `streamlit run app.py`

## Upload to GitHub
1. Create a new empty GitHub repository.
2. Extract the ZIP on your computer.
3. Upload the **contents** of the extracted project folder (not the ZIP alone).
4. Ensure `app.py`, `requirements.txt`, `README.md`, `data/`, and `src/` appear in the repository root.
5. For Streamlit Community Cloud, connect the repository and set the main file path to `app.py`.

## Dataset fields
- `year`: observation year
- `region`: sample region
- `crop`: crop name
- `yield_t_ha`: yield in tonnes per hectare
- `production_tons`: estimated production in tonnes
- `demand_tons`: estimated demand in tonnes

## Research and data limitations
The included CSV is **synthetic demonstration data**, not official government or farm records. Replace it with validated data from agricultural agencies, local government units, or surveyed farms before drawing research conclusions. The forecasting module is a linear-trend baseline, not a validated production-grade time-series model. Evaluate models using a chronological train/test split and metrics such as MAE, RMSE, and MAPE before reporting accuracy.

## Suggested future improvements
- Add weather, soil, fertilizer, and planted-area variables.
- Compare ARIMA, exponential smoothing, and machine-learning forecasts.
- Add model evaluation and confidence intervals.
- Add transport, storage, and price constraints to the supply-demand optimization model.
- Add user authentication and database integration if required.
