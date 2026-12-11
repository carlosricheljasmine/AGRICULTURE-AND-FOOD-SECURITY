# 🌾 Crop Yield Forecasting & Agricultural Supply-Demand Decision Support Dashboard

Capstone Project 1 (BSIS) — Domain: Agriculture and Food Security.
Time-series forecasting (Holt-Winters, with a seasonal-naive baseline) + K-Means clustering
→ interactive Streamlit dashboard with supply-demand recommendations.

> ⚠️ `data/sample_rice_production.csv` is **synthetic** (for development/demo only).
> Replace it with real data (PSA OpenSTAT, DA-BAS, PAGASA, DA price monitoring) before reporting any findings.

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
pytest -q
```

## Data format (CSV, one row per province-quarter)
`province, year, quarter, area_harvested_ha, production_mt, rainfall_mm, farmgate_price_php_kg, consumption_mt`
(Upload via the sidebar. Min. ~5 years of quarterly data per province.)

## Modules (match guideline Section V)
| Tab | Module |
|---|---|
| 1 | Data exploration (summary stats, distributions, missing values) |
| 2 | Data mining (forecast back-test: MAE/RMSE/MAPE; clustering: silhouette) |
| 3 | Interactive visualization (filters, drill-down, forecast overlay, correlations) |
| 4 | Interpretation & insights |
| 5 | Decision support (surplus/deficit status, priority score, actions) |
| 6 | Reporting (Markdown + CSV downloads) |

## Deploy on Streamlit Community Cloud
1. Push to GitHub. 2. share.streamlit.io → **New app** → select repo, branch `main`, file `app.py`. 3. Deploy.

## Push to GitHub
```bash
git init && git add . && git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/<you>/agri-supply-demand-dss.git
git push -u origin main
```

## To do for Capstone 2
Real dataset + permission letter, ARIMA/Prophet comparison, tuned thresholds from DA stakeholders, user-acceptance testing (e.g., SUS), database (PostgreSQL) layer.

## Troubleshooting deployment
- `requirements.txt`, `app.py`, and the `agrilib/` folder must be in the **repo root** (not inside a sub-folder).
- Upload the whole folder with `git push` (drag-and-drop in GitHub's web UI can skip files).
- Check **Manage app → logs** on Streamlit Cloud for the exact missing module.
