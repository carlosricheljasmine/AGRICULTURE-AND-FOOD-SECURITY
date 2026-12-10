# Crop Yield Forecasting and Agricultural Supply-Demand Optimization
**Research Domain:** Agriculture and Food Security

## Project Overview
This repository implements an end-to-end research prototype combining:
1. **Synthetic Multi-Region Agricultural Dataset Generator** (`src/data_generator.py`)
2. **Time-Series Crop Yield & Demand Forecasting** (`src/forecasting.py`) using SARIMA / Holt-Winters Exponential Smoothing
3. **Agro-Ecological & Market Clustering** (`src/clustering.py`) using K-Means & Silhouette Analysis
4. **Supply-Demand Logistics Optimization** (`src/optimization.py`) using Linear Programming (SciPy `linprog`) to minimize transport costs and post-harvest spoilage while meeting regional food security thresholds
5. **Interactive Agribusiness Decision Support Dashboard** (`dashboard/app.py`) built with Streamlit and Plotly

## Quick Start
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Generate synthetic agricultural dataset & run pipeline:
   ```bash
   python src/data_generator.py
   ```
3. Launch the interactive dashboard:
   ```bash
   streamlit run dashboard/app.py
   ```
