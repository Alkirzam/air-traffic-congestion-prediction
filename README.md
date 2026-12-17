# Air Traffic Congestion Intelligence Platform — Code Submission

**Ali Alkirzam — Student ID 959541 — MSc Artificial Intelligence (Machine Learning)**
**Module 7136COMP — Supervisor: Dr Mehak Memon — Liverpool John Moores University**

This archive accompanies the dissertation *"Identifying Air Traffic Congestion Hotspots
Through Flight Route Pattern Analysis with Weather Data Integration"* and corresponds to
Appendix B (Code and Reproducibility).

## Contents

| Path | Purpose |
|---|---|
| `app_congestion_weather_v20_FIXED.py` | Main Streamlit application (~2,000 lines): ingestion, DBSCAN/K-Means clustering, weather-adjusted congestion metric, statistics, ML stack, 12-tab dashboard |
| `tune_dbscan.py`, `tune_dbscan_multiwindow.py` | Parameter-sensitivity analysis (dissertation §5.3) |
| `run_kmeans_comparison.py` | K-Means comparative baseline (dissertation §5.4) |
| `phase_a_analysis.py`, `phase_a_analysis_v2.py` | Statistical analysis scripts (dissertation §5.7) |
| `data_congestion/congestion_*.jsonl` | JSON-lines history store — the longitudinal dataset used for the statistical analyses and ML training |
| `data_congestion/aircraft_20260810.csv` | The frozen snapshot of 10 August 2026, 17:34 UK time, analysed throughout Chapter 5 |
| `data_processed/` | Evaluation outputs: cluster-validity results, ANOVA/correlation tables, publication figures |
| `models/` | Trained models (Random Forest regressor/classifier, XGBoost, LSTM) with scalers |
| `requirements.txt` | Pinned dependencies (Python 3.10) |

Raw per-day aircraft CSV extracts (~780 MB) are omitted for size; the JSON-lines
history store above is the dataset the dissertation's statistical results are computed
from, and the frozen snapshot is included in full.

## Running the dashboard

1. Install Python 3.10 and dependencies:

   ```
   py -3.10 -m pip install -r requirements.txt
   ```

2. (Optional, for live data) Register a free OpenSky Network account, copy
   `.env.example` to `.env`, and enter your credentials. Without credentials the
   dashboard still runs against the included history store and frozen snapshot.

3. Launch:

   ```
   py -3.10 -m streamlit run app_congestion_weather_v20_FIXED.py
   ```

   The dashboard opens at http://localhost:8501 with twelve tabs (Executive, Live Map,
   Detection, Weather Impact, Statistics, ML Prediction, 24h Forecast, Airports,
   Fuel/CO2, Deep Learning, Export, Methods).

## Reproducing dissertation results

- **Cluster-validity and sensitivity results (§5.2–5.3):** `py -3.10 tune_dbscan_multiwindow.py`
- **K-Means comparison (§5.4):** `py -3.10 run_kmeans_comparison.py`
- **Statistical analyses (§5.7):** `py -3.10 phase_a_analysis_v2.py` against the
  JSON-lines history store
- **ML metrics (§5.8–5.9):** retrain from the dashboard's "Train / refresh model"
  control, or load the persisted models in `models/`

All trained models persist to disk and reload deterministically, so reported metrics
can be recomputed from the stored models and the included data.

## Data and ethics

ADS-B state vectors are drawn from the OpenSky Network research API and METAR
observations from the NOAA Aviation Weather service, both under licences permitting
academic research. The system processes no personally identifiable information; see
dissertation §3.10 and Appendix C.
