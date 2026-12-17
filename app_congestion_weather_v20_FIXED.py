"""
Air Traffic Congestion Intelligence Platform - Commercial / Dissertation Edition v18 Robust
MSc Dissertation / MS Project - LJMU 7136COMP

Goal alignment:
- Detect congestion hotspots from flight route/state-vector patterns
- Integrate METAR weather variables into congestion interpretation
- Produce interpretable decision-support outputs
- Export evidence for dissertation evaluation

Security:
Do NOT hard-code OpenSky secrets. Use .streamlit/secrets.toml or environment variables.
Accepted names:
  OPEN_SKY_CLIENT_ID / OPEN_SKY_CLIENT_SECRET
  OPENSKY_CLIENT_ID / OPENSKY_CLIENT_SECRET
"""

from __future__ import annotations

import os
import re
import json
import math
import joblib
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, Tuple, Optional, List

import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
from sklearn.cluster import DBSCAN, KMeans
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)
from sklearn.model_selection import train_test_split

try:
    from streamlit_autorefresh import st_autorefresh
    AUTOREFRESH_AVAILABLE = True
except Exception:
    AUTOREFRESH_AVAILABLE = False

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout, Input
    from tensorflow.keras.callbacks import EarlyStopping
    from sklearn.preprocessing import MinMaxScaler
    TENSORFLOW_AVAILABLE = True
except Exception:
    TENSORFLOW_AVAILABLE = False

# =========================
# CONFIGURATION
# =========================
API_URL = "https://opensky-network.org/api/states/all"
TOKEN_URL = "https://auth.opensky-network.org/auth/realms/opensky-network/protocol/openid-connect/token"
METAR_URL = "https://aviationweather.gov/api/data/metar"

UK_PARAMS = {"lamin": 49.5, "lamax": 61.0, "lomin": -8.0, "lomax": 2.0}
DEFAULT_EPS = 0.065
DEFAULT_MIN_SAMPLES = 3

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data_congestion"
DATA_DIR.mkdir(exist_ok=True)

AIRPORTS = {
    "EGLL": {"name": "Heathrow", "city": "London", "lat": 51.4700, "lon": -0.4543, "capacity": 80, "runways": 2, "strategic_weight": 1.00},
    "EGKK": {"name": "Gatwick", "city": "London", "lat": 51.1537, "lon": -0.1821, "capacity": 55, "runways": 1, "strategic_weight": 0.82},
    "EGLC": {"name": "London City", "city": "London", "lat": 51.5048, "lon": 0.0495, "capacity": 40, "runways": 1, "strategic_weight": 0.72},
    "EGCC": {"name": "Manchester", "city": "Manchester", "lat": 53.3537, "lon": -2.2750, "capacity": 60, "runways": 2, "strategic_weight": 0.78},
    "EGGP": {"name": "Liverpool", "city": "Liverpool", "lat": 53.3336, "lon": -2.8497, "capacity": 35, "runways": 1, "strategic_weight": 0.62},
}

FUEL_BURN_HOLDING_KG_MIN = 80
FUEL_PRICE_PER_KG = 0.85
CO2_PER_KG_FUEL = 3.16

# =========================
# PAGE SETUP + STYLE
# =========================
st.set_page_config(
    page_title="ATC Congestion Intelligence",
    page_icon="🛫",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .main .block-container {padding-top: 1.1rem; padding-bottom: 2.2rem; max-width: 1500px;}
      div[data-testid="stMetric"] {
          background: linear-gradient(135deg, rgba(15,23,42,.035), rgba(14,165,233,.055));
          border: 1px solid rgba(15,23,42,.10);
          padding: 14px 15px;
          border-radius: 18px;
          box-shadow: 0 10px 25px rgba(15,23,42,.045);
      }
      .hero-card {
          padding: 24px 28px;
          border-radius: 26px;
          background: radial-gradient(circle at top left, #38bdf8 0, transparent 26%), linear-gradient(135deg,#020617 0%,#172554 48%,#0f766e 100%);
          color: white;
          box-shadow: 0 24px 70px rgba(15,23,42,.28);
          margin-bottom: 18px;
      }
      .hero-card h1 {font-size: 2.15rem; margin: .35rem 0 .25rem 0; line-height: 1.15;}
      .hero-card p {font-size: 1.02rem; opacity: .92; max-width: 1050px;}
      .pill {display:inline-block; padding:5px 11px; border-radius:999px; background:rgba(255,255,255,.14); color:#fff; font-weight:700; font-size:.82rem; margin-right:7px;}
      .small-note {padding: 12px 14px; border-radius: 15px; background: rgba(2,132,199,.08); border: 1px solid rgba(2,132,199,.18);}
      .ok-box {padding: 12px 14px; border-radius: 15px; background: rgba(22,163,74,.08); border: 1px solid rgba(22,163,74,.18);}
      .warn-box {padding: 12px 14px; border-radius: 15px; background: rgba(245,158,11,.10); border: 1px solid rgba(245,158,11,.24);}
      .bad-box {padding: 12px 14px; border-radius: 15px; background: rgba(239,68,68,.09); border: 1px solid rgba(239,68,68,.22);}
    </style>
    """,
    unsafe_allow_html=True,
)

# =========================
# SESSION STATE
# =========================
def init_state() -> None:
    defaults = {
        "history": [],
        "token": None,
        "token_time": None,
        "df_cache": pd.DataFrame(),
        "metar_cache": {},
        "last_fetch": None,
        "fetch_count": 0,
        "cluster_history": {},
        "reg_model": None,
        "clf_model": None,
        "xgb_model": None,
        "model_info": None,
        "cluster_3d_results": None,
        "kmeans_results": None,
        "dl_model": None,
        "dl_scaler_x": None,
        "dl_scaler_y": None,
        "dl_info": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_state()


# =========================
# MODEL PERSISTENCE — survives Streamlit restarts
# =========================
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)
RF_REG_PATH = MODELS_DIR / "rf_regressor.joblib"
RF_CLF_PATH = MODELS_DIR / "rf_classifier.joblib"
XGB_PATH = MODELS_DIR / "xgb_regressor.joblib"
INFO_PATH = MODELS_DIR / "model_info.json"
DL_MODEL_PATH = MODELS_DIR / "dl_model.keras"
DL_SCALER_X_PATH = MODELS_DIR / "dl_scaler_x.joblib"
DL_SCALER_Y_PATH = MODELS_DIR / "dl_scaler_y.joblib"
DL_INFO_PATH = MODELS_DIR / "dl_info.json"


def persist_classical_models() -> None:
    """Save RF + XGBoost models and metadata to disk so they survive restarts."""
    try:
        if st.session_state.reg_model is not None:
            joblib.dump(st.session_state.reg_model, RF_REG_PATH)
        if st.session_state.clf_model is not None:
            joblib.dump(st.session_state.clf_model, RF_CLF_PATH)
        if st.session_state.xgb_model is not None:
            joblib.dump(st.session_state.xgb_model, XGB_PATH)
        if st.session_state.model_info is not None:
            with open(INFO_PATH, "w", encoding="utf-8") as f:
                json.dump(st.session_state.model_info, f, default=str)
    except Exception:
        pass


def persist_dl_model() -> None:
    """Save deep-learning model + scalers to disk."""
    if not TENSORFLOW_AVAILABLE:
        return
    try:
        if st.session_state.dl_model is not None:
            st.session_state.dl_model.save(DL_MODEL_PATH)
        if st.session_state.dl_scaler_x is not None:
            joblib.dump(st.session_state.dl_scaler_x, DL_SCALER_X_PATH)
        if st.session_state.dl_scaler_y is not None:
            joblib.dump(st.session_state.dl_scaler_y, DL_SCALER_Y_PATH)
        if st.session_state.dl_info is not None:
            with open(DL_INFO_PATH, "w", encoding="utf-8") as f:
                json.dump(st.session_state.dl_info, f, default=str)
    except Exception:
        pass


def autoload_models_on_startup() -> None:
    """On first script run of a session, restore previously-trained models from disk."""
    if st.session_state.get("_models_autoloaded"):
        return
    try:
        if RF_REG_PATH.exists() and st.session_state.reg_model is None:
            st.session_state.reg_model = joblib.load(RF_REG_PATH)
        if RF_CLF_PATH.exists() and st.session_state.clf_model is None:
            st.session_state.clf_model = joblib.load(RF_CLF_PATH)
        if XGB_PATH.exists() and st.session_state.xgb_model is None:
            st.session_state.xgb_model = joblib.load(XGB_PATH)
        if INFO_PATH.exists() and st.session_state.model_info is None:
            with open(INFO_PATH, "r", encoding="utf-8") as f:
                st.session_state.model_info = json.load(f)
    except Exception:
        pass

    if TENSORFLOW_AVAILABLE:
        try:
            if DL_MODEL_PATH.exists() and st.session_state.dl_model is None:
                st.session_state.dl_model = tf.keras.models.load_model(DL_MODEL_PATH)
            if DL_SCALER_X_PATH.exists() and st.session_state.dl_scaler_x is None:
                st.session_state.dl_scaler_x = joblib.load(DL_SCALER_X_PATH)
            if DL_SCALER_Y_PATH.exists() and st.session_state.dl_scaler_y is None:
                st.session_state.dl_scaler_y = joblib.load(DL_SCALER_Y_PATH)
            if DL_INFO_PATH.exists() and st.session_state.dl_info is None:
                with open(DL_INFO_PATH, "r", encoding="utf-8") as f:
                    st.session_state.dl_info = json.load(f)
        except Exception:
            pass

    st.session_state["_models_autoloaded"] = True


autoload_models_on_startup()

# =========================
# SECRETS + API
# =========================
def get_secret(*names: str, default: str = "") -> str:
    for name in names:
        try:
            if name in st.secrets:
                val = str(st.secrets[name]).strip()
                if val:
                    return val
        except Exception:
            pass
        val = os.getenv(name, "").strip()
        if val:
            return val
    return default


def opensky_credentials_available() -> bool:
    return bool(get_secret("OPEN_SKY_CLIENT_ID", "OPENSKY_CLIENT_ID")) and bool(get_secret("OPEN_SKY_CLIENT_SECRET", "OPENSKY_CLIENT_SECRET"))


def get_token() -> Optional[str]:
    client_id = get_secret("OPEN_SKY_CLIENT_ID", "OPENSKY_CLIENT_ID")
    client_secret = get_secret("OPEN_SKY_CLIENT_SECRET", "OPENSKY_CLIENT_SECRET")
    if not client_id or not client_secret:
        return None
    if st.session_state.token and st.session_state.token_time:
        if datetime.now() - st.session_state.token_time < timedelta(minutes=25):
            return st.session_state.token
    try:
        response = requests.post(
            TOKEN_URL,
            data={"grant_type": "client_credentials", "client_id": client_id, "client_secret": client_secret},
            timeout=15,
        )
        if response.status_code == 200:
            token = response.json().get("access_token")
            st.session_state.token = token
            st.session_state.token_time = datetime.now()
            return token
    except Exception:
        return None
    return None


def fetch_aircraft() -> Tuple[pd.DataFrame, Optional[str]]:
    try:
        token = get_token()
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        response = requests.get(API_URL, params=UK_PARAMS, headers=headers, timeout=20)
        if response.status_code == 200:
            payload = response.json()
            states = payload.get("states", [])
            if not states:
                return pd.DataFrame(), "empty"
            columns = [
                "icao24", "callsign", "country", "time_pos", "last_contact",
                "lon", "lat", "alt", "on_ground", "velocity", "heading",
                "vert_rate", "sensors", "alt_geo", "squawk", "spi", "pos_source",
            ]
            df = pd.DataFrame(states).iloc[:, :17]
            df.columns = columns[: len(df.columns)]
            return df, None
        if response.status_code == 429:
            return pd.DataFrame(), "rate_limited"
        return pd.DataFrame(), f"api_error_{response.status_code}"
    except Exception as exc:
        return pd.DataFrame(), str(exc)


def _safe_float(value, default=np.nan):
    try:
        if value is None or value == "":
            return default
        return float(value)
    except Exception:
        return default


def fetch_metar() -> Dict[str, dict]:
    metar = {}
    try:
        ids = ",".join(AIRPORTS.keys())
        response = requests.get(METAR_URL, params={"ids": ids, "format": "json"}, timeout=10)
        if response.status_code == 200:
            for obs in response.json():
                icao = obs.get("icaoId", "")
                if icao not in AIRPORTS:
                    continue
                raw_obs = obs.get("rawOb", "") or ""
                vis = obs.get("visib")
                # AviationWeather sometimes returns visibility as '10+' or statute miles. We keep a numeric stress conversion later.
                metar[icao] = {
                    "name": AIRPORTS[icao]["name"],
                    "raw": raw_obs,
                    "temp_c": _safe_float(obs.get("temp")),
                    "wind_speed_kt": _safe_float(obs.get("wspd"), 0.0),
                    "wind_dir": _safe_float(obs.get("wdir")),
                    "visibility": vis,
                    "qnh_hpa": _safe_float(obs.get("altim")),
                    "flight_cat": derive_flight_category(vis, _safe_float(obs.get("ceil")), obs.get("fltcat")),
                    "weather": obs.get("wxString") or "",
                    "ceiling_ft": _safe_float(obs.get("ceil")),
                }
    except Exception:
        pass
    return metar

# =========================
# WEATHER STRESS + RISK MODEL
# =========================
def normalize_0_1(value: float, low: float, high: float, inverse: bool = False) -> float:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return 0.0
    score = (float(value) - low) / max(high - low, 1e-9)
    score = max(0.0, min(1.0, score))
    return 1.0 - score if inverse else score


def parse_visibility_score(vis) -> float:
    """Return stress score: 0 = good visibility, 1 = poor visibility."""
    if vis is None or vis == "N/A":
        return 0.25
    text = str(vis).replace("+", "").strip()
    try:
        val = float(text)
    except Exception:
        return 0.25
    # AviationWeather visib often uses statute miles. 10 is good, 1 or less is poor.
    if val <= 20:
        return normalize_0_1(val, 1, 10, inverse=True)
    # If metres, 10000m good, 800m poor.
    return normalize_0_1(val, 800, 10000, inverse=True)


def parse_vis_sm(vis):
    """Parse AviationWeather 'visib' values ('10+', '6', '2 1/2') to statute miles."""
    if vis is None:
        return None
    s = str(vis).strip().replace('+', '')
    if s == '':
        return None
    m = re.match(r'^(\d+)\s+(\d+)/(\d+)$', s)
    if m:
        return int(m.group(1)) + int(m.group(2)) / int(m.group(3))
    m = re.match(r'^(\d+)/(\d+)$', s)
    if m:
        return int(m.group(1)) / int(m.group(2))
    try:
        return float(s)
    except Exception:
        return None


def derive_flight_category(vis, ceiling_ft, supplied=None):
    """Return VFR / MVFR / IFR / LIFR.

    Uses the supplied fltcat when the feed provides a valid one, otherwise
    derives the category from visibility (statute miles) and ceiling (feet)
    using standard thresholds. A missing ceiling group (CAVOK / NCD / SKC)
    means no cloud below 12,000 ft and is therefore treated as unlimited,
    rather than as missing data - this is the case that previously produced
    an "N/A" category for every clear-sky observation.
    """
    if supplied and str(supplied).upper() in ("VFR", "MVFR", "IFR", "LIFR"):
        return str(supplied).upper()
    v = parse_vis_sm(vis)
    c = _safe_float(ceiling_ft)
    # _safe_float returns NaN (not None) for missing values, and every
    # comparison against NaN is False - so NaN must be handled explicitly
    # or a clear sky would be misclassified as LIFR.
    if c is None or (isinstance(c, float) and math.isnan(c)):
        c = 99999.0
    if v is None or (isinstance(v, float) and math.isnan(v)):
        v = 99.0 if c >= 3000 else 0.0
    if c < 500 or v < 1:
        return "LIFR"
    if c < 1000 or v < 3:
        return "IFR"
    if c < 3000 or v < 5:
        return "MVFR"
    return "VFR"


def flight_category_score(cat: str) -> float:
    return {"VFR": 0.05, "MVFR": 0.35, "IFR": 0.68, "LIFR": 0.92}.get(str(cat).upper(), 0.25)


def ceiling_score(ceiling_ft) -> float:
    if ceiling_ft is None or (isinstance(ceiling_ft, float) and np.isnan(ceiling_ft)):
        return 0.20
    return normalize_0_1(float(ceiling_ft), 500, 5000, inverse=True)


def pressure_score(qnh_hpa) -> float:
    if qnh_hpa is None or (isinstance(qnh_hpa, float) and np.isnan(qnh_hpa)):
        return 0.15
    # Stress increases as pressure deviates from standard atmosphere.
    deviation = abs(float(qnh_hpa) - 1013.25)
    return normalize_0_1(deviation, 5, 35)


def weather_stress(metar: dict) -> float:
    """Composite METAR weather stress used for RQ2. 0 = benign, 1 = adverse."""
    if not metar:
        return 0.20
    wind = normalize_0_1(metar.get("wind_speed_kt", 0), 5, 30)
    vis = parse_visibility_score(metar.get("visibility"))
    ceil = ceiling_score(metar.get("ceiling_ft"))
    cat = flight_category_score(metar.get("flight_cat", "N/A"))
    qnh = pressure_score(metar.get("qnh_hpa"))
    wx = 0.0
    wx_text = str(metar.get("weather", "") or metar.get("raw", "")).upper()
    if any(token in wx_text for token in ["TS", "SN", "FZ", "+RA", "GR"]):
        wx = 0.85
    elif any(token in wx_text for token in ["RA", "DZ", "BR", "FG", "HZ"]):
        wx = 0.55
    score = 0.28 * wind + 0.22 * vis + 0.20 * ceil + 0.18 * cat + 0.07 * qnh + 0.05 * wx
    return max(0.0, min(1.0, score))


def weather_factor(metar: dict) -> float:
    """Multiplier for CI: benign ≈ 1.0, adverse up to ≈ 1.75."""
    return 1.0 + 0.75 * weather_stress(metar)


def demand_score(hour: int, dow: int) -> float:
    """Simple interpretable temporal demand score, avoiding hard 95% caps."""
    # Two daily waves: morning and evening, plus a smaller midday term.
    morning = math.exp(-((hour - 8.0) ** 2) / (2 * 2.0 ** 2))
    evening = math.exp(-((hour - 17.5) ** 2) / (2 * 2.6 ** 2))
    midday = 0.35 * math.exp(-((hour - 13.0) ** 2) / (2 * 3.6 ** 2))
    night_penalty = 0.10 if 0 <= hour <= 5 else 0.0
    weekend_adj = -0.08 if dow >= 5 else 0.0
    score = 0.10 + 0.45 * morning + 0.42 * evening + midday - night_penalty + weekend_adj
    return max(0.02, min(1.0, score))


def congestion_score_from_ci(ci: float) -> float:
    # Smooth, no hard cap. ci≈0 -> low; ci around 5+ -> high.
    return 1.0 / (1.0 + math.exp(-0.85 * (ci - 2.7)))


def operational_risk(ci: float, metar: dict, hour: int, dow: int) -> float:
    """Final RQ-aligned risk: traffic structure + weather + time demand."""
    c = congestion_score_from_ci(ci)
    w = weather_stress(metar)
    d = demand_score(hour, dow)
    risk = 0.50 * c + 0.30 * w + 0.20 * d
    return max(0.01, min(0.97, risk))


def risk_level(prob: float) -> Tuple[str, str]:
    if prob >= 0.70:
        return "🔴 High", "red"
    if prob >= 0.40:
        return "🟡 Medium", "orange"
    return "🟢 Low", "green"


def nearest_airport(lat: float, lon: float) -> str:
    best_code, best_dist = "EGLL", float("inf")
    for code, meta in AIRPORTS.items():
        d = (lat - meta["lat"]) ** 2 + (lon - meta["lon"]) ** 2
        if d < best_dist:
            best_code, best_dist = code, d
    return best_code

# =========================
# DATA PROCESSING
# =========================
def clean_aircraft_df(df_raw: pd.DataFrame) -> pd.DataFrame:
    required = ["on_ground", "lat", "lon", "alt", "velocity"]
    missing = [col for col in required if col not in df_raw.columns]
    if missing:
        raise ValueError(f"Missing required OpenSky columns: {missing}")
    df = df_raw[df_raw["on_ground"] == False].copy()
    for col in ["lat", "lon", "alt", "velocity", "heading", "vert_rate"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["lat", "lon"])
    df["callsign"] = df.get("callsign", "Unknown").fillna("Unknown").astype(str).str.strip()
    df["alt_ft"] = df["alt"].fillna(0) * 3.28084
    df["nearest_airport"] = [nearest_airport(r.lat, r.lon) for r in df.itertuples()]
    return df


def detect_hotspots(df: pd.DataFrame, eps: float, min_samples: int, metar_data: dict):
    if len(df) < min_samples:
        out = df.copy()
        out["cluster"] = -1
        return out, 0, pd.DataFrame(), {"silhouette": None, "davies_bouldin": None, "calinski_harabasz": None}

    coords = df[["lat", "lon"]].dropna().values
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(coords)
    out = df.copy()
    out["cluster"] = -1
    out.loc[df[["lat", "lon"]].dropna().index, "cluster"] = labels
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)

    validity = {"silhouette": None, "davies_bouldin": None, "calinski_harabasz": None}
    if n_clusters >= 2:
        try:
            mask = labels != -1
            if len(set(labels[mask])) >= 2 and mask.sum() > len(set(labels[mask])):
                validity["silhouette"] = float(silhouette_score(coords[mask], labels[mask]))
                validity["davies_bouldin"] = float(davies_bouldin_score(coords[mask], labels[mask]))
                validity["calinski_harabasz"] = float(calinski_harabasz_score(coords[mask], labels[mask]))
        except Exception:
            pass

    if n_clusters == 0:
        return out, 0, pd.DataFrame(), validity

    grouped = out[out["cluster"] >= 0].groupby("cluster")
    stats_df = grouped.agg(
        lat_mean=("lat", "mean"), lat_min=("lat", "min"), lat_max=("lat", "max"),
        lon_mean=("lon", "mean"), lon_min=("lon", "min"), lon_max=("lon", "max"),
        n_aircraft=("icao24", "count"), mean_alt_m=("alt", "mean"), mean_speed=("velocity", "mean"),
    ).reset_index()

    def area_km2(row):
        lat_range = row["lat_max"] - row["lat_min"]
        lon_range = row["lon_max"] - row["lon_min"]
        if lat_range < 0.001 and lon_range < 0.001:
            return np.pi * (eps * 111) ** 2
        height = max(lat_range * 111, 0.5)
        width = max(lon_range * 111 * np.cos(np.radians(row["lat_mean"])), 0.5)
        return max(height * width, 1.0)

    stats_df["area_km2"] = stats_df.apply(area_km2, axis=1)
    stats_df["lat"] = stats_df["lat_mean"]
    stats_df["lon"] = stats_df["lon_mean"]
    stats_df["nearest_airport"] = stats_df.apply(lambda r: nearest_airport(r["lat"], r["lon"]), axis=1)
    stats_df["P"] = 1
    stats_df["CI_raw"] = stats_df["n_aircraft"] / stats_df["area_km2"]
    stats_df["weather_stress"] = stats_df["nearest_airport"].apply(lambda c: weather_stress(metar_data.get(c, {})))
    stats_df["weather_factor"] = stats_df["nearest_airport"].apply(lambda c: weather_factor(metar_data.get(c, {})))
    stats_df["CI_weather"] = stats_df["CI_raw"] * stats_df["weather_factor"]
    stats_df["mean_alt_ft"] = stats_df["mean_alt_m"] * 3.28084
    keep = ["cluster", "lat", "lon", "nearest_airport", "n_aircraft", "mean_alt_m", "mean_alt_ft", "mean_speed", "area_km2", "P", "weather_stress", "weather_factor", "CI_raw", "CI_weather"]
    return out, n_clusters, stats_df[keep].sort_values("CI_weather", ascending=False), validity


def detect_hotspots_kmeans(df: pd.DataFrame, k_range: Tuple[int, int] = (2, 6)) -> dict:
    """K-Means clustering for comparative evaluation against DBSCAN.

    Implements the proposal's commitment to comparative algorithmic evaluation:
    optimal K is selected by silhouette score over a candidate range, with
    K-Means++ initialisation for convergence stability. Returns the same three
    cluster validity indices used for DBSCAN so the two algorithms can be
    compared on identical metrics.
    """
    result = {
        "n_clusters": 0,
        "best_k": None,
        "silhouette": None,
        "davies_bouldin": None,
        "calinski_harabasz": None,
        "k_sweep": [],
        "labels": None,
        "available": False,
    }
    coords_df = df[["lat", "lon"]].dropna()
    if len(coords_df) < max(k_range[1] + 1, 10):
        return result

    coords = coords_df.values
    k_lo, k_hi = k_range
    k_hi = min(k_hi, len(coords) - 1)

    best = None
    sweep = []
    for k in range(k_lo, k_hi + 1):
        try:
            km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
            labels = km.fit_predict(coords)
            if len(set(labels)) < 2:
                continue
            sil = float(silhouette_score(coords, labels))
            db = float(davies_bouldin_score(coords, labels))
            ch = float(calinski_harabasz_score(coords, labels))
            sweep.append({"k": k, "silhouette": sil, "davies_bouldin": db, "calinski_harabasz": ch})
            if best is None or sil > best["silhouette"]:
                best = {"k": k, "silhouette": sil, "davies_bouldin": db, "calinski_harabasz": ch, "labels": labels}
        except Exception:
            continue

    if best is None:
        return result

    result.update({
        "n_clusters": int(best["k"]),
        "best_k": int(best["k"]),
        "silhouette": best["silhouette"],
        "davies_bouldin": best["davies_bouldin"],
        "calinski_harabasz": best["calinski_harabasz"],
        "k_sweep": sweep,
        "labels": best["labels"].tolist(),
        "available": True,
    })
    return result


def calculate_persistence(cluster_stats: pd.DataFrame, grid_size: float = 0.1) -> pd.DataFrame:
    if cluster_stats.empty:
        return cluster_stats
    current_cells = set()
    for _, row in cluster_stats.iterrows():
        cell = f"{round(row['lat'] / grid_size) * grid_size:.2f}_{round(row['lon'] / grid_size) * grid_size:.2f}"
        current_cells.add(cell)
    new_history = {}
    for cell in current_cells:
        new_history[cell] = st.session_state.cluster_history.get(cell, 0) + 1
    st.session_state.cluster_history = new_history

    def p_value(row):
        cell = f"{round(row['lat'] / grid_size) * grid_size:.2f}_{round(row['lon'] / grid_size) * grid_size:.2f}"
        return st.session_state.cluster_history.get(cell, 1)

    out = cluster_stats.copy()
    out["P"] = out.apply(p_value, axis=1)
    out["CI_raw"] = (out["n_aircraft"] / out["area_km2"]) * out["P"]
    out["CI_weather"] = out["CI_raw"] * out["weather_factor"]
    return out.sort_values("CI_weather", ascending=False)


def calculate_metrics(df: pd.DataFrame, n_clusters: int, cluster_stats: pd.DataFrame, validity: dict, metar_data: dict) -> dict:
    total = int(len(df))
    hotspot_aircraft = int((df["cluster"] >= 0).sum()) if "cluster" in df.columns else 0
    ratio = hotspot_aircraft / max(total, 1)
    total_ci = float(cluster_stats["CI_weather"].sum()) if not cluster_stats.empty else 0.0
    max_ci = float(cluster_stats["CI_weather"].max()) if not cluster_stats.empty else 0.0
    max_cluster = int(cluster_stats["n_aircraft"].max()) if not cluster_stats.empty else 0
    persistence = int(cluster_stats["P"].max()) if not cluster_stats.empty else 0
    avg_weather = float(np.mean([weather_stress(metar_data.get(c, {})) for c in AIRPORTS])) if metar_data else 0.20
    now = datetime.now()
    risk = operational_risk(max_ci, metar_data.get("EGLL", {}), now.hour, now.weekday()) if max_ci > 0 else (0.30 * avg_weather + 0.20 * demand_score(now.hour, now.weekday()))
    if risk >= 0.70:
        network_status = "High congestion risk"
    elif risk >= 0.40:
        network_status = "Moderate congestion risk"
    else:
        network_status = "Low congestion risk"
    return {
        "total_aircraft": total,
        "n_hotspots": int(n_clusters),
        "hotspot_aircraft": hotspot_aircraft,
        "congestion_ratio": ratio,
        "total_CI_weather": total_ci,
        "max_CI_weather": max_ci,
        "max_cluster_size": max_cluster,
        "max_persistence": persistence,
        "avg_weather_stress": avg_weather,
        "current_operational_risk": risk,
        "network_status": network_status,
        **validity,
    }

# =========================
# HISTORY + ML
# =========================
def save_snapshot(df, metrics, metar_data, cluster_stats):
    now = datetime.now()
    snapshot = {"timestamp": now.isoformat(), **metrics}
    if not cluster_stats.empty:
        snapshot["clusters"] = cluster_stats.to_dict(orient="records")
    for icao in AIRPORTS:
        m = metar_data.get(icao, {})
        snapshot[f"{icao}_wind"] = m.get("wind_speed_kt", np.nan)
        snapshot[f"{icao}_visibility_score"] = parse_visibility_score(m.get("visibility"))
        snapshot[f"{icao}_flight_cat_score"] = flight_category_score(m.get("flight_cat"))
        snapshot[f"{icao}_ceiling_score"] = ceiling_score(m.get("ceiling_ft"))
        snapshot[f"{icao}_weather_stress"] = weather_stress(m)
        snapshot[f"{icao}_qnh"] = m.get("qnh_hpa", np.nan)
    path = DATA_DIR / f"congestion_{now:%Y%m%d}.jsonl"
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(snapshot, default=str) + "\n")
    if not df.empty:
        df_save = df.copy()
        df_save["timestamp"] = now.isoformat()
        csv_path = DATA_DIR / f"aircraft_{now:%Y%m%d}.csv"
        df_save.to_csv(csv_path, mode="a", header=not csv_path.exists(), index=False)


def load_history_records() -> List[dict]:
    records = []
    for file in sorted(DATA_DIR.glob("congestion_*.jsonl")):
        with open(file, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    if line.strip():
                        records.append(json.loads(line))
                except Exception:
                    continue
    return records


def prepare_training_df(records: List[dict]) -> pd.DataFrame:
    if len(records) < 50:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    numeric_cols = [
        "total_aircraft", "n_hotspots", "max_CI_weather", "current_operational_risk",
        "EGLL_wind", "EGKK_wind", "EGLC_wind", "EGCC_wind", "EGGP_wind",
        "EGLL_visibility_score", "EGLL_flight_cat_score", "EGLL_ceiling_score", "EGLL_weather_stress", "EGLL_qnh",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["timestamp", "total_aircraft", "n_hotspots", "EGLL_wind"])
    if df.empty:
        return df
    for col in ["EGKK_wind", "EGLC_wind", "EGCC_wind", "EGGP_wind"]:
        if col not in df.columns:
            df[col] = df["EGLL_wind"]
        df[col] = df[col].fillna(df["EGLL_wind"])
    for col in ["EGLL_visibility_score", "EGLL_flight_cat_score", "EGLL_ceiling_score", "EGLL_weather_stress"]:
        if col not in df.columns:
            df[col] = 0.2
        df[col] = df[col].fillna(0.2)
    if "EGLL_qnh" not in df.columns:
        df["EGLL_qnh"] = 1013.25
    df["EGLL_qnh"] = df["EGLL_qnh"].fillna(1013.25)
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_night"] = ((df["hour"] < 6) | (df["hour"] >= 22)).astype(int)
    df["avg_wind"] = df[["EGLL_wind", "EGKK_wind", "EGLC_wind"]].mean(axis=1)
    df["max_wind"] = df[["EGLL_wind", "EGKK_wind", "EGLC_wind"]].max(axis=1)
    df["demand_score"] = [demand_score(int(h), int(d)) for h, d in zip(df["hour"], df["day_of_week"])]
    df["has_hotspot"] = (df["n_hotspots"] > 0).astype(int)
    return df


def train_prediction_models():
    hist = prepare_training_df(load_history_records())
    if len(hist) < 50:
        return None, None, None, None
    features = [
        "EGLL_wind", "EGKK_wind", "EGLC_wind", "avg_wind", "max_wind",
        "EGLL_visibility_score", "EGLL_flight_cat_score", "EGLL_ceiling_score", "EGLL_weather_stress", "EGLL_qnh",
        "hour", "day_of_week", "is_weekend", "is_night", "demand_score",
    ]
    # Temporal split: sort by timestamp and take the last 20% as held-out test set.
    # Snapshots are autocorrelated (~60s apart), so a random split leaks adjacent
    # samples from train into test and inflates metrics. Time-based split is the
    # honest choice for time-series data and is now the methodology of record.
    hist_sorted = hist.sort_values("timestamp").reset_index(drop=True)
    X = hist_sorted[features].fillna(0)
    y_reg = hist_sorted["n_hotspots"].astype(float)
    y_clf = hist_sorted["has_hotspot"].astype(int)
    test_size = 0.2 if len(hist_sorted) >= 90 else 0.25
    split_idx = int(len(hist_sorted) * (1 - test_size))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y_reg.iloc[:split_idx], y_reg.iloc[split_idx:]
    rf = RandomForestRegressor(n_estimators=300, max_depth=12, min_samples_leaf=2, random_state=42)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    clf = RandomForestClassifier(n_estimators=300, max_depth=12, class_weight="balanced", random_state=42)
    clf_metrics = {"accuracy": None, "precision": None, "recall": None, "f1": None, "confusion_matrix": None, "support": None}
    if y_clf.nunique() > 1:
        y_train_c, y_test_c = y_clf.iloc[:split_idx], y_clf.iloc[split_idx:]
        clf.fit(X_train, y_train_c)
        y_pred_c = clf.predict(X_test)
        clf_metrics["accuracy"] = float(accuracy_score(y_test_c, y_pred_c))
        # Use binary or weighted depending on class structure; zero_division=0 prevents
        # warnings if a class is missing from the held-out window.
        clf_metrics["precision"] = float(precision_score(y_test_c, y_pred_c, average="binary", zero_division=0))
        clf_metrics["recall"] = float(recall_score(y_test_c, y_pred_c, average="binary", zero_division=0))
        clf_metrics["f1"] = float(f1_score(y_test_c, y_pred_c, average="binary", zero_division=0))
        cm = confusion_matrix(y_test_c, y_pred_c, labels=[0, 1])
        clf_metrics["confusion_matrix"] = cm.tolist()
        clf_metrics["support"] = {"negatives": int((y_test_c == 0).sum()), "positives": int((y_test_c == 1).sum())}
        # Baseline: majority-class predictor. If the classifier doesn't beat this, the
        # accuracy number is a class-imbalance artefact, not learning.
        majority_class = int(y_train_c.mode().iloc[0])
        clf_metrics["baseline_majority_accuracy"] = float((y_test_c == majority_class).mean())
    else:
        clf.fit(X, y_clf)
        clf_metrics["accuracy"] = 1.0
        clf_metrics["baseline_majority_accuracy"] = 1.0
    accuracy = clf_metrics["accuracy"] if clf_metrics["accuracy"] is not None else 0.0
    xgb_model, xgb_metrics = None, None
    if XGBOOST_AVAILABLE:
        try:
            xgb_model = xgb.XGBRegressor(n_estimators=350, max_depth=5, learning_rate=0.055, subsample=0.9, colsample_bytree=0.9, random_state=42)
            xgb_model.fit(X_train, y_train)
            pred = xgb_model.predict(X_test)
            xgb_metrics = {"r2": float(r2_score(y_test, pred)), "rmse": float(np.sqrt(mean_squared_error(y_test, pred))), "mae": float(mean_absolute_error(y_test, pred))}
        except Exception:
            xgb_model, xgb_metrics = None, None
    rf_r2 = float(r2_score(y_test, rf_pred))
    info = {
        "n_samples": len(hist_sorted),
        "features": features,
        "rf_r2": rf_r2,
        "rf_rmse": float(np.sqrt(mean_squared_error(y_test, rf_pred))),
        "rf_mae": float(mean_absolute_error(y_test, rf_pred)),
        "accuracy": float(accuracy),
        "clf_metrics": clf_metrics,
        "split_strategy": "temporal_80_20",
        "xgb_metrics": xgb_metrics,
        "best_model": "XGBoost" if xgb_metrics and xgb_metrics["r2"] > rf_r2 else "Random Forest",
        "training_df": hist_sorted,
    }
    return rf, clf, xgb_model, info


def model_sample(features, winds, metar, hour, dow) -> pd.DataFrame:
    egll = winds.get("EGLL", 10)
    egkk = winds.get("EGKK", 10)
    eglc = winds.get("EGLC", 10)
    row = {
        "EGLL_wind": egll,
        "EGKK_wind": egkk,
        "EGLC_wind": eglc,
        "avg_wind": np.mean([egll, egkk, eglc]),
        "max_wind": max(egll, egkk, eglc),
        "EGLL_visibility_score": parse_visibility_score(metar.get("visibility")),
        "EGLL_flight_cat_score": flight_category_score(metar.get("flight_cat")),
        "EGLL_ceiling_score": ceiling_score(metar.get("ceiling_ft")),
        "EGLL_weather_stress": weather_stress(metar),
        "EGLL_qnh": metar.get("qnh_hpa", 1013.25) if not pd.isna(metar.get("qnh_hpa", 1013.25)) else 1013.25,
        "hour": hour,
        "day_of_week": dow,
        "is_weekend": int(dow >= 5),
        "is_night": int(hour < 6 or hour >= 22),
        "demand_score": demand_score(hour, dow),
    }
    return pd.DataFrame([row])[features]


def predict_hotspots_and_risk(reg_model, clf_model, features, winds, metar, hour, dow, ci_context=0.0):
    X = model_sample(features, winds, metar, hour, dow)
    hotspots = max(float(reg_model.predict(X)[0]), 0.0)
    try:
        prob_model = float(clf_model.predict_proba(X)[0][1])
    except Exception:
        prob_model = min(hotspots / 5, 1)
    ci_est = max(ci_context, hotspots)
    rule_risk = operational_risk(ci_est, metar, hour, dow)
    # Blend model probability with transparent rule-based risk. This avoids the old 95% saturation.
    blended = 0.55 * rule_risk + 0.45 * prob_model
    return hotspots, max(0.01, min(0.97, blended))


def build_sequence_dataset(hist: pd.DataFrame, lookback: int = 12):
    """Build supervised sequences for LSTM/GRU forecasting."""
    if hist.empty or len(hist) < lookback + 25:
        return None, None, None, {"message": f"Need at least {lookback + 25} usable records for deep learning."}

    hist = hist.sort_values("timestamp").copy()

    if "current_operational_risk" not in hist.columns:
        max_hotspots = max(float(hist["n_hotspots"].max()), 1.0)
        hist["current_operational_risk"] = np.clip(hist["n_hotspots"].astype(float) / max_hotspots, 0, 1)

    seq_features = [
        "total_aircraft", "n_hotspots", "max_CI_weather", "current_operational_risk",
        "EGLL_wind", "EGKK_wind", "EGLC_wind",
        "EGLL_visibility_score", "EGLL_flight_cat_score", "EGLL_ceiling_score", "EGLL_weather_stress",
        "hour", "day_of_week", "is_weekend", "is_night", "demand_score",
    ]

    for col in seq_features:
        if col not in hist.columns:
            hist[col] = 0.0
        hist[col] = pd.to_numeric(hist[col], errors="coerce").fillna(0.0)

    values = hist[seq_features].astype(float).values
    target = hist[["current_operational_risk"]].astype(float).values

    scaler_x = MinMaxScaler()
    scaler_y = MinMaxScaler()
    x_scaled = scaler_x.fit_transform(values)
    y_scaled = scaler_y.fit_transform(target)

    X, y = [], []
    for i in range(lookback, len(hist)):
        X.append(x_scaled[i - lookback:i, :])
        y.append(y_scaled[i, 0])

    if not X:
        return None, None, None, {"message": "Not enough sequential records after preprocessing."}

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32), (scaler_x, scaler_y, seq_features), {"message": "ok"}


def train_deep_learning_model(lookback: int = 12, architecture: str = "LSTM"):
    """Train optional LSTM/GRU model for next-window operational congestion risk."""
    if not TENSORFLOW_AVAILABLE:
        return None, None, None, {"message": "TensorFlow is not installed. Install it with: python -m pip install tensorflow"}

    hist = prepare_training_df(load_history_records())
    if len(hist) < lookback + 40:
        return None, None, None, {
            "message": f"Need more saved snapshots for deep learning. Current usable records: {len(hist)}. Recommended minimum: {lookback + 40}+; better: 300+."
        }

    X, y, pack, meta = build_sequence_dataset(hist, lookback=lookback)
    if X is None:
        return None, None, None, meta

    scaler_x, scaler_y, seq_features = pack
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    if len(X_test) < 5:
        return None, None, None, {"message": "Not enough test sequences for reliable evaluation."}

    tf.keras.utils.set_random_seed(42)
    model = Sequential()
    model.add(Input(shape=(X.shape[1], X.shape[2])))

    if architecture.upper() == "GRU":
        model.add(GRU(48, return_sequences=False))
    else:
        model.add(LSTM(48, return_sequences=False))

    model.add(Dropout(0.2))
    model.add(Dense(24, activation="relu"))
    model.add(Dense(1, activation="linear"))
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])

    callbacks = [EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)]
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=60, batch_size=16, verbose=0,
        callbacks=callbacks,
    )

    pred_scaled = model.predict(X_test, verbose=0)
    pred = scaler_y.inverse_transform(pred_scaled).ravel()
    actual = scaler_y.inverse_transform(y_test.reshape(-1, 1)).ravel()

    rmse = float(np.sqrt(mean_squared_error(actual, pred)))
    mae = float(mean_absolute_error(actual, pred))
    r2 = float(r2_score(actual, pred)) if len(set(actual.round(4))) > 1 else 0.0

    # Persistence baseline ("predict last value seen"). With autocorrelated minute-scale
    # snapshots, this trivial baseline is the honest yardstick a sequence model must beat
    # to demonstrate it has learnt anything beyond temporal inertia. Without this
    # comparison the LSTM R² is uninterpretable.
    persistence_metrics = {"rmse": None, "mae": None, "r2": None, "available": False}
    try:
        # X_test contains the lookback window. The last value of the target feature in
        # each input window is the persistence prediction for that test target.
        target_feature_name = "current_operational_risk"
        if target_feature_name in seq_features:
            tgt_idx = seq_features.index(target_feature_name)
            last_step_scaled = X_test[:, -1, tgt_idx].reshape(-1, 1)
            # scaler_y was fit on the same source column, so inverse_transform here
            # returns values on the original [0,1] operational-risk scale.
            persist_pred = scaler_y.inverse_transform(last_step_scaled).ravel()
            persistence_metrics = {
                "rmse": float(np.sqrt(mean_squared_error(actual, persist_pred))),
                "mae": float(mean_absolute_error(actual, persist_pred)),
                "r2": float(r2_score(actual, persist_pred)) if len(set(actual.round(4))) > 1 else 0.0,
                "available": True,
            }
    except Exception:
        pass

    info = {
        "architecture": architecture.upper(),
        "lookback": lookback,
        "n_sequences": int(len(X)),
        "n_features": int(X.shape[2]),
        "features": seq_features,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "persistence_baseline": persistence_metrics,
        "epochs_ran": len(history.history.get("loss", [])),
        "actual": actual.tolist(),
        "predicted": pred.tolist(),
    }
    return model, scaler_x, scaler_y, info


def predict_next_risk_deep_learning():
    """Predict next operational congestion risk using trained LSTM/GRU."""
    if (
        st.session_state.dl_model is None
        or st.session_state.dl_scaler_x is None
        or st.session_state.dl_scaler_y is None
        or not st.session_state.dl_info
    ):
        return None

    hist = prepare_training_df(load_history_records())
    lookback = int(st.session_state.dl_info.get("lookback", 12))
    features = st.session_state.dl_info.get("features", [])

    if len(hist) < lookback or not features:
        return None

    hist = hist.sort_values("timestamp").copy()
    for col in features:
        if col not in hist.columns:
            hist[col] = 0.0
        hist[col] = pd.to_numeric(hist[col], errors="coerce").fillna(0.0)

    recent = hist[features].tail(lookback).astype(float).values
    x_scaled = st.session_state.dl_scaler_x.transform(recent).reshape(1, lookback, len(features))
    pred_scaled = st.session_state.dl_model.predict(x_scaled, verbose=0)
    pred = float(st.session_state.dl_scaler_y.inverse_transform(pred_scaled)[0][0])
    return min(max(pred, 0.0), 1.0)


# =========================
# UTILITIES
# =========================
def current_winds(metar_data: dict) -> Dict[str, int]:
    return {icao: int(metar_data.get(icao, {}).get("wind_speed_kt", 10) or 10) for icao in AIRPORTS}


def build_weather_df(metar_data: dict) -> pd.DataFrame:
    rows = []
    for icao, meta in AIRPORTS.items():
        m = metar_data.get(icao, {})
        cat = m.get("flight_cat", "No data") if m else "No data"
        emoji = {"VFR": "🟢", "MVFR": "🟡", "IFR": "🟠", "LIFR": "🔴"}.get(str(cat).upper(), "⚪")
        stress = weather_stress(m)
        rows.append({
            "Status": emoji,
            "ICAO": icao,
            "Airport": meta["name"],
            "Wind kt": m.get("wind_speed_kt", "N/A") if m else "N/A",
            "Visibility": m.get("visibility", "N/A") if m else "N/A",
            "Ceiling ft": m.get("ceiling_ft", "N/A") if m else "N/A",
            "QNH": m.get("qnh_hpa", "N/A") if m else "N/A",
            "Flight category": cat,
            "Weather stress": stress,
        })
    return pd.DataFrame(rows)


def calculate_fuel_cost(prob, hotspots_count):
    expected_holding_min = prob * min(max(hotspots_count, 0) * 3.2, 32)
    fuel = expected_holding_min * FUEL_BURN_HOLDING_KG_MIN
    return {"holding_min": expected_holding_min, "fuel_kg": fuel, "cost_eur": fuel * FUEL_PRICE_PER_KG, "co2_kg": fuel * CO2_PER_KG_FUEL}


def make_download_payload(df, cluster_stats, metrics, weather_df):
    return json.dumps({
        "generated_at": datetime.now().isoformat(),
        "methodology": "DBSCAN primary hotspot detection (validity indices: silhouette, Davies-Bouldin, Calinski-Harabasz) with K-Means comparative baseline (K-Means++, K∈[2,6] selected by silhouette). CI_raw=(N/A)*P, CI_weather=(N/A)*(P*W). Operational risk=0.50*CI_score+0.30*weather_stress+0.20*demand_score. ML: RF and XGBoost regressors + RF classifier (accuracy/precision/recall/F1/confusion matrix, vs majority-class baseline) on temporal 80/20 split. Optional LSTM/GRU sequence model evaluated against a persistence baseline.",
        "metrics": metrics,
        "clusters": cluster_stats.to_dict(orient="records") if not cluster_stats.empty else [],
        "weather": weather_df.to_dict(orient="records"),
        "aircraft_sample": df.head(1000).to_dict(orient="records"),
    }, default=str, indent=2)

# =========================
# SIDEBAR
# =========================
with st.sidebar:
    st.header("🛫 Control Centre")
    auto_refresh = st.toggle("Auto refresh every 60 seconds", value=False)
    manual_refresh = st.button("🔄 Refresh live data", use_container_width=True, type="primary")
    st.divider()
    st.subheader("Hotspot detection")
    eps_val = st.slider("DBSCAN eps radius", 0.02, 0.12, DEFAULT_EPS, 0.005)
    min_samples_val = st.slider("Minimum aircraft per hotspot", 2, 15, DEFAULT_MIN_SAMPLES)
    st.caption(f"Spatial radius ≈ {eps_val * 111:.1f} km")
    st.divider()
    st.subheader("ML model")
    if st.button("🎯 Train / refresh model", use_container_width=True):
        with st.spinner("Training from collected snapshots..."):
            reg, clf, xgb_model, info = train_prediction_models()
            if reg is None:
                st.warning("Need at least 50 saved snapshots. Keep collecting data.")
            else:
                st.session_state.reg_model = reg
                st.session_state.clf_model = clf
                st.session_state.xgb_model = xgb_model
                st.session_state.model_info = info
                persist_classical_models()
                st.success(f"Model trained and saved: {info['best_model']}")
    if st.session_state.model_info:
        info = st.session_state.model_info
        if RF_REG_PATH.exists():
            st.caption("✅ Loaded from disk (persists across restarts)")
        st.metric("Samples", f"{info['n_samples']:,}")
        st.metric("RF R²", f"{info['rf_r2']:.3f}")
        st.metric("Classifier accuracy", f"{info['accuracy']:.1%}")
    st.divider()
    st.subheader("Connection")
    if opensky_credentials_available():
        st.success("OpenSky credentials detected")
    else:
        st.info("OpenSky credentials not found. Anonymous access will be used where possible.")
    st.metric("API calls", st.session_state.fetch_count)

# =========================
# HERO
# =========================
st.markdown(
    """
    <div class="hero-card">
      <span class="pill">MSc Dissertation</span><span class="pill">Weather-Adjusted CI</span><span class="pill">Decision Support</span><span class="pill">Exportable Evidence</span>
      <h1>Air Traffic Congestion Intelligence Platform</h1>
      <p>Detects congestion hotspots from live aircraft state vectors, integrates METAR weather stress, evaluates cluster quality, and generates interpretable operational decision-support outputs.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# =========================
# FETCH + PROCESS
# =========================
should_fetch = manual_refresh or st.session_state.df_cache.empty
if auto_refresh and st.session_state.last_fetch:
    should_fetch = should_fetch or (datetime.now() - st.session_state.last_fetch).total_seconds() >= 60
if should_fetch:
    with st.spinner("Fetching live OpenSky aircraft and METAR weather..."):
        df_raw, error = fetch_aircraft()
        metar_data = fetch_metar()
        st.session_state.fetch_count += 1
        if not df_raw.empty:
            st.session_state.df_cache = df_raw
            st.session_state.metar_cache = metar_data
            st.session_state.last_fetch = datetime.now()
            st.toast(f"Fetched {len(df_raw)} aircraft", icon="✅")
        else:
            if error == "rate_limited":
                st.warning("OpenSky rate limit reached. Cached data will be used if available.")
            elif error:
                st.warning(f"Could not fetch aircraft data: {error}")
            if metar_data:
                st.session_state.metar_cache = metar_data
if st.session_state.df_cache.empty:
    st.error("No aircraft data available yet. Click Refresh live data.")
    st.stop()

try:
    df = clean_aircraft_df(st.session_state.df_cache)
except ValueError as exc:
    st.error(str(exc))
    if st.button("Clear cache and retry"):
        st.session_state.df_cache = pd.DataFrame()
        st.rerun()
    st.stop()

metar_data = st.session_state.metar_cache
weather_df = build_weather_df(metar_data)
df, n_clusters, cluster_stats, validity = detect_hotspots(df, eps_val, min_samples_val, metar_data)
cluster_stats = calculate_persistence(cluster_stats)
metrics = calculate_metrics(df, n_clusters, cluster_stats, validity, metar_data)
if should_fetch:
    st.session_state.history.append({"time": datetime.now(), **metrics})
    st.session_state.history = st.session_state.history[-300:]
    save_snapshot(df, metrics, metar_data, cluster_stats)

# =========================
# EXEC SUMMARY
# =========================
risk_label, risk_color = risk_level(metrics["current_operational_risk"])
last_fetch_text = st.session_state.last_fetch.strftime("%H:%M:%S") if st.session_state.last_fetch else "No live fetch yet"
cols = st.columns([1.2, 1, 1, 1, 1])
cols[0].metric("Operational congestion risk", risk_label, f"{metrics['current_operational_risk']:.0%}")
cols[1].metric("Aircraft airborne", metrics["total_aircraft"])
cols[2].metric("Active hotspots", metrics["n_hotspots"])
cols[3].metric("Weather-adjusted CI", f"{metrics['total_CI_weather']:.2f}")
cols[4].metric("Avg weather stress", f"{metrics['avg_weather_stress']:.0%}")
st.caption(f"Last update: {last_fetch_text} | Weather-adjusted CI = (N/A) × (P × W) | DBSCAN radius ≈ {eps_val * 111:.1f} km")

# =========================
# TABS
# =========================
tabs = st.tabs(["🏠 Executive", "🗺️ Live Map", "🔍 Detection", "🌦️ Weather Impact", "📊 Statistics (RQ2)", "🔮 ML Prediction", "⏰ 24h Forecast", "✈️ Airports", "⛽ Fuel/Cost", "🧠 Deep Learning", "📤 Export", "📚 Methods"])

with tabs[0]:
    st.subheader("Executive overview")
    c1, c2 = st.columns([1.25, 1])
    with c1:
        if not cluster_stats.empty:
            top = cluster_stats.iloc[0]
            st.markdown(f"<div class='warn-box'><b>Most critical hotspot:</b> Cluster {int(top['cluster'])}, {int(top['n_aircraft'])} aircraft, weather-adjusted CI {top['CI_weather']:.2f}, nearest airport {top['nearest_airport']}.</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div class='ok-box'><b>No active hotspot</b> detected under the current DBSCAN settings.</div>", unsafe_allow_html=True)
        st.markdown("<div class='small-note'><b>Risk meaning:</b> This is operational congestion risk, not safety/accident risk. It combines detected congestion intensity, METAR weather stress, and time-of-day demand.</div>", unsafe_allow_html=True)
        st.dataframe(weather_df.assign(**{"Weather stress": weather_df["Weather stress"].map(lambda x: f"{x:.0%}")}), use_container_width=True, hide_index=True)
    with c2:
        fig = px.pie(weather_df, names="Flight category", values=[1]*len(weather_df), hole=0.55, title="Airport flight categories")
        st.plotly_chart(fig, use_container_width=True)

with tabs[1]:
    st.subheader("Live aircraft map with hotspots")
    df_map = df.copy()
    df_map["status"] = df_map["cluster"].apply(lambda x: f"Hotspot {int(x)}" if x >= 0 else "Normal")
    fig = px.scatter_mapbox(
        df_map, lat="lat", lon="lon", color="status",
        hover_data={"callsign": True, "country": True, "alt_ft": ":.0f", "velocity": ":.1f", "nearest_airport": True},
        center={"lat": 53.2, "lon": -1.6}, zoom=5.4, height=620,
        title="UK aircraft positions and DBSCAN hotspots",
    )
    for icao, meta in AIRPORTS.items():
        fig.add_trace(go.Scattermapbox(lat=[meta["lat"]], lon=[meta["lon"]], mode="markers+text", marker=dict(size=15, color="black"), text=[icao], textposition="top center", showlegend=False))
    fig.update_layout(mapbox_style="carto-positron", margin={"r": 0, "t": 45, "l": 0, "b": 0})
    st.plotly_chart(fig, use_container_width=True)

with tabs[2]:
    st.subheader("Hotspot detection and cluster validity")
    m = st.columns(5)
    m[0].metric("Clusters", metrics["n_hotspots"])
    m[1].metric("Max cluster size", metrics["max_cluster_size"])
    m[2].metric("Persistence", metrics["max_persistence"])
    m[3].metric("Silhouette", "N/A" if metrics["silhouette"] is None else f"{metrics['silhouette']:.3f}")
    m[4].metric("DB Index", "N/A" if metrics["davies_bouldin"] is None else f"{metrics['davies_bouldin']:.3f}")
    st.metric("Calinski-Harabasz", "N/A" if metrics["calinski_harabasz"] is None else f"{metrics['calinski_harabasz']:.1f}")

    # --- K-Means vs DBSCAN comparative evaluation (proposal RQ1) -------------
    with st.expander("📐 Algorithmic comparison: K-Means vs DBSCAN (RQ1)", expanded=True):
        st.caption(
            "The proposal committed to comparing K-Means and DBSCAN on the same cluster-validity "
            "indices. K-Means uses K-Means++ initialisation; optimal K is selected from a candidate "
            "range (2–6) by silhouette score (elbow + silhouette optimisation as specified in the proposal)."
        )
        km_result = detect_hotspots_kmeans(df, k_range=(2, 6))
        if not km_result["available"]:
            st.info("Not enough aircraft points to fit K-Means at this snapshot. Try again when more aircraft are airborne.")
        else:
            cmp_rows = [
                {
                    "Algorithm": "DBSCAN",
                    "Clusters": metrics["n_hotspots"],
                    "Selected by": f"eps={eps_val:.3f} (≈{eps_val * 111:.1f} km), min_samples set in sidebar",
                    "Silhouette ↑": metrics["silhouette"],
                    "Davies-Bouldin ↓": metrics["davies_bouldin"],
                    "Calinski-Harabasz ↑": metrics["calinski_harabasz"],
                },
                {
                    "Algorithm": "K-Means",
                    "Clusters": km_result["n_clusters"],
                    "Selected by": f"k={km_result['best_k']} chosen by silhouette over k∈[2,6]",
                    "Silhouette ↑": km_result["silhouette"],
                    "Davies-Bouldin ↓": km_result["davies_bouldin"],
                    "Calinski-Harabasz ↑": km_result["calinski_harabasz"],
                },
            ]
            cmp_df = pd.DataFrame(cmp_rows)
            display_cmp = cmp_df.copy()
            for c in ["Silhouette ↑", "Davies-Bouldin ↓", "Calinski-Harabasz ↑"]:
                display_cmp[c] = display_cmp[c].map(lambda v: "N/A" if v is None else (f"{v:.3f}" if c != "Calinski-Harabasz ↑" else f"{v:.1f}"))
            st.dataframe(display_cmp, use_container_width=True, hide_index=True)

            # Verdict line — interpretable summary for the dissertation
            verdicts = []
            db_sil = metrics["silhouette"]
            km_sil = km_result["silhouette"]
            if db_sil is not None and km_sil is not None:
                better = "DBSCAN" if db_sil > km_sil else "K-Means"
                margin = abs(db_sil - km_sil)
                verdicts.append(f"On this snapshot, **{better}** achieves higher silhouette (Δ = {margin:.3f}).")
            if metrics["n_hotspots"] == 0 and km_result["n_clusters"] > 0:
                verdicts.append("DBSCAN found no dense regions at the current eps; K-Means forces K clusters regardless of density, which illustrates exactly why DBSCAN is preferred for *congestion* detection — empty airspace should not be reported as a hotspot.")
            elif km_result["n_clusters"] > 0 and metrics["n_hotspots"] > 0:
                verdicts.append("Both algorithms partition the airspace, but K-Means assumes spherical clusters of comparable size, whereas DBSCAN identifies arbitrarily-shaped dense regions and labels sparse aircraft as noise — operationally more meaningful for congestion analysis.")
            if verdicts:
                st.success(" ".join(verdicts))

            # K sweep — supports the elbow/silhouette method narrative in the dissertation
            if km_result["k_sweep"]:
                sweep_df = pd.DataFrame(km_result["k_sweep"])
                fig_sweep = go.Figure()
                fig_sweep.add_trace(go.Scatter(x=sweep_df["k"], y=sweep_df["silhouette"], mode="lines+markers", name="Silhouette ↑"))
                fig_sweep.add_trace(go.Scatter(x=sweep_df["k"], y=sweep_df["davies_bouldin"], mode="lines+markers", name="Davies-Bouldin ↓", yaxis="y2"))
                fig_sweep.update_layout(
                    title="K-Means: validity indices across K",
                    xaxis_title="K (number of clusters)",
                    yaxis=dict(title="Silhouette", side="left"),
                    yaxis2=dict(title="Davies-Bouldin", side="right", overlaying="y"),
                    height=320,
                )
                st.plotly_chart(fig_sweep, use_container_width=True)

    if not cluster_stats.empty:
        display = cluster_stats[["cluster", "nearest_airport", "n_aircraft", "area_km2", "P", "weather_stress", "CI_raw", "CI_weather", "mean_alt_ft", "mean_speed", "lat", "lon"]].copy()
        display.columns = ["Cluster", "Nearest airport", "Aircraft", "Area km²", "Persistence", "Weather stress", "CI raw", "CI weather", "Mean altitude ft", "Mean speed", "Lat", "Lon"]
        display["Weather stress"] = display["Weather stress"].map(lambda x: f"{x:.0%}")
        st.dataframe(display.round(2), use_container_width=True, hide_index=True)

        # 2D cluster scatter visualization
        st.markdown("#### 2D cluster spatial distribution")
        df_clustered = df[df.get("cluster", -1) >= 0].copy() if "cluster" in df.columns else pd.DataFrame()
        if not df_clustered.empty:
            df_clustered["cluster_label"] = "Cluster " + df_clustered["cluster"].astype(str)
            fig2d = px.scatter_mapbox(
                df_clustered,
                lat="lat", lon="lon",
                color="cluster_label",
                hover_data=["alt", "velocity"] if "alt" in df_clustered.columns else None,
                zoom=5, height=500,
                title="Aircraft grouped by 2D DBSCAN cluster",
            )
            fig2d.update_layout(mapbox_style="open-street-map", margin={"r": 0, "t": 40, "l": 0, "b": 0})
            st.plotly_chart(fig2d, use_container_width=True)
        else:
            # Fallback: scatter with cluster centers from cluster_stats
            fig_centers = px.scatter_mapbox(
                cluster_stats,
                lat="lat", lon="lon",
                size="n_aircraft",
                color="CI_weather",
                color_continuous_scale="Reds",
                hover_data=["nearest_airport", "n_aircraft", "P", "CI_weather"],
                zoom=5, height=500,
                title="Cluster centroids (size = aircraft count, colour = weather-adjusted CI)",
            )
            fig_centers.update_layout(mapbox_style="open-street-map", margin={"r": 0, "t": 40, "l": 0, "b": 0})
            st.plotly_chart(fig_centers, use_container_width=True)
    else:
        st.info("No clusters found. Try increasing eps or lowering min_samples in the sidebar. UK airspace is typically quietest 22:00–06:00 UK time.")
    st.divider()
    st.subheader("3D altitude-aware clustering")
    if st.button("Run 3D analysis", type="primary"):
        df_3d = df.dropna(subset=["lat", "lon", "alt"]).copy()
        if len(df_3d) < 10:
            st.warning("Need at least 10 aircraft for 3D analysis.")
        else:
            df_3d["alt_scaled"] = df_3d["alt"] / 100000
            labels_3d = DBSCAN(eps=0.08, min_samples=3).fit_predict(df_3d[["lat", "lon", "alt_scaled"]].values)
            df_3d["cluster_3d"] = labels_3d
            st.session_state.cluster_3d_results = {"df": df_3d, "n_3d": len(set(labels_3d)) - (1 if -1 in labels_3d else 0)}
    if st.session_state.cluster_3d_results:
        result = st.session_state.cluster_3d_results
        df_3d = result["df"]
        cc = df_3d[df_3d["cluster_3d"] >= 0].copy()
        c31, c32 = st.columns(2)
        c31.metric("2D clusters", metrics["n_hotspots"])
        c32.metric("3D clusters", result["n_3d"])
        if not cc.empty:
            cc["alt_ft"] = cc["alt"] * 3.28084
            fig3 = px.scatter_3d(cc.sample(min(len(cc), 800)), x="lon", y="lat", z="alt_ft", color="cluster_3d", title="3D congestion structure by altitude", height=560)
            st.plotly_chart(fig3, use_container_width=True)

with tabs[3]:
    st.subheader("Weather impact integration")
    st.markdown("This is the key RQ2 improvement: wind, visibility, ceiling, pressure and flight category are converted into a weather stress score and used to adjust CI.")
    wd = weather_df.copy()
    wd["Weather stress %"] = wd["Weather stress"].map(lambda x: f"{x:.0%}")
    st.dataframe(wd.drop(columns=["Weather stress"]), use_container_width=True, hide_index=True)
    figw = px.bar(weather_df, x="ICAO", y="Weather stress", color="Weather stress", text=weather_df["Weather stress"].map(lambda x: f"{x:.0%}"), title="METAR weather stress by airport")
    figw.update_layout(yaxis_tickformat=".0%")
    st.plotly_chart(figw, use_container_width=True)
    st.latex(r"CI_{weather}=\frac{N}{A}\times(P\times W)")
    st.caption("W is a weather factor derived from wind, visibility, ceiling, flight category, pressure deviation and significant weather tokens.")

with tabs[4]:
    st.subheader("Statistical analysis (RQ2): does weather drive congestion?")
    st.markdown(
        "ANOVA, Pearson correlation and temporal patterns are computed from the saved historical snapshots. "
        "This updated section reads the flat JSONL fields written by save_snapshot(), so it avoids the old nan/blank results."
    )

    history_records = load_history_records()
    hist_df = prepare_training_df(history_records)

    if len(history_records) < 30 or hist_df.empty:
        st.info(
            f"Statistical tests need at least 30 usable snapshots. Raw records: {len(history_records):,}; "
            f"usable records after cleaning: {len(hist_df):,}. Keep auto-refresh on to collect more evidence."
        )
    else:
        st.markdown(f"**Records analysed:** {len(hist_df):,}")
        hist_df = hist_df.copy()
        wind_cols = [c for c in ["EGLL_wind", "EGKK_wind", "EGLC_wind", "EGCC_wind", "EGGP_wind"] if c in hist_df.columns]
        hist_df["avg_wind_all"] = hist_df[wind_cols].mean(axis=1) if wind_cols else 0
        hist_df["wind_category"] = pd.cut(
            hist_df["avg_wind_all"], bins=[-0.1, 5, 15, 100], labels=["Low", "Moderate", "High"]
        ).astype(str)
        hist_df = hist_df[hist_df["wind_category"] != "nan"].copy()

        st.markdown("#### Data quality for statistical testing")
        qc_cols = st.columns(5)
        qc_cols[0].metric("Usable snapshots", f"{len(hist_df):,}")
        qc_cols[1].metric("Unique hours", int(hist_df["hour"].nunique()) if "hour" in hist_df.columns else 0)
        qc_cols[2].metric("Wind std", f"{hist_df['avg_wind_all'].std():.2f} kt")
        qc_cols[3].metric("Hotspot std", f"{hist_df['n_hotspots'].std():.2f}")
        qc_cols[4].metric("Risk std", f"{hist_df.get('current_operational_risk', pd.Series([0])).std():.3f}")

        st.markdown("#### Wind category breakdown")
        cat_counts = hist_df["wind_category"].value_counts().reindex(["Low", "Moderate", "High"]).fillna(0).astype(int)
        cat_cols = st.columns(3)
        cat_cols[0].metric("Low (0–5 kt)", int(cat_counts.get("Low", 0)))
        cat_cols[1].metric("Moderate (5–15 kt)", int(cat_counts.get("Moderate", 0)))
        cat_cols[2].metric("High (>15 kt)", int(cat_counts.get("High", 0)))
        n_categories = int((cat_counts > 0).sum())

        if n_categories < 2:
            st.warning(
                "Statistical tests need at least two populated wind categories. Current weather may be too uniform. "
                "The dashboard will still show distributions and temporal patterns, but tests that require variance are reported honestly."
            )

        st.markdown("#### ANOVA — wind category vs hotspot count")
        groups = [g["n_hotspots"].astype(float).values for _, g in hist_df.groupby("wind_category") if len(g) >= 2]
        if len(groups) >= 2 and any(np.std(g) > 0 for g in groups):
            f_stat, p_val = stats.f_oneway(*groups)
            if np.isfinite(f_stat) and np.isfinite(p_val):
                sig = "HIGHLY SIGNIFICANT" if p_val < 0.001 else ("SIGNIFICANT" if p_val < 0.05 else "NOT SIGNIFICANT")
                sig_emoji = "✅" if p_val < 0.05 else "⚠️"
                a = st.columns(3)
                a[0].metric("F-statistic", f"{f_stat:.2f}")
                a[1].metric("p-value", f"{p_val:.2e}" if p_val < 0.001 else f"{p_val:.4f}")
                a[2].metric("Significance", f"{sig_emoji} {sig}")
            else:
                st.info("ANOVA produced non-finite values because the groups have too little variance.")
        else:
            st.info("ANOVA unavailable: need at least two wind categories with ≥2 records and non-zero hotspot variance.")

        agg_kwargs = dict(
            mean_hotspots=("n_hotspots", "mean"),
            std_hotspots=("n_hotspots", "std"),
            n_samples=("n_hotspots", "size"),
            mean_aircraft=("total_aircraft", "mean"),
        )
        if "current_operational_risk" in hist_df.columns:
            agg_kwargs["mean_risk"] = ("current_operational_risk", "mean")
        if "EGLL_weather_stress" in hist_df.columns:
            agg_kwargs["mean_weather"] = ("EGLL_weather_stress", "mean")
        grp_stats = hist_df.groupby("wind_category").agg(**agg_kwargs).round(3).reset_index()
        st.dataframe(grp_stats, use_container_width=True, hide_index=True)

        st.markdown("#### Pearson correlation")
        possible_pairs = [
            ("avg_wind_all", "total_aircraft", "Wind vs aircraft count"),
            ("avg_wind_all", "n_hotspots", "Wind vs hotspots"),
            ("EGLL_weather_stress", "current_operational_risk", "Weather stress vs risk"),
            ("hour", "total_aircraft", "Hour of day vs aircraft"),
            ("max_CI_weather", "current_operational_risk", "Weather-adjusted CI vs risk"),
        ]
        cor_cols = st.columns(3)
        for i, (x, y, label) in enumerate(possible_pairs):
            with cor_cols[i % 3]:
                if x not in hist_df.columns or y not in hist_df.columns or len(hist_df) <= 5:
                    st.metric(label, "—")
                    continue
                x_vals = pd.to_numeric(hist_df[x], errors="coerce").fillna(0).astype(float).values
                y_vals = pd.to_numeric(hist_df[y], errors="coerce").fillna(0).astype(float).values
                if np.std(x_vals) > 0 and np.std(y_vals) > 0:
                    r, p = stats.pearsonr(x_vals, y_vals)
                    st.metric(label, f"r = {r:.3f}", delta=f"p = {p:.2e}" if p < 0.001 else f"p = {p:.3f}")
                else:
                    st.metric(label, "insufficient variance")
                    st.caption(f"sigma({x})={np.std(x_vals):.2f}, sigma({y})={np.std(y_vals):.2f}")

        st.markdown("#### Distribution by wind category")
        if n_categories >= 2:
            b1, b2 = st.columns(2)
            with b1:
                st.plotly_chart(px.box(hist_df, x="wind_category", y="n_hotspots", color="wind_category", title="Hotspots by wind category", category_orders={"wind_category": ["Low", "Moderate", "High"]}), use_container_width=True)
            with b2:
                st.plotly_chart(px.box(hist_df, x="wind_category", y="total_aircraft", color="wind_category", title="Aircraft by wind category", category_orders={"wind_category": ["Low", "Moderate", "High"]}), use_container_width=True)
        else:
            st.info("Box plots require at least two populated wind categories. Histograms are shown instead.")
            h1, h2 = st.columns(2)
            with h1:
                st.plotly_chart(px.histogram(hist_df, x="n_hotspots", nbins=30, title="Hotspot count distribution"), use_container_width=True)
            with h2:
                st.plotly_chart(px.histogram(hist_df, x="total_aircraft", nbins=30, title="Aircraft count distribution"), use_container_width=True)

        st.markdown("#### Temporal pattern (hourly)")
        if "hour" in hist_df.columns and hist_df["hour"].nunique() >= 2:
            hourly = hist_df.groupby("hour").agg(aircraft=("total_aircraft", "mean"), hotspots=("n_hotspots", "mean"), risk=("current_operational_risk", "mean")).reset_index()
            fig_h = go.Figure()
            fig_h.add_trace(go.Bar(x=hourly["hour"], y=hourly["aircraft"], name="Aircraft", marker_color="#38B2AC", yaxis="y"))
            fig_h.add_trace(go.Scatter(x=hourly["hour"], y=hourly["hotspots"], name="Hotspots", line=dict(color="#EF553B", width=3), yaxis="y2"))
            fig_h.add_trace(go.Scatter(x=hourly["hour"], y=hourly["risk"] * 100, name="Risk %", line=dict(color="#7C3AED", width=2, dash="dot"), yaxis="y3"))
            fig_h.update_layout(title="Hourly pattern: aircraft, hotspots and risk", xaxis_title="Hour of day", yaxis=dict(title="Aircraft", side="left"), yaxis2=dict(title="Hotspots", side="right", overlaying="y"), yaxis3=dict(title="Risk %", side="right", overlaying="y", anchor="free", position=0.94), height=420, hovermode="x unified")
            st.plotly_chart(fig_h, use_container_width=True)
        else:
            st.info("Temporal pattern needs records spanning multiple hours.")

        st.caption("This section is robust against uniform weather or constant hotspot values. If data variance is too low, the dashboard reports 'insufficient variance' instead of displaying misleading NaN values.")

with tabs[5]:
    st.subheader("Machine-learning prediction")
    if st.session_state.reg_model is None:
        st.info("Train the model after collecting at least 50 snapshots. Until then, the project can still use transparent CI + weather risk.")
    else:
        info = st.session_state.model_info
        p = st.columns(4)
        p[0].metric("Samples", f"{info['n_samples']:,}")
        p[1].metric("RF R²", f"{info['rf_r2']:.3f}")
        p[2].metric("RF RMSE", f"{info['rf_rmse']:.2f}")
        p[3].metric("Classifier accuracy", f"{info['accuracy']:.1%}")

        st.caption(
            f"Split strategy: **{info.get('split_strategy', 'temporal_80_20')}** — the last 20% of snapshots in time order are held out as a test set. "
            "Time-ordered splitting avoids the autocorrelation leakage that a random split introduces when consecutive snapshots are minutes apart."
        )

        if info.get("xgb_metrics"):
            st.dataframe(pd.DataFrame([
                {"Model": "Random Forest", "R²": info["rf_r2"], "RMSE": info["rf_rmse"], "MAE": info["rf_mae"]},
                {"Model": "XGBoost", "R²": info["xgb_metrics"]["r2"], "RMSE": info["xgb_metrics"]["rmse"], "MAE": info["xgb_metrics"]["mae"]},
            ]).round(4), use_container_width=True, hide_index=True)

        # --- Full classifier diagnostics ---------------------------------------
        clf_metrics = info.get("clf_metrics") or {}
        if clf_metrics.get("precision") is not None:
            with st.expander("📋 Classifier diagnostics — precision, recall, F1, confusion matrix", expanded=True):
                cc = st.columns(5)
                cc[0].metric("Accuracy", f"{clf_metrics['accuracy']:.1%}")
                cc[1].metric("Precision", f"{clf_metrics['precision']:.3f}")
                cc[2].metric("Recall", f"{clf_metrics['recall']:.3f}")
                cc[3].metric("F1", f"{clf_metrics['f1']:.3f}")
                cc[4].metric("Majority-class baseline", f"{clf_metrics['baseline_majority_accuracy']:.1%}")

                lift = clf_metrics["accuracy"] - clf_metrics["baseline_majority_accuracy"]
                if lift <= 0.01:
                    st.warning(
                        f"⚠️ The classifier's accuracy ({clf_metrics['accuracy']:.1%}) is essentially at the majority-class baseline "
                        f"({clf_metrics['baseline_majority_accuracy']:.1%}). With class imbalance, this means accuracy alone is uninformative — "
                        f"the F1 score ({clf_metrics['f1']:.3f}) is the metric to report in the dissertation."
                    )
                else:
                    st.success(
                        f"✅ The classifier beats the majority-class baseline by {lift:.1%} ({clf_metrics['accuracy']:.1%} vs {clf_metrics['baseline_majority_accuracy']:.1%}). "
                        f"This shows the model is learning a real signal beyond class frequency."
                    )

                cm = clf_metrics.get("confusion_matrix")
                support = clf_metrics.get("support") or {}
                if cm:
                    cm_arr = np.array(cm)
                    cm_df = pd.DataFrame(
                        cm_arr,
                        index=["Actual: no hotspot", "Actual: hotspot"],
                        columns=["Predicted: no hotspot", "Predicted: hotspot"],
                    )
                    st.dataframe(cm_df, use_container_width=True)
                    st.caption(
                        f"Test-set composition: {support.get('negatives', 0)} negatives, {support.get('positives', 0)} positives. "
                        "Reading the matrix: diagonal cells are correct predictions; off-diagonal cells are errors. "
                        "In a safety-relevant setting like air-traffic congestion, false negatives (missed hotspots) typically matter more than false positives."
                    )

        winds = current_winds(metar_data)
        col1, col2, col3 = st.columns(3)
        with col1:
            egll = st.number_input("EGLL wind kt", 0, 60, winds.get("EGLL", 10))
            egkk = st.number_input("EGKK wind kt", 0, 60, winds.get("EGKK", 10))
        with col2:
            eglc = st.number_input("EGLC wind kt", 0, 60, winds.get("EGLC", 10))
            hour = st.slider("Arrival hour", 0, 23, datetime.now().hour)
        with col3:
            dow = st.selectbox("Day", list(range(7)), format_func=lambda x: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][x], index=datetime.now().weekday())
            apt = st.selectbox("Weather station", list(AIRPORTS.keys()), format_func=lambda x: f"{x} - {AIRPORTS[x]['name']}")
        winds_custom = {"EGLL": egll, "EGKK": egkk, "EGLC": eglc}
        reg_model = st.session_state.xgb_model if st.session_state.xgb_model is not None else st.session_state.reg_model
        hotspots, prob = predict_hotspots_and_risk(reg_model, st.session_state.clf_model, info["features"], winds_custom, metar_data.get(apt, {}), hour, dow, metrics["max_CI_weather"])
        rlabel, _ = risk_level(prob)
        rr = st.columns(3)
        rr[0].metric("Predicted hotspots", f"{hotspots:.1f}")
        rr[1].metric("Operational congestion risk", f"{prob:.1%}")
        rr[2].metric("Risk level", rlabel)

        # Feature importance — show both models side by side
        st.markdown("#### Feature importance")
        imp_rows = []
        if hasattr(st.session_state.reg_model, "feature_importances_"):
            for f, v in zip(info["features"], st.session_state.reg_model.feature_importances_):
                imp_rows.append({"Feature": f, "Importance": float(v), "Model": "Random Forest"})
        if st.session_state.xgb_model is not None and hasattr(st.session_state.xgb_model, "feature_importances_"):
            for f, v in zip(info["features"], st.session_state.xgb_model.feature_importances_):
                imp_rows.append({"Feature": f, "Importance": float(v), "Model": "XGBoost"})
        if imp_rows:
            imp_df = pd.DataFrame(imp_rows)
            fig_imp = px.bar(imp_df, x="Importance", y="Feature", color="Model", orientation="h", barmode="group", title="Feature importance — Random Forest vs XGBoost")
            fig_imp.update_layout(height=420)
            st.plotly_chart(fig_imp, use_container_width=True)
            top_feature = imp_df.groupby("Feature")["Importance"].mean().idxmax()
            st.caption(f"Most influential feature across both models: **{top_feature}**. Comparing feature importance across model families is a basic check that the signal is real and not an artefact of one algorithm.")

        # SHAP — model-agnostic explainability (optional)
        with st.expander("🔬 SHAP explainability (advanced)"):
            try:
                import shap
                shap_model = st.session_state.xgb_model if st.session_state.xgb_model is not None else st.session_state.reg_model
                if st.button("Compute SHAP values"):
                    with st.spinner("Computing SHAP values…"):
                        history_records_shap = load_history_records()
                        if len(history_records_shap) >= 30:
                            train_df_shap = prepare_training_df(history_records_shap)
                            if not train_df_shap.empty and len(train_df_shap) > 10:
                                X_shap = train_df_shap[info["features"]].sample(min(200, len(train_df_shap)), random_state=42)
                                explainer = shap.TreeExplainer(shap_model)
                                shap_values = explainer.shap_values(X_shap)
                                mean_abs = np.abs(shap_values).mean(axis=0)
                                shap_df = pd.DataFrame({"Feature": info["features"], "Mean |SHAP|": mean_abs}).sort_values("Mean |SHAP|")
                                st.plotly_chart(px.bar(shap_df, x="Mean |SHAP|", y="Feature", orientation="h", title="SHAP feature importance (mean absolute value)"), use_container_width=True)
                                st.caption("SHAP values are computed model-agnostically and represent each feature's average contribution to the model's predictions on a held-out sample. Unlike tree-based feature_importances_, SHAP is consistent and locally accurate.")
                            else:
                                st.warning("Need more historical training data for SHAP.")
                        else:
                            st.info(f"SHAP needs ≥ 30 history records. Currently have {len(history_records_shap)}.")
            except ImportError:
                st.info("SHAP not installed. Run: `python -m pip install shap` to enable model-agnostic explainability.")

with tabs[6]:
    st.subheader("24-hour weather-adjusted arrival forecast")
    airport = st.selectbox("Target airport", list(AIRPORTS.keys()), format_func=lambda x: f"{x} - {AIRPORTS[x]['name']}", key="forecast_airport")
    day = st.selectbox("Forecast day", list(range(7)), format_func=lambda x: ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"][x], index=datetime.now().weekday(), key="forecast_day")
    rows = []
    winds = current_winds(metar_data)
    metar = metar_data.get(airport, {})
    if st.session_state.reg_model is not None:
        reg_model = st.session_state.xgb_model if st.session_state.xgb_model is not None else st.session_state.reg_model
        for h in range(24):
            hot, pr = predict_hotspots_and_risk(reg_model, st.session_state.clf_model, st.session_state.model_info["features"], winds, metar, h, day, metrics["max_CI_weather"])
            pr = min(0.97, pr * AIRPORTS[airport]["strategic_weight"])
            rows.append({"Hour": f"{h:02d}:00", "Predicted hotspots": round(hot, 2), "Risk probability": pr, "Risk": risk_level(pr)[0]})
    else:
        # Transparent fallback without ML.
        ci_context = max(metrics["max_CI_weather"], 0.5)
        for h in range(24):
            pr = operational_risk(ci_context, metar, h, day) * AIRPORTS[airport]["strategic_weight"]
            rows.append({"Hour": f"{h:02d}:00", "Predicted hotspots": np.nan, "Risk probability": min(0.97, pr), "Risk": risk_level(min(0.97, pr))[0]})
    forecast_df = pd.DataFrame(rows)
    colors = ["green" if p < 0.4 else "orange" if p < 0.7 else "red" for p in forecast_df["Risk probability"]]
    figf = go.Figure(go.Bar(x=forecast_df["Hour"], y=forecast_df["Risk probability"] * 100, marker_color=colors, text=[f"{p:.0%}" for p in forecast_df["Risk probability"]], textposition="auto"))
    figf.update_layout(title=f"Arrival congestion risk forecast: {AIRPORTS[airport]['name']}", xaxis_title="Hour", yaxis_title="Risk probability (%)", height=460)
    st.plotly_chart(figf, use_container_width=True)
    b, w = st.columns(2)
    with b:
        st.success("Best arrival windows")
        st.dataframe(forecast_df.nsmallest(3, "Risk probability").assign(**{"Risk probability": lambda x: x["Risk probability"].map(lambda v: f"{v:.1%}")}), use_container_width=True, hide_index=True)
    with w:
        st.error("Highest-risk windows")
        st.dataframe(forecast_df.nlargest(3, "Risk probability").assign(**{"Risk probability": lambda x: x["Risk probability"].map(lambda v: f"{v:.1%}")}), use_container_width=True, hide_index=True)

with tabs[7]:
    st.subheader("Alternative airport recommender")
    hour = st.slider("Arrival hour", 0, 23, datetime.now().hour, key="airport_hour")
    dow = st.selectbox("Arrival day", list(range(7)), format_func=lambda x: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][x], index=datetime.now().weekday(), key="airport_day")
    rows = []
    winds = current_winds(metar_data)
    for code, meta in AIRPORTS.items():
        metar = metar_data.get(code, {})
        if st.session_state.reg_model is not None:
            reg_model = st.session_state.xgb_model if st.session_state.xgb_model is not None else st.session_state.reg_model
            hot, pr = predict_hotspots_and_risk(reg_model, st.session_state.clf_model, st.session_state.model_info["features"], winds, metar, hour, dow, metrics["max_CI_weather"])
        else:
            hot = np.nan
            pr = operational_risk(max(metrics["max_CI_weather"], 0.5), metar, hour, dow)
        pr = min(0.97, pr * meta["strategic_weight"])
        rows.append({"ICAO": code, "Airport": meta["name"], "City": meta["city"], "Capacity/hr": meta["capacity"], "Runways": meta["runways"], "Weather stress": weather_stress(metar), "Risk probability": pr, "Risk": risk_level(pr)[0]})
    airports_df = pd.DataFrame(rows).sort_values("Risk probability")
    best = airports_df.iloc[0]
    st.success(f"Recommended: {best['Airport']} ({best['ICAO']}) — {best['Risk']} / {best['Risk probability']:.1%}")
    show = airports_df.copy()
    show["Weather stress"] = show["Weather stress"].map(lambda x: f"{x:.0%}")
    show["Risk probability"] = show["Risk probability"].map(lambda x: f"{x:.1%}")
    st.dataframe(show, use_container_width=True, hide_index=True)
    st.plotly_chart(px.bar(airports_df, x="ICAO", y="Risk probability", color="Risk probability", title="Airport congestion-risk ranking"), use_container_width=True)

with tabs[8]:
    st.subheader("Fuel, cost and CO₂ impact")
    col1, col2, col3 = st.columns(3)
    with col1:
        flight_no = st.text_input("Flight number", "BA123")
        target = st.selectbox("Target airport", list(AIRPORTS.keys()), format_func=lambda x: f"{x} - {AIRPORTS[x]['name']}", key="cost_target")
    with col2:
        hour = st.slider("Arrival hour", 0, 23, 14, key="cost_hour")
        dow = st.selectbox("Day", list(range(7)), format_func=lambda x: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][x], key="cost_day")
    with col3:
        manual_prob = st.slider("Optional manual risk adjustment", 0.0, 1.0, metrics["current_operational_risk"], 0.01)
    # Use current risk by default; manual adjustment supports scenario analysis.
    hot_context = metrics["max_cluster_size"] if metrics["max_cluster_size"] else 1
    cost = calculate_fuel_cost(manual_prob, hot_context)
    rlabel, _ = risk_level(manual_prob)
    c = st.columns(5)
    c[0].metric("Risk", rlabel, f"{manual_prob:.0%}")
    c[1].metric("Expected holding", f"{cost['holding_min']:.1f} min")
    c[2].metric("Extra fuel", f"{cost['fuel_kg']:.0f} kg")
    c[3].metric("Extra cost", f"€{cost['cost_eur']:.0f}")
    c[4].metric("Extra CO₂", f"{cost['co2_kg']:.0f} kg")
    st.caption("These are indicative academic estimates, not operational dispatch values.")

with tabs[9]:
    st.subheader("Deep-learning sequence forecast")
    st.markdown(
        "This section adds a genuine deep-learning component while keeping DBSCAN and weather-adjusted CI as the main research contribution. "
        "The LSTM/GRU model learns from previous time windows and predicts the next operational congestion risk."
    )
    st.latex(r"\hat{R}_{t+1}=f(X_t, X_{t-1}, \ldots, X_{t-n})")

    if not TENSORFLOW_AVAILABLE:
        st.warning("TensorFlow is not installed in this Python environment. Install it with: python -m pip install tensorflow")
    else:
        hist_for_dl = prepare_training_df(load_history_records())
        dcols = st.columns(4)
        dcols[0].metric("Usable records", f"{len(hist_for_dl):,}")
        dcols[1].metric("Recommended minimum", "300+")
        dcols[2].metric("Current DL status", "Trained" if st.session_state.dl_model is not None else "Not trained")
        dcols[3].metric("Architecture", st.session_state.dl_info.get("architecture", "LSTM") if st.session_state.dl_info else "LSTM")

        c1, c2, c3 = st.columns([1, 1, 2])
        with c1:
            lookback_ui = st.slider(
                "Lookback windows",
                6, 48, 12,
                help="Number of previous saved snapshots used to forecast the next congestion-risk value.",
            )
        with c2:
            architecture_ui = st.selectbox("Architecture", ["LSTM", "GRU"])
        with c3:
            st.info(
                "**Academic role:** Use this as the advanced model and compare it against Random Forest/XGBoost. "
                "If the dataset is still small, report it as an experimental extension rather than the main evidence."
            )

        if st.button("🧠 Train deep-learning sequence model", type="primary"):
            with st.spinner("Training sequence model..."):
                dl_model, sx, sy, dl_info = train_deep_learning_model(lookback=lookback_ui, architecture=architecture_ui)
                if dl_model is None:
                    st.error(dl_info.get("message", "Could not train deep-learning model."))
                else:
                    st.session_state.dl_model = dl_model
                    st.session_state.dl_scaler_x = sx
                    st.session_state.dl_scaler_y = sy
                    st.session_state.dl_info = dl_info
                    persist_dl_model()
                    st.success(f"{dl_info['architecture']} trained and saved successfully.")

        if st.session_state.dl_info:
            info_dl = st.session_state.dl_info
            m = st.columns(5)
            m[0].metric("Architecture", info_dl["architecture"])
            m[1].metric("Sequences", f"{info_dl['n_sequences']:,}")
            m[2].metric("RMSE", f"{info_dl['rmse']:.3f}")
            m[3].metric("MAE", f"{info_dl['mae']:.3f}")
            m[4].metric("R²", f"{info_dl['r2']:.3f}")

            # --- Persistence baseline ("predict last seen value") ---------------
            pb = info_dl.get("persistence_baseline") or {}
            if pb.get("available"):
                with st.expander("📏 Persistence baseline — does the deep model beat 'predict the last value'?", expanded=True):
                    st.caption(
                        "Snapshots are highly autocorrelated, so a trivial 'predict the last value' baseline already scores high. "
                        "For the LSTM/GRU contribution to be meaningful, it must beat this baseline. This is the academic yardstick "
                        "for sequence models on autocorrelated data."
                    )
                    bb = st.columns(4)
                    bb[0].metric("Persistence RMSE", f"{pb['rmse']:.3f}")
                    bb[1].metric("Persistence MAE", f"{pb['mae']:.3f}")
                    bb[2].metric("Persistence R²", f"{pb['r2']:.3f}")
                    rmse_gain = (pb["rmse"] - info_dl["rmse"]) / pb["rmse"] if pb["rmse"] > 0 else 0
                    bb[3].metric("RMSE improvement", f"{rmse_gain:.1%}",
                                 delta=f"{'beats' if rmse_gain > 0 else 'loses to'} baseline")

                    if rmse_gain > 0.05:
                        st.success(
                            f"✅ The {info_dl['architecture']} reduces RMSE by {rmse_gain:.1%} vs the persistence baseline. "
                            "This is genuine added value from sequence modelling and supports the deep-learning extension as a real contribution."
                        )
                    elif rmse_gain > 0:
                        st.warning(
                            f"⚠️ The {info_dl['architecture']} beats persistence by only {rmse_gain:.1%}. "
                            "The deep-learning extension adds marginal value at the current data scale. "
                            "Report this honestly in the dissertation as 'modest improvement over persistence baseline at n={n} sequences'.".format(n=info_dl["n_sequences"])
                        )
                    else:
                        st.error(
                            f"❌ The {info_dl['architecture']} does NOT beat the persistence baseline. "
                            "Frame the deep-learning component as a methodological exploration that did not yet outperform a trivial baseline at the current data scale, "
                            "and recommend more data / longer horizons as future work."
                        )

            next_risk = predict_next_risk_deep_learning()
            if next_risk is not None:
                label, _ = risk_level(next_risk)
                st.success(f"Next-window deep-learning forecast: {label} / {next_risk:.1%}")

            comp_rows = []
            if st.session_state.model_info:
                comp_rows.append({
                    "Model": "Random Forest",
                    "Type": "Classical ML baseline",
                    "Target": "Hotspots / risk",
                    "RMSE": st.session_state.model_info.get("rf_rmse"),
                    "MAE": st.session_state.model_info.get("rf_mae"),
                    "R²": st.session_state.model_info.get("rf_r2"),
                })
                if st.session_state.model_info.get("xgb_metrics"):
                    xm = st.session_state.model_info["xgb_metrics"]
                    comp_rows.append({
                        "Model": "XGBoost",
                        "Type": "Boosted-tree baseline",
                        "Target": "Hotspots",
                        "RMSE": xm.get("rmse"),
                        "MAE": xm.get("mae"),
                        "R²": xm.get("r2"),
                    })
            comp_rows.append({
                "Model": info_dl["architecture"],
                "Type": "Deep learning sequence",
                "Target": "Next operational risk",
                "RMSE": info_dl["rmse"],
                "MAE": info_dl["mae"],
                "R²": info_dl["r2"],
            })
            pb_row = info_dl.get("persistence_baseline") or {}
            if pb_row.get("available"):
                comp_rows.append({
                    "Model": "Persistence (naive)",
                    "Type": "Yardstick baseline",
                    "Target": "Next operational risk",
                    "RMSE": pb_row.get("rmse"),
                    "MAE": pb_row.get("mae"),
                    "R²": pb_row.get("r2"),
                })
            st.dataframe(pd.DataFrame(comp_rows).round(4), use_container_width=True, hide_index=True)

            actual = np.array(info_dl.get("actual", []))
            predicted = np.array(info_dl.get("predicted", []))
            if len(actual) and len(predicted):
                plot_df = pd.DataFrame({"Step": np.arange(len(actual)), "Actual risk": actual, "Predicted risk": predicted})
                fig_dl = go.Figure()
                fig_dl.add_trace(go.Scatter(x=plot_df["Step"], y=plot_df["Actual risk"], mode="lines+markers", name="Actual"))
                fig_dl.add_trace(go.Scatter(x=plot_df["Step"], y=plot_df["Predicted risk"], mode="lines+markers", name="Predicted"))
                fig_dl.update_layout(title="Deep-learning actual vs predicted next risk", yaxis_tickformat=".0%", height=430)
                st.plotly_chart(fig_dl, use_container_width=True)

        st.markdown("### How to write this in the dissertation")
        st.write(
            "DBSCAN remains the core unsupervised hotspot detector. Random Forest/XGBoost provide interpretable baseline prediction, "
            "while the LSTM/GRU extension tests whether sequential temporal patterns improve next-window congestion-risk forecasting."
        )

with tabs[10]:
    st.subheader("Evidence export")
    export_payload = make_download_payload(df, cluster_stats, metrics, weather_df)
    st.download_button("⬇️ Download full evidence JSON", export_payload, file_name=f"atc_evidence_{datetime.now():%Y%m%d_%H%M%S}.json", mime="application/json", use_container_width=True)
    if not cluster_stats.empty:
        st.download_button("⬇️ Download hotspot clusters CSV", cluster_stats.to_csv(index=False), file_name=f"hotspot_clusters_{datetime.now():%Y%m%d_%H%M%S}.csv", mime="text/csv", use_container_width=True)
    # Weather and history exports
    st.download_button("⬇️ Download current weather CSV", weather_df.to_csv(index=False), file_name=f"weather_{datetime.now():%Y%m%d_%H%M%S}.csv", mime="text/csv", use_container_width=True)
    history_records = load_history_records()
    if history_records:
        st.download_button(f"⬇️ Download history snapshots JSONL ({len(history_records):,} records)", "\n".join([json.dumps(r) for r in history_records]), file_name=f"history_{datetime.now():%Y%m%d_%H%M%S}.jsonl", mime="application/x-ndjson", use_container_width=True)
    st.markdown("### Dissertation interpretation")
    st.write("This application directly supports the project aim by combining OpenSky aircraft state vectors, DBSCAN hotspot detection, weather-adjusted congestion intensity, cluster validity metrics, and decision-support outputs.")

with tabs[11]:
    st.subheader("Methods and glossary")
    st.markdown("Quick reference for every metric, formula and algorithm used in this dashboard. Useful as a one-page summary for the supervisor meeting and the dissertation methodology chapter.")

    st.markdown("### 1. Data sources")
    st.markdown("""
- **OpenSky Network REST API** — ADS-B state vectors (lat, lon, altitude, velocity, heading) for all aircraft in the UK bounding box. Refreshed every 60 s.
- **NOAA Aviation Weather METAR API** — surface observations for EGLL, EGKK, EGLC, EGCC, EGGP. Wind, visibility, ceiling, QNH, flight category.
- **Snapshot history** — every refresh appends to `data_congestion/history.jsonl` for longitudinal statistical analysis and ML training.
""")

    st.markdown("### 2. Hotspot detection (RQ1, RQ3)")
    st.markdown("**DBSCAN** — Density-Based Spatial Clustering of Applications with Noise. Groups aircraft that are within `eps` degrees of latitude/longitude of each other and have at least `min_samples` neighbours. Aircraft not meeting the density requirement are labelled noise (-1) and excluded from clusters.")
    st.markdown(
        "**K-Means (comparative baseline, per proposal RQ1)** — applied to the same (lat, lon) coordinates with K-Means++ initialisation. "
        "Optimal K is selected from a candidate range (2–6) by silhouette score (the elbow + silhouette method specified in the proposal). "
        "The two algorithms are reported side-by-side on the same three validity indices in the Detection tab, satisfying the proposal's "
        "commitment to comparative algorithmic evaluation."
    )
    st.markdown(
        "**Why DBSCAN is the primary method** — K-Means assumes spherical clusters of comparable size and *forces* K clusters even when no dense regions exist, "
        "which is operationally meaningless for congestion detection (empty airspace should not be reported as a hotspot). "
        "DBSCAN identifies arbitrarily-shaped dense regions, labels sparse aircraft as noise, and does not require K to be pre-specified."
    )
    st.markdown("**3D extension** — DBSCAN run on (lat, lon, altitude_scaled) reveals vertical stacking that 2D analysis collapses, addressing RQ3 directly.")

    st.markdown("### 3. Congestion Intensity formula")
    st.latex(r"CI_{raw} = \frac{N}{A} \times P")
    st.latex(r"CI_{weather} = \frac{N}{A} \times (P \times W)")
    st.markdown("""
- **N** — number of aircraft in the cluster
- **A** — cluster area (km²) computed from a convex hull of cluster member positions
- **P** — persistence: how many consecutive snapshots this cluster (or one within ~0.1° of it) has appeared in
- **W** — weather factor in [1.0, 1.5] derived from the airport's current weather stress
""")
    st.caption("Persistence distinguishes transient clusters from sustained congestion. Weather adjustment penalises clusters under poor weather where ATC capacity is degraded.")

    st.markdown("### 4. Weather stress score")
    st.markdown("Each METAR is reduced to a single stress value in [0, 1] by combining six normalised sub-scores:")
    st.markdown("""
1. Wind speed (higher is worse, capped at 35 kt)
2. Visibility (lower is worse)
3. Ceiling (lower is worse)
4. Flight category (VFR=0, MVFR=0.4, IFR=0.7, LIFR=1.0)
5. Pressure deviation from 1013 hPa
6. Significant weather tokens (TS, FZ, SN, etc.) detected in the raw METAR string
""")
    st.caption("Weights were chosen to reflect operational impact rather than physical magnitude. Sensitivity to weights is acknowledged as a limitation.")

    st.markdown("### 5. Cluster validity (internal indices)")
    st.markdown("""
- **Silhouette score** ∈ [-1, 1] — higher is better; measures separation between clusters relative to within-cluster cohesion.
- **Davies–Bouldin index** ∈ [0, ∞) — lower is better; ratio of within-cluster scatter to between-cluster separation.
- **Calinski–Harabasz index** ∈ [0, ∞) — higher is better; ratio of between-cluster to within-cluster dispersion.
""")
    st.caption("Reporting all three triangulates whether DBSCAN's output is structurally meaningful or just dense noise.")

    st.markdown("### 6. Statistical tests (RQ2)")
    st.markdown("""
- **One-way ANOVA** — tests whether mean hotspot count differs across wind categories (Low / Moderate / High). F-statistic and p-value reported.
- **Pearson correlation r** — linear relationship between continuous variables (e.g. wind speed and aircraft count). r ∈ [-1, 1], with p-value for significance.
- **Box plots** — show distributional differences between groups, not just means.
""")

    st.markdown("### 7. Machine learning (RQ4)")
    st.markdown("""
- **Random Forest regressor** — predicts hotspot count from 15 features (wind at 3 airports, average/max wind, visibility, ceiling, flight category, weather stress, QNH, hour, day-of-week, weekend flag, night flag, demand score).
- **XGBoost regressor** — gradient-boosted trees, typically slightly stronger than RF on tabular data (Grinsztajn et al., 2022).
- **Random Forest classifier** — predicts whether *any* hotspot will occur (binary). Reported with **accuracy, precision, recall, F1 and confusion matrix**, plus a **majority-class baseline** to confirm the model beats chance under class imbalance.
- **LSTM / GRU** (optional) — recurrent neural networks that learn from a sliding window of `lookback` previous snapshots and predict the next-window operational risk. Trained with Adam, MSE loss, EarlyStopping. Compared against a **persistence baseline** ("predict the last value seen") — this is the honest yardstick for sequence models on autocorrelated data; the LSTM must beat it to be claimed as a genuine contribution.
- **Operational risk** — a calibrated combination of classifier probability, weather stress and current CI context, not just the raw model output.
""")
    st.markdown(
        "**Train/test split — temporal, not random.** Because snapshots are minute-scale and highly autocorrelated, the last 20% of records (in time order) "
        "are held out as the test set. A random split would leak temporally adjacent rows from train into test and inflate metrics. "
        "Temporal splitting is the methodologically correct choice for time-series data and the resulting R² values are conservative."
    )
    st.caption("R², RMSE, MAE reported for regressors; accuracy, precision, recall, F1 + confusion matrix + majority-class baseline reported for the classifier; LSTM/GRU compared against a persistence baseline to demonstrate added value beyond temporal inertia.")

    st.markdown("### 8. Decision support outputs")
    st.markdown("""
- **24-hour forecast** — model run for each hour of the next day at the selected airport, producing a risk timeline.
- **Alternative airport ranking** — relative risk across the five UK airports under the same weather, accounting for capacity factors.
- **Fuel and CO₂ impact** — translates expected holding time into kilograms of fuel, euros of cost and kilograms of CO₂ using published industry estimates (80 kg/min holding burn, €0.85/kg, 3.16 kg CO₂/kg fuel).
""")

    st.markdown("### 9. Honest limitations")
    st.markdown("""
- ADS-B coverage drops below ~3000 ft and over remote ocean — low-altitude congestion may be under-detected.
- Weather stress weights are heuristic, not learned from operational delay data.
- Statistical tests (ANOVA, Pearson) use snapshot-level records that are temporally autocorrelated, so effective sample size is smaller than n; effect sizes (r values) are emphasised over p-values for this reason.
- Five UK airports only — wider EU/global generalisation is future work.
- Auto-refresh runs only while the dashboard tab is open; a dedicated background collector would build a richer historical record.
- The LSTM/GRU extension is reported as an experimental component: it is compared against a persistence baseline and only claimed as adding value when it measurably beats that baseline.
""")

    st.caption("Methods reference compiled for LJMU 7136COMP MSc dissertation, supervisor: Dr Mehak Memon.")

if auto_refresh:
    if AUTOREFRESH_AVAILABLE:
        st_autorefresh(interval=60000, key="auto_refresh_counter")
    else:
        st.warning("Auto-refresh requires: python -m pip install streamlit-autorefresh")
