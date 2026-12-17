"""
Phase A analysis v2 for the MSc dissertation (7136COMP, A. Alkirzam).

WHY v2: your history store holds AGGREGATE per-snapshot statistics, not raw
aircraft positions. The eps sweep and the K-Means/DBSCAN comparison need the
individual lat/lon points, so they cannot be computed from history alone.
v2 therefore:

  PART 0  Schema audit ACROSS ALL FILES (not just the first record), showing
          which fields exist in the oldest vs newest files.        -> schema_audit.csv
  PART 3  Moving-block bootstrap CIs for ANOVA F and Pearson r,
          with avg_wind DERIVED from the per-airport wind fields.  -> bootstrap_cis.csv
  PART 4  Descriptive statistics for Chapter 5.1: collection period,
          coverage, gaps, wind-category counts, hourly profile.    -> descriptive_stats.csv
  PART 1/2 (eps sweep + K-Means comparison) run ONLY in --live mode, which
          captures fresh snapshots of raw positions from OpenSky.  -> eps_sweep.csv/.png,
                                                                      kmeans_vs_dbscan.csv

USAGE
  Step 1 - analyse the history you already have:
      py -3.10 phase_a_analysis_v2.py --history "data_congestion"

  Step 2 - capture raw positions for the clustering analyses (needs internet).
           OpenSky retired username/password auth on 18 March 2026; use OAuth2
           client credentials from your Account page > API client:
      py -3.10 phase_a_analysis_v2.py --live 45 --interval 60 ^
          --client-id YOUR_CLIENT_ID --client-secret YOUR_CLIENT_SECRET
      or, using the downloaded credentials file:
      py -3.10 phase_a_analysis_v2.py --live 45 --credentials credentials.json
      Without credentials the capture runs anonymously and will usually hit
      429/503 rate limits during busy hours. Captured positions are appended to
      phase_a_outputs/live_positions.jsonl and reused on later runs.

  Step 3 - if you already have raw positions in a file:
      py -3.10 phase_a_analysis_v2.py --positions "path\\to\\positions.jsonl"

Read-only with respect to your existing data.
"""

import argparse
import json
import os
import sys
import time
import traceback
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np
import pandas as pd

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAVE_MPL = True
except Exception:
    HAVE_MPL = False

from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from scipy import stats

# ---------------------------------------------------------------- config ----
CANDIDATES = {
    "timestamp":      ["timestamp", "time", "ts", "datetime", "last_update"],
    "n_hotspots":     ["n_hotspots", "hotspots", "active_hotspots", "num_hotspots", "n_clusters"],
    "total_aircraft": ["total_aircraft", "aircraft_airborne", "n_aircraft", "aircraft_count"],
    "avg_wind":       ["avg_wind", "average_wind", "mean_wind", "wind_avg"],
    "max_wind":       ["max_wind", "wind_max"],
    "risk":           ["current_operational_risk", "risk", "operational_risk", "risk_pct",
                       "congestion_risk", "risk_probability", "operational_risk_pct"],
    "silhouette":     ["silhouette", "silhouette_score"],
    "davies_bouldin": ["davies_bouldin", "db_index", "davies_bouldin_index"],
    "calinski_harabasz": ["calinski_harabasz", "ch_index", "calinski_harabasz_index"],
    "clusters":       ["clusters", "n_clusters"],
    "max_persistence": ["max_persistence"],
    "max_ci_weather": ["max_CI_weather"],
    "weather_stress": ["weather_stress", "avg_weather_stress", "mean_weather_stress",
                       "weather_stress_avg", "avg_weather"],
    "ci_weather":     ["ci_weather", "weather_adjusted_ci", "ci_w", "weather_ci",
                       "total_CI_weather", "CI_weather"],
    "ci_raw":         ["total_CI", "ci_raw", "CI_raw", "total_ci"],
    "congestion_ratio": ["congestion_ratio"],
    "hotspot_aircraft": ["hotspot_aircraft"],
    "max_cluster_size": ["max_cluster_size"],
    "mean_cluster_size": ["mean_cluster_size"],
}
WIND_SUFFIX = "_wind"          # per-airport wind fields, e.g. EGLL_wind
EPS_RANGE = np.round(np.arange(0.02, 0.1201, 0.01), 3)
MIN_SAMPLES = 3
MIN_AIRCRAFT_FOR_CLUSTERING = 30
KMEANS_K_RANGE = range(2, 7)
N_BOOTSTRAP = 2000
BLOCK_LEN = 30
RNG = np.random.default_rng(42)
UK_BBOX = (49.9, 58.7, -8.6, 1.8)   # lamin, lamax, lomin, lomax
TIME_SLICES = {
    "peak":     lambda h: 6 <= h <= 10 or 16 <= h <= 20,
    "off_peak": lambda h: 11 <= h <= 15 or 21 <= h <= 22,
    "night":    lambda h: h >= 23 or h <= 5,
}


# --------------------------------------------------------------- helpers ----
def resolve_files(path):
    import glob as _glob
    if os.path.isdir(path):
        return sorted(_glob.glob(os.path.join(path, "*.jsonl")))
    if any(c in path for c in "*?["):
        return sorted(_glob.glob(path))
    if os.path.isfile(path):
        return [path]
    return []


def load_history(path):
    files = resolve_files(path)
    if not files:
        sys.exit(f"No .jsonl files found for: {path}")
    recs, bad, per_file = [], 0, []
    for fp in files:
        n0 = len(recs)
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    r["__file"] = os.path.basename(fp)
                    recs.append(r)
                except json.JSONDecodeError:
                    bad += 1
        per_file.append((os.path.basename(fp), len(recs) - n0))
    print(f"[load] {len(recs)} records from {len(files)} files, {bad} malformed skipped")
    return recs, per_file


def pick(rec, cands):
    for k in cands:
        if k in rec and rec[k] is not None:
            return k
    return None


def parse_ts(v):
    if v is None:
        return None
    if isinstance(v, (int, float)):
        v = v / 1000.0 if v > 1e12 else v
        try:
            return datetime.fromtimestamp(v)
        except Exception:
            return None
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S.%f",
                "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(str(v)[:26], fmt)
        except Exception:
            continue
    try:
        return datetime.fromisoformat(str(v).replace("Z", "+00:00")).replace(tzinfo=None)
    except Exception:
        return None


def kmeans_labels(X, K, seed=42):
    """K-Means++ labels. Falls back to scipy if scikit-learn's KMeans hits the
    known threadpoolctl/Anaconda incompatibility ('NoneType' has no 'split')."""
    try:
        return KMeans(n_clusters=K, init="k-means++", n_init=10, random_state=seed).fit_predict(X)
    except Exception as e:
        try:
            from scipy.cluster.vq import kmeans2
            _, lab = kmeans2(np.ascontiguousarray(X, dtype=float), K,
                             minit="++", seed=seed, iter=25, missing="warn")
            return lab
        except Exception:
            raise e


def validity(X, labels):
    labels = np.asarray(labels)
    mask = labels != -1
    k = len(set(labels[mask]))
    noise = float((~mask).sum()) / len(labels)
    if k < 2 or mask.sum() <= k:
        return (np.nan, np.nan, np.nan, k, noise)
    Xm, lm = X[mask], labels[mask]
    try:
        return (silhouette_score(Xm, lm), davies_bouldin_score(Xm, lm),
                calinski_harabasz_score(Xm, lm), k, noise)
    except Exception:
        return (np.nan, np.nan, np.nan, k, noise)


# ---------------------------------------------------------------- PART 0 ----
def part0_schema_audit(recs, outdir, summary):
    print("\n===== PART 0: schema audit across all files =====")
    key_files = defaultdict(set)
    key_count = Counter()
    for r in recs:
        for k in r:
            if k == "__file":
                continue
            key_count[k] += 1
            key_files[k].add(r["__file"])
    files_sorted = sorted({r["__file"] for r in recs})
    oldest, newest = files_sorted[0], files_sorted[-1]

    rows = []
    for k in sorted(key_count):
        rows.append(dict(field=k, records_present=key_count[k],
                         pct_of_records=round(100 * key_count[k] / len(recs), 1),
                         in_oldest_file=oldest in key_files[k],
                         in_newest_file=newest in key_files[k],
                         n_files=len(key_files[k])))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(outdir, "schema_audit.csv"), index=False)
    print(df.to_string(index=False))

    # resolve fields by scanning ALL records: a key counts as resolved if it
    # appears anywhere with a non-null value (a single record may have nulls)
    nonnull = Counter()
    for r in recs:
        for k, v in r.items():
            if v is not None and k != "__file":
                nonnull[k] += 1
    richest = max(recs, key=lambda r: len(r))
    resolved = {}
    for f, cands in CANDIDATES.items():
        hit = next((k for k in cands if nonnull.get(k, 0) > 0), None)
        resolved[f] = hit
    wind_fields = sorted([k for k in key_count if k.endswith(WIND_SUFFIX)])
    print(f"\n[probe] richest record has {len(richest)-1} keys (file {richest['__file']})")
    print(f"[probe] resolved: { {k:v for k,v in resolved.items() if v} }")
    print(f"[probe] per-airport wind fields: {wind_fields}")
    if not resolved["avg_wind"] and wind_fields:
        print(f"[probe] avg_wind will be DERIVED as the mean of {wind_fields}")

    summary.append(
        "PART 0 - SCHEMA AUDIT\n"
        f"records: {len(recs)}; files: {len(files_sorted)} ({oldest} .. {newest})\n"
        f"fields present in ALL records: {[k for k in key_count if key_count[k]==len(recs)]}\n"
        f"fields present in SOME records only: "
        f"{[(k, key_count[k]) for k in key_count if key_count[k]<len(recs)]}\n"
        f"per-airport wind fields: {wind_fields}\n"
        f"resolved: { {k:v for k,v in resolved.items() if v} }\n")
    return resolved, wind_fields


# ------------------------------------------------------- dataframe build ----
def build_frame(recs, resolved, wind_fields):
    def col(field):
        k = resolved.get(field)
        return pd.to_numeric(pd.Series([r.get(k) for r in recs]), errors="coerce") if k else pd.Series([np.nan]*len(recs))

    df = pd.DataFrame({f: col(f) for f in
                       ["n_hotspots", "total_aircraft", "avg_wind", "max_wind", "risk",
                        "weather_stress", "ci_weather", "ci_raw", "congestion_ratio",
                        "hotspot_aircraft", "max_cluster_size", "mean_cluster_size",
                        "silhouette", "davies_bouldin", "calinski_harabasz",
                        "clusters", "max_persistence", "max_ci_weather"]})
    # derive avg_wind / max_wind from per-airport fields when absent
    if wind_fields:
        W = pd.DataFrame({w: pd.to_numeric(pd.Series([r.get(w) for r in recs]), errors="coerce")
                          for w in wind_fields})
        if df["avg_wind"].notna().sum() == 0:
            df["avg_wind"] = W.mean(axis=1)
            df["_avg_wind_derived"] = True
        if df["max_wind"].notna().sum() == 0:
            df["max_wind"] = W.max(axis=1)
        for w in wind_fields:
            df[w] = W[w]
    ts = resolved.get("timestamp")
    dts = [parse_ts(r.get(ts)) for r in recs] if ts else [None]*len(recs)
    df["dt"] = pd.to_datetime(pd.Series(dts))
    df["hour"] = df["dt"].dt.hour
    df["date"] = df["dt"].dt.date
    df["file"] = [r.get("__file") for r in recs]
    return df


# ---------------------------------------------------------------- PART 4 ----
def part4_descriptives(df, per_file, outdir, summary):
    print("\n===== PART 4: descriptive statistics (Chapter 5.1) =====")
    valid = df.dropna(subset=["dt"])
    span = f"{valid['dt'].min():%Y-%m-%d %H:%M} .. {valid['dt'].max():%Y-%m-%d %H:%M}" if len(valid) else "n/a"
    days = sorted(valid["date"].unique()) if len(valid) else []
    gaps = []
    for a, b in zip(days, days[1:]):
        d = (b - a).days
        if d > 1:
            gaps.append(f"{a} -> {b} ({d-1} days missing)")

    wind_cat = pd.cut(df["avg_wind"], bins=[-np.inf, 5, 15, np.inf],
                      labels=["Low (<5 kt)", "Moderate (5-15 kt)", "High (>15 kt)"])
    wc = Counter(wind_cat.dropna())

    desc_cols = [c for c in ["n_hotspots", "total_aircraft", "avg_wind", "max_wind",
                             "ci_raw", "ci_weather", "risk", "weather_stress",
                             "congestion_ratio", "hotspot_aircraft", "max_cluster_size"]
                 if df[c].notna().sum() > 0]
    desc = df[desc_cols].describe().T.round(3)
    desc.to_csv(os.path.join(outdir, "descriptive_stats.csv"))

    hourly = df.groupby("hour").agg(
        snapshots=("n_hotspots", "size"),
        mean_aircraft=("total_aircraft", "mean"),
        mean_hotspots=("n_hotspots", "mean"),
        mean_wind=("avg_wind", "mean")).round(2)
    hourly.to_csv(os.path.join(outdir, "hourly_profile.csv"))

    print(f"[desc] period: {span}")
    print(f"[desc] days with data: {len(days)}; unique hours covered: {df['hour'].nunique()}")
    print(f"[desc] wind categories: {dict(wc)}")
    print(desc.to_string())

    summary.append(
        "PART 4 - DESCRIPTIVE STATISTICS\n"
        f"collection period: {span}\n"
        f"snapshots: {len(df)}; days with data: {len(days)}; unique hours: {df['hour'].nunique()}\n"
        f"collection gaps: {gaps if gaps else 'none'}\n"
        f"records per file: {per_file}\n"
        f"wind categories: {dict(wc)}\n"
        f"avg_wind derived from per-airport fields: {'_avg_wind_derived' in df.columns}\n\n"
        + desc.to_string() + "\n\nHOURLY PROFILE\n" + hourly.to_string() + "\n")


# ---------------------------------------------------------------- PART 5 ----
def part5_validity_history(df, outdir, summary):
    """Cluster validity indices were recorded per snapshot, so they can be
    summarised across the whole collection period rather than one instant."""
    print("\n===== PART 5: cluster validity across the collection period =====")
    cols = [c for c in ["silhouette", "davies_bouldin", "calinski_harabasz",
                        "clusters", "max_persistence", "max_ci_weather"]
            if c in df.columns and df[c].notna().sum() > 0]
    if not cols:
        raise RuntimeError("no validity fields found in history")
    sub = df[cols + ["hour"]].copy()
    desc = sub[cols].describe(percentiles=[.05, .25, .5, .75, .95]).T.round(4)
    print(desc.to_string())
    desc.to_csv(os.path.join(outdir, "validity_history.csv"))

    # only snapshots where clustering actually produced >=2 clusters are meaningful
    act = None
    if "clusters" in sub.columns:
        act = sub[sub["clusters"].fillna(0) >= 2]
        denom = int(sub["silhouette"].notna().sum()) if "silhouette" in sub.columns else len(sub)
        print(f"[valid] snapshots with >=2 clusters: {len(act)} of {denom}")
        if len(act) > 0:
            desc_act = act[cols].describe(percentiles=[.05, .5, .95]).T.round(4)
            desc_act.to_csv(os.path.join(outdir, "validity_history_active.csv"))
    by_hour = sub.groupby("hour")[cols].mean().round(3)
    by_hour.to_csv(os.path.join(outdir, "validity_by_hour.csv"))

    summary.append("PART 5 - CLUSTER VALIDITY ACROSS COLLECTION PERIOD\n"
                   + desc.to_string()
                   + (f"\nsnapshots with >=2 clusters: {len(act)}\n" if act is not None else "\n")
                   + "\nMEAN VALIDITY BY HOUR\n" + by_hour.to_string() + "\n")


# ---------------------------------------------------------------- PART 3 ----
def part3_bootstrap(df, outdir, summary):
    print("\n===== PART 3: moving-block bootstrap CIs =====")
    d = df.dropna(subset=["n_hotspots", "avg_wind", "total_aircraft"]).reset_index(drop=True)
    n = len(d)
    if n < 200:
        raise RuntimeError(f"only {n} usable records")
    print(f"[boot] n={n}, block={BLOCK_LEN}, resamples={N_BOOTSTRAP}")

    def wcat(x):
        return pd.cut(x["avg_wind"], bins=[-np.inf, 5, 15, np.inf],
                      labels=["Low", "Moderate", "High"])

    def anova_F(x):
        c = wcat(x)
        g = [x.loc[c == k, "n_hotspots"].values for k in ["Low", "Moderate", "High"]
             if (c == k).sum() >= 2]
        return stats.f_oneway(*g).statistic if len(g) >= 2 else np.nan

    def pear(x, a, b):
        s = x[[a, b]].dropna()
        if len(s) < 10 or s[a].std() == 0 or s[b].std() == 0:
            return np.nan
        return stats.pearsonr(s[a], s[b]).statistic

    pairs = [("avg_wind", "total_aircraft"), ("avg_wind", "n_hotspots")]
    for a, b in [("weather_stress", "risk"), ("ci_weather", "risk"),
                 ("ci_raw", "n_hotspots"), ("avg_wind", "ci_raw"),
                 ("total_aircraft", "n_hotspots")]:
        if d[a].notna().sum() > 100 and d[b].notna().sum() > 100:
            pairs.append((a, b))

    point = {"anova_F(wind_cat -> n_hotspots)": anova_F(d)}
    for a, b in pairs:
        point[f"r({a},{b})"] = pear(d, a, b)

    # group means for the ANOVA table
    c = wcat(d)
    grp = d.groupby(c, observed=True)["n_hotspots"].agg(["count", "mean", "std"]).round(3)
    F_full = anova_F(d)
    p_full = kw_H = kw_p = np.nan
    g = [d.loc[c == k, "n_hotspots"].values for k in ["Low", "Moderate", "High"] if (c == k).sum() >= 2]
    if len(g) >= 2:
        p_full = stats.f_oneway(*g).pvalue
        # non-parametric robustness check: n_hotspots is zero-inflated and
        # right-skewed, so ANOVA's normality assumption is questionable
        kw = stats.kruskal(*g)
        kw_H, kw_p = kw.statistic, kw.pvalue
    zero_frac = float((d["n_hotspots"] == 0).mean())
    skew = float(stats.skew(d["n_hotspots"].dropna()))
    print(f"[boot] zero-hotspot snapshots: {zero_frac:.1%}; skewness={skew:.2f}")
    print(f"[boot] Kruskal-Wallis H={kw_H:.3f}, p={kw_p:.3e} (robustness check)")

    nb = n // BLOCK_LEN
    boot = {k: [] for k in point}
    for _ in range(N_BOOTSTRAP):
        starts = RNG.integers(0, n - BLOCK_LEN + 1, size=nb)
        idx = np.concatenate([np.arange(s, s + BLOCK_LEN) for s in starts])
        s = d.iloc[idx].reset_index(drop=True)
        boot["anova_F(wind_cat -> n_hotspots)"].append(anova_F(s))
        for a, b in pairs:
            boot[f"r({a},{b})"].append(pear(s, a, b))

    rows = []
    for k, v in boot.items():
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]
        lo, hi = (np.percentile(v, [2.5, 97.5]) if len(v) else (np.nan, np.nan))
        rows.append(dict(statistic=k, point_estimate=round(point[k], 4),
                         ci95_low=round(lo, 4), ci95_high=round(hi, 4), n_resamples=len(v)))
        print(f"[boot] {k}: {point[k]:.4f}  95% CI [{lo:.4f}, {hi:.4f}]")
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(outdir, "bootstrap_cis.csv"), index=False)

    summary.append(
        f"PART 3 - MOVING-BLOCK BOOTSTRAP (block={BLOCK_LEN} snapshots, {N_BOOTSTRAP} resamples, n={n})\n"
        f"ANOVA on full sample: F={F_full:.3f}, p={p_full:.3e}\n"
        f"Kruskal-Wallis robustness check: H={kw_H:.3f}, p={kw_p:.3e}\n"
        f"zero-hotspot snapshots: {zero_frac:.1%}; skewness of n_hotspots: {skew:.2f}\n"
        "group means (n_hotspots by wind category):\n" + grp.to_string() + "\n\n"
        + out.to_string(index=False) + "\n")


# ------------------------------------------------------- live capture ------
TOKEN_URL = ("https://auth.opensky-network.org/auth/realms/opensky-network/"
             "protocol/openid-connect/token")


class TokenManager:
    """OAuth2 client-credentials token with automatic refresh.
    Basic auth (username/password) was retired by OpenSky on 18 March 2026."""

    def __init__(self, client_id, client_secret):
        self.cid, self.secret = client_id, client_secret
        self._token, self._expires = None, 0

    def token(self):
        import urllib.request, urllib.parse
        if self._token and time.time() < self._expires - 60:
            return self._token
        data = urllib.parse.urlencode({
            "grant_type": "client_credentials",
            "client_id": self.cid,
            "client_secret": self.secret}).encode()
        req = urllib.request.Request(TOKEN_URL, data=data, method="POST")
        req.add_header("Content-Type", "application/x-www-form-urlencoded")
        with urllib.request.urlopen(req, timeout=30) as r:
            payload = json.loads(r.read().decode())
        self._token = payload["access_token"]
        self._expires = time.time() + int(payload.get("expires_in", 1800))
        print(f"[auth] OAuth2 token acquired, valid ~{int(payload.get('expires_in',1800))/60:.0f} min")
        return self._token


def capture_live(n_snapshots, interval, client_id, client_secret, outdir,
                 max_retries=4):
    """Capture raw aircraft positions from OpenSky for the clustering analyses."""
    import urllib.request, urllib.error
    url = ("https://opensky-network.org/api/states/all"
           f"?lamin={UK_BBOX[0]}&lamax={UK_BBOX[1]}&lomin={UK_BBOX[2]}&lomax={UK_BBOX[3]}")
    path = os.path.join(outdir, "live_positions.jsonl")

    tm = None
    if client_id and client_secret and "YOUR_" not in str(client_id).upper():
        try:
            tm = TokenManager(client_id, client_secret)
            tm.token()
        except Exception as e:
            print(f"[auth] token request FAILED ({e}) - falling back to anonymous")
            tm = None
    else:
        print("[auth] no valid client credentials supplied - using ANONYMOUS access "
              "(heavily rate-limited; expect 429/503 during busy hours)")

    print(f"\n===== LIVE CAPTURE: {n_snapshots} snapshots at {interval}s =====")
    print(f"[live] writing to {path}")
    got, consecutive_fail = 0, 0
    with open(path, "a", encoding="utf-8") as f:
        for i in range(n_snapshots):
            data = None
            for attempt in range(max_retries):
                try:
                    req = urllib.request.Request(url)
                    if tm:
                        req.add_header("Authorization", "Bearer " + tm.token())
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        data = json.loads(resp.read().decode())
                    break
                except urllib.error.HTTPError as e:
                    wait = min(60, 5 * (2 ** attempt))
                    if e.code in (429, 503):
                        print(f"[live] {i+1}/{n_snapshots} HTTP {e.code} "
                              f"- retry in {wait}s (attempt {attempt+1}/{max_retries})")
                        time.sleep(wait)
                    else:
                        print(f"[live] {i+1}/{n_snapshots} HTTP {e.code} - giving up on this snapshot")
                        break
                except Exception as e:
                    print(f"[live] {i+1}/{n_snapshots} error: {e}")
                    time.sleep(5)
            if data is None:
                consecutive_fail += 1
                if consecutive_fail >= 5:
                    print("[live] 5 consecutive failures - aborting capture. "
                          "Check credentials or try again later.")
                    break
                continue
            consecutive_fail = 0
            states = data.get("states") or []
            pts = [{"lat": s[6], "lon": s[5], "alt": s[7] if len(s) > 7 else None}
                   for s in states if s[5] is not None and s[6] is not None]
            rec = {"timestamp": datetime.now().isoformat(timespec="seconds"),
                   "n_aircraft": len(pts), "states": pts}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            got += 1
            print(f"[live] {i+1}/{n_snapshots}  {len(pts)} aircraft  {datetime.now():%H:%M:%S}")
            if i < n_snapshots - 1:
                time.sleep(interval)
    print(f"[live] captured {got} snapshots -> {path}")
    return path


def load_positions(path):
    recs = []
    for fp in resolve_files(path):
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        recs.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    out = []
    for r in recs:
        pts = r.get("states") or r.get("positions") or []
        arr = [(p.get("lat"), p.get("lon")) for p in pts
               if isinstance(p, dict) and p.get("lat") is not None and p.get("lon") is not None]
        if len(arr) >= MIN_AIRCRAFT_FOR_CLUSTERING:
            out.append((parse_ts(r.get("timestamp")), np.asarray(arr, float)))
    print(f"[pos] {len(out)} usable position snapshots loaded from {path}")
    return out


# ------------------------------------------------------------ PART 1 / 2 ----
def part1_eps_sweep(snaps, outdir, summary):
    print("\n===== PART 1: DBSCAN eps sensitivity sweep =====")
    rows = []
    for eps in EPS_RANGE:
        vals = [validity(X, DBSCAN(eps=eps, min_samples=MIN_SAMPLES).fit_predict(X))
                for _, X in snaps]
        v = np.asarray(vals, float)
        with np.errstate(all="ignore"):
            rows.append(dict(eps=eps,
                             silhouette_mean=np.nanmean(v[:, 0]), silhouette_std=np.nanstd(v[:, 0]),
                             davies_bouldin_mean=np.nanmean(v[:, 1]),
                             calinski_harabasz_mean=np.nanmean(v[:, 2]),
                             n_clusters_mean=np.nanmean(v[:, 3]),
                             noise_frac_mean=np.nanmean(v[:, 4]),
                             snapshots_valid=int(np.isfinite(v[:, 0]).sum())))
        print(f"[eps={eps:.2f}] sil={rows[-1]['silhouette_mean']:.3f} "
              f"DB={rows[-1]['davies_bouldin_mean']:.3f} "
              f"CH={rows[-1]['calinski_harabasz_mean']:.0f} "
              f"k={rows[-1]['n_clusters_mean']:.1f} noise={rows[-1]['noise_frac_mean']:.2f}")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(outdir, "eps_sweep.csv"), index=False)
    if HAVE_MPL:
        fig, ax = plt.subplots(2, 2, figsize=(11, 8))
        for a, (c, t) in zip(ax.ravel(), [("silhouette_mean", "Silhouette (higher better)"),
                                          ("davies_bouldin_mean", "Davies-Bouldin (lower better)"),
                                          ("calinski_harabasz_mean", "Calinski-Harabasz (higher better)"),
                                          ("n_clusters_mean", "Mean cluster count")]):
            a.plot(df["eps"], df[c], marker="o"); a.axvline(0.07, ls="--", lw=1)
            a.set_xlabel("eps (degrees)"); a.set_title(t); a.grid(alpha=.3)
        fig.suptitle(f"DBSCAN eps sensitivity ({len(snaps)} snapshots, min_samples={MIN_SAMPLES}; "
                     f"dashed = operating point 0.07)")
        fig.tight_layout(); fig.savefig(os.path.join(outdir, "eps_sweep.png"), dpi=200)
    at07 = df.loc[df.eps == 0.07].iloc[0]
    summary.append(f"PART 1 - EPS SWEEP ({len(snaps)} snapshots, min_samples={MIN_SAMPLES})\n"
                   + df.round(3).to_string(index=False)
                   + f"\n-> at eps=0.07: sil={at07.silhouette_mean:.3f}, "
                     f"DB={at07.davies_bouldin_mean:.3f}, CH={at07.calinski_harabasz_mean:.0f}, "
                     f"mean clusters={at07.n_clusters_mean:.1f}\n")


def part2_kmeans(snaps, outdir, summary):
    print("\n===== PART 2: K-Means vs DBSCAN by time slice =====")
    rows = []
    for name, fn in TIME_SLICES.items():
        sel = [(t, X) for t, X in snaps if t and fn(t.hour)]
        if not sel:
            print(f"[slice {name}] none captured - skipped"); continue
        db, km, ks = [], [], []
        for _, X in sel:
            db.append(validity(X, DBSCAN(eps=0.07, min_samples=MIN_SAMPLES).fit_predict(X)))
            best = None
            for K in KMEANS_K_RANGE:
                if len(X) <= K:
                    continue
                lab = kmeans_labels(X, K)
                try:
                    s = silhouette_score(X, lab)
                except Exception:
                    continue
                if best is None or s > best[0]:
                    best = (s, K, lab)
            if best:
                km.append(validity(X, best[2])); ks.append(best[1])
        for algo, vals in [("DBSCAN", db), ("KMeans", km)]:
            v = np.asarray(vals, float)
            if not len(v):
                continue
            with np.errstate(all="ignore"):
                rows.append(dict(time_slice=name, algorithm=algo, n_snapshots=len(v),
                                 silhouette=np.nanmean(v[:, 0]),
                                 davies_bouldin=np.nanmean(v[:, 1]),
                                 calinski_harabasz=np.nanmean(v[:, 2]),
                                 mean_clusters=np.nanmean(v[:, 3]),
                                 mean_K=np.mean(ks) if algo == "KMeans" and ks else np.nan))
        print(f"[slice {name}] {len(sel)} snapshots")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(outdir, "kmeans_vs_dbscan.csv"), index=False)
    summary.append("PART 2 - K-MEANS vs DBSCAN BY TIME SLICE\n"
                   + (df.round(3).to_string(index=False) if len(df) else "(no data)") + "\n")


# ------------------------------------------------------------------ main ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--history", default="data_congestion")
    ap.add_argument("--outdir", default="phase_a_outputs")
    ap.add_argument("--positions", default=None,
                    help="file/folder of raw position snapshots for Parts 1-2")
    ap.add_argument("--live", type=int, default=0,
                    help="capture N snapshots from OpenSky, then run Parts 1-2")
    ap.add_argument("--interval", type=int, default=60, help="seconds between live captures")
    ap.add_argument("--client-id", default=os.environ.get("OPENSKY_CLIENT_ID"),
                    help="OpenSky OAuth2 client_id (Account page > API client)")
    ap.add_argument("--client-secret", default=os.environ.get("OPENSKY_CLIENT_SECRET"),
                    help="OpenSky OAuth2 client_secret")
    ap.add_argument("--credentials", default=None,
                    help="path to credentials.json downloaded from OpenSky")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # credentials.json takes precedence if supplied
    if args.credentials and os.path.exists(args.credentials):
        try:
            with open(args.credentials, "r", encoding="utf-8") as f:
                creds = json.load(f)
            args.client_id = creds.get("clientId") or creds.get("client_id") or args.client_id
            args.client_secret = creds.get("clientSecret") or creds.get("client_secret") or args.client_secret
            print(f"[auth] credentials loaded from {args.credentials}")
        except Exception as e:
            print(f"[auth] could not read {args.credentials}: {e}")

    summary = [f"PHASE A ANALYSIS v2 - generated {datetime.now():%Y-%m-%d %H:%M}"]

    # history-based parts
    if os.path.exists(args.history) or resolve_files(args.history):
        recs, per_file = load_history(args.history)
        summary.append(f"history: {os.path.abspath(args.history)} ({len(recs)} records)\n")
        resolved, wind_fields = part0_schema_audit(recs, args.outdir, summary)
        df = build_frame(recs, resolved, wind_fields)
        for name, fn in [("Part 4", lambda: part4_descriptives(df, per_file, args.outdir, summary)),
                         ("Part 5", lambda: part5_validity_history(df, args.outdir, summary)),
                         ("Part 3", lambda: part3_bootstrap(df, args.outdir, summary))]:
            try:
                fn()
            except Exception as e:
                print(f"[error] {name} FAILED: {e}"); traceback.print_exc()
                summary.append(f"{name} FAILED: {e}\n")
    else:
        print(f"[warn] history not found at {args.history} - skipping Parts 0/3/4")

    # position-based parts
    pos_path = args.positions
    if args.live > 0:
        pos_path = capture_live(args.live, args.interval, args.client_id,
                                args.client_secret, args.outdir)
    if pos_path is None:
        default_pos = os.path.join(args.outdir, "live_positions.jsonl")
        if os.path.exists(default_pos):
            pos_path = default_pos
    if pos_path:
        try:
            snaps = load_positions(pos_path)
            if len(snaps) >= 5:
                part1_eps_sweep(snaps, args.outdir, summary)
                part2_kmeans(snaps, args.outdir, summary)
            else:
                msg = f"only {len(snaps)} usable position snapshots - need >=5 for Parts 1-2"
                print("[warn]", msg); summary.append("PARTS 1-2 SKIPPED: " + msg + "\n")
        except Exception as e:
            print(f"[error] Parts 1-2 FAILED: {e}"); traceback.print_exc()
            summary.append(f"PARTS 1-2 FAILED: {e}\n")
    else:
        msg = ("PARTS 1-2 NOT RUN: the history store holds aggregate statistics only, "
               "not raw aircraft positions. Run with --live 60 to capture positions.")
        print("\n[note]", msg); summary.append(msg + "\n")

    out = os.path.join(args.outdir, "phase_a_summary.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(summary))
    print(f"\n===== DONE =====\nSummary: {out}")


if __name__ == "__main__":
    main()
