"""
Phase A analysis for the MSc dissertation (7136COMP, A. Alkirzam).

Runs the three analyses promised in the interim report (Section 6.1) that feed
Chapter 5 of the dissertation:

  Part 1 - DBSCAN eps sensitivity sweep (0.02-0.12) on representative snapshots
           -> eps_sweep.csv, eps_sweep.png                       (Section 5.3)
  Part 2 - K-Means vs DBSCAN across time slices (peak / off-peak / night)
           -> kmeans_vs_dbscan.csv                               (Section 5.4)
  Part 3 - Moving-block bootstrap CIs for the ANOVA F statistic and the
           Pearson correlations -> bootstrap_cis.csv             (Section 5.7)

Everything is written to an output folder next to the history file, plus a
single human-readable summary: phase_a_summary.txt  <-- paste this file back
into the chat and Chapter 5 gets drafted around it.

USAGE (PowerShell, from your project folder):
    py -3.10 phase_a_analysis.py
    # or, if the history file lives elsewhere:
    py -3.10 phase_a_analysis.py --history "data_congestion\\history.jsonl"

The script is read-only with respect to your data: it never modifies
history.jsonl.

If Part 0 (schema probe) shows that your field names differ from the guesses
in CONFIG below, edit CONFIG and re-run. Each part runs independently and a
failure in one part does not stop the others.
"""

import argparse
import json
import math
import os
import sys
import traceback
from collections import Counter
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

# ----------------------------------------------------------------------------
# CONFIG - edit these if the schema probe (Part 0) shows different key names.
# Each entry is a list of candidate names tried in order.
# ----------------------------------------------------------------------------
CONFIG = {
    # per-snapshot scalar fields (the "flat JSONL fields written by save_snapshot()")
    "timestamp":      ["timestamp", "time", "ts", "datetime", "last_update"],
    "n_hotspots":     ["n_hotspots", "hotspots", "active_hotspots", "num_hotspots", "n_clusters"],
    "total_aircraft": ["total_aircraft", "aircraft_airborne", "n_aircraft", "aircraft_count", "aircraft"],
    "avg_wind":       ["avg_wind", "average_wind", "mean_wind", "wind_avg"],
    "risk":           ["risk", "operational_risk", "risk_pct", "congestion_risk", "risk_probability"],
    "weather_stress": ["weather_stress", "avg_weather_stress", "mean_weather", "weather"],
    "ci_weather":     ["ci_weather", "weather_adjusted_ci", "ci_w", "weather_ci"],
    "hour":           ["hour", "hour_of_day"],

    # per-snapshot aircraft position payload (for the clustering parts).
    # Tried shapes, in order:
    #   A) record[key] is a list of dicts each holding lat/lon
    #   B) record[lat_key] and record[lon_key] are parallel lists
    "aircraft_list":  ["states", "aircraft_states", "aircraft_list", "positions", "planes"],
    "aircraft_lat_field": ["lat", "latitude"],
    "aircraft_lon_field": ["lon", "long", "longitude", "lng"],
    "lat_array":      ["lats", "latitudes", "aircraft_lats"],
    "lon_array":      ["lons", "longitudes", "aircraft_lons"],
}

EPS_RANGE = np.round(np.arange(0.02, 0.1201, 0.01), 3)   # 0.02 .. 0.12
MIN_SAMPLES = 3                                          # match dashboard sidebar
N_SWEEP_SNAPSHOTS = 40                                   # representative snapshots for Part 1/2
MIN_AIRCRAFT_FOR_CLUSTERING = 30                         # skip near-empty snapshots
KMEANS_K_RANGE = range(2, 7)                             # K in [2,6] per proposal
N_BOOTSTRAP = 2000
BLOCK_LEN = 30                                           # 30 consecutive snapshots ~ 30 min blocks
RNG = np.random.default_rng(42)

TIME_SLICES = {                                          # UK local hours
    "peak":     lambda h: 6 <= h <= 10 or 16 <= h <= 20,
    "off_peak": lambda h: 11 <= h <= 15 or 21 <= h <= 22,
    "night":    lambda h: h >= 23 or h <= 5,
}

# ----------------------------------------------------------------------------
def pick(record, candidates):
    """Return the first candidate key present in record, else None."""
    for k in candidates:
        if isinstance(record, dict) and k in record and record[k] is not None:
            return k
    return None


def resolve_history_files(path):
    """Accepts a single .jsonl file, a directory containing .jsonl files,
    or a glob pattern (e.g. data_congestion\\congestion_*.jsonl).
    Returns a sorted list of file paths."""
    import glob as _glob
    if os.path.isdir(path):
        files = sorted(_glob.glob(os.path.join(path, "*.jsonl")))
    elif any(ch in path for ch in "*?["):
        files = sorted(_glob.glob(path))
    elif os.path.isfile(path):
        files = [path]
    else:
        # last resort: try common names inside a data_congestion sibling
        guesses = [path,
                   os.path.join("data_congestion", "history.jsonl"),
                   os.path.join("data_congestion", "*.jsonl"),
                   "*.jsonl"]
        files = []
        for g in guesses:
            files = sorted(_glob.glob(g))
            if files:
                break
    return files


def load_history(path):
    files = resolve_history_files(path)
    if not files:
        sys.exit(f"No .jsonl files found for: {path}\n"
                 f"Pass --history with a file, a folder, or a pattern, e.g.\n"
                 f'  py -3.10 phase_a_analysis.py --history "data_congestion"\n'
                 f'  py -3.10 phase_a_analysis.py --history "data_congestion\\congestion_*.jsonl"')
    records, bad = [], 0
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            n0 = len(records)
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    bad += 1
            print(f"[load] {os.path.basename(fp)}: {len(records)-n0} records")
    print(f"[load] TOTAL {len(records)} records from {len(files)} file(s), {bad} malformed lines skipped")
    return records


def parse_timestamp(v):
    if v is None:
        return None
    if isinstance(v, (int, float)):
        # epoch seconds or ms
        if v > 1e12:
            v = v / 1000.0
        try:
            return datetime.fromtimestamp(v)
        except Exception:
            return None
    if isinstance(v, str):
        for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S",
                    "%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S",
                    "%Y-%m-%d %H:%M", "%d/%m/%Y %H:%M:%S", "%H:%M:%S"):
            try:
                return datetime.strptime(v[:26], fmt)
            except Exception:
                continue
        try:
            return datetime.fromisoformat(v.replace("Z", "+00:00")).replace(tzinfo=None)
        except Exception:
            return None
    return None


def extract_positions(record):
    """Return an (n,2) array of [lat, lon] for the snapshot, or None."""
    # Shape A: list of dicts
    lk = pick(record, CONFIG["aircraft_list"])
    if lk and isinstance(record[lk], list) and record[lk]:
        first = record[lk][0]
        if isinstance(first, dict):
            latf = pick(first, CONFIG["aircraft_lat_field"])
            lonf = pick(first, CONFIG["aircraft_lon_field"])
            if latf and lonf:
                pts = [(a.get(latf), a.get(lonf)) for a in record[lk]
                       if isinstance(a, dict) and a.get(latf) is not None and a.get(lonf) is not None]
                if len(pts) >= 2:
                    return np.asarray(pts, dtype=float)
        elif isinstance(first, (list, tuple)) and len(first) >= 2:
            # list of [lat, lon, ...] rows (OpenSky raw order is different; assume lat, lon first two numerics)
            pts = [(r[0], r[1]) for r in record[lk] if r[0] is not None and r[1] is not None]
            if len(pts) >= 2:
                return np.asarray(pts, dtype=float)
    # Shape B: parallel arrays
    lak, lok = pick(record, CONFIG["lat_array"]), pick(record, CONFIG["lon_array"])
    if lak and lok:
        la, lo = record[lak], record[lok]
        if isinstance(la, list) and isinstance(lo, list) and len(la) == len(lo) and len(la) >= 2:
            pts = [(a, b) for a, b in zip(la, lo) if a is not None and b is not None]
            return np.asarray(pts, dtype=float)
    return None


def validity(X, labels):
    """Return (silhouette, davies_bouldin, calinski_harabasz, n_clusters, noise_frac).
    Noise (-1) is excluded from index computation, per standard practice."""
    labels = np.asarray(labels)
    mask = labels != -1
    n_clusters = len(set(labels[mask]))
    noise_frac = float((~mask).sum()) / len(labels)
    if n_clusters < 2 or mask.sum() <= n_clusters:
        return (np.nan, np.nan, np.nan, n_clusters, noise_frac)
    Xm, lm = X[mask], labels[mask]
    try:
        return (silhouette_score(Xm, lm),
                davies_bouldin_score(Xm, lm),
                calinski_harabasz_score(Xm, lm),
                n_clusters, noise_frac)
    except Exception:
        return (np.nan, np.nan, np.nan, n_clusters, noise_frac)


# ----------------------------------------------------------------------------
def part0_schema_probe(records, out):
    print("\n===== PART 0: schema probe =====")
    r = records[0]
    keys = sorted(r.keys()) if isinstance(r, dict) else []
    print(f"[probe] first record has {len(keys)} keys:")
    for k in keys:
        v = r[k]
        desc = type(v).__name__
        if isinstance(v, list):
            desc += f"[{len(v)}]"
            if v and isinstance(v[0], dict):
                desc += " of dict{" + ",".join(sorted(v[0].keys())[:8]) + "}"
        print(f"    {k}: {desc}")
    resolved = {}
    for field in ["timestamp", "n_hotspots", "total_aircraft", "avg_wind",
                  "risk", "weather_stress", "ci_weather", "hour"]:
        resolved[field] = pick(r, CONFIG[field])
    print("[probe] resolved scalar fields:", resolved)
    pos = extract_positions(r)
    print(f"[probe] aircraft positions extracted: "
          f"{'YES, ' + str(len(pos)) + ' points' if pos is not None else 'NO - edit CONFIG aircraft keys'}")
    out.append(("schema", resolved, pos is not None))
    return resolved


def part1_eps_sweep(records, outdir, summary):
    print("\n===== PART 1: DBSCAN eps sensitivity sweep =====")
    # choose representative snapshots evenly across the dataset with enough aircraft
    idx_with_pos = []
    step = max(1, len(records) // 400)
    for i in range(0, len(records), step):
        pos = extract_positions(records[i])
        if pos is not None and len(pos) >= MIN_AIRCRAFT_FOR_CLUSTERING:
            idx_with_pos.append(i)
    if not idx_with_pos:
        raise RuntimeError("No snapshots with extractable aircraft positions - edit CONFIG.")
    chosen = list(np.linspace(0, len(idx_with_pos) - 1, min(N_SWEEP_SNAPSHOTS, len(idx_with_pos))).astype(int))
    chosen = [idx_with_pos[c] for c in chosen]
    print(f"[eps] sweeping {len(EPS_RANGE)} eps values over {len(chosen)} snapshots")

    rows = []
    for eps in EPS_RANGE:
        vals = []
        for i in chosen:
            X = extract_positions(records[i])
            labels = DBSCAN(eps=eps, min_samples=MIN_SAMPLES).fit_predict(X)
            vals.append(validity(X, labels))
        vals = np.array(vals, dtype=float)
        with np.errstate(all="ignore"):
            row = dict(
                eps=eps,
                silhouette_mean=np.nanmean(vals[:, 0]), silhouette_std=np.nanstd(vals[:, 0]),
                davies_bouldin_mean=np.nanmean(vals[:, 1]), davies_bouldin_std=np.nanstd(vals[:, 1]),
                calinski_harabasz_mean=np.nanmean(vals[:, 2]), calinski_harabasz_std=np.nanstd(vals[:, 2]),
                n_clusters_mean=np.nanmean(vals[:, 3]), noise_frac_mean=np.nanmean(vals[:, 4]),
                snapshots_valid=int(np.isfinite(vals[:, 0]).sum()),
            )
        rows.append(row)
        print(f"[eps={eps:.2f}] sil={row['silhouette_mean']:.3f} DB={row['davies_bouldin_mean']:.3f} "
              f"CH={row['calinski_harabasz_mean']:.0f} k={row['n_clusters_mean']:.1f} "
              f"noise={row['noise_frac_mean']:.2f}")
    df = pd.DataFrame(rows)
    csv = os.path.join(outdir, "eps_sweep.csv")
    df.to_csv(csv, index=False)
    print(f"[eps] written {csv}")

    if HAVE_MPL:
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        specs = [("silhouette_mean", "Silhouette (higher better)"),
                 ("davies_bouldin_mean", "Davies-Bouldin (lower better)"),
                 ("calinski_harabasz_mean", "Calinski-Harabasz (higher better)"),
                 ("n_clusters_mean", "Mean cluster count")]
        for ax, (col, title) in zip(axes.ravel(), specs):
            ax.plot(df["eps"], df[col], marker="o")
            ax.axvline(0.07, linestyle="--", linewidth=1)
            ax.set_xlabel("eps (degrees)"); ax.set_title(title); ax.grid(alpha=0.3)
        fig.suptitle("DBSCAN eps sensitivity (mean over representative snapshots; dashed = operating point 0.07)")
        fig.tight_layout()
        png = os.path.join(outdir, "eps_sweep.png")
        fig.savefig(png, dpi=200)
        print(f"[eps] written {png}")

    best_sil = df.loc[df["silhouette_mean"].idxmax()]
    summary.append(
        "PART 1 - EPS SENSITIVITY SWEEP (mean over {} snapshots, min_samples={})\n".format(len(chosen), MIN_SAMPLES)
        + df.round(3).to_string(index=False)
        + f"\n-> Best mean silhouette at eps={best_sil['eps']:.2f} "
          f"(sil={best_sil['silhouette_mean']:.3f}); operating point 0.07 gives "
          f"sil={df.loc[df.eps == 0.07, 'silhouette_mean'].iloc[0]:.3f}, "
          f"DB={df.loc[df.eps == 0.07, 'davies_bouldin_mean'].iloc[0]:.3f}, "
          f"CH={df.loc[df.eps == 0.07, 'calinski_harabasz_mean'].iloc[0]:.0f}.\n")
    return chosen


def part2_kmeans_vs_dbscan(records, chosen, resolved, outdir, summary):
    print("\n===== PART 2: K-Means vs DBSCAN across time slices =====")
    tkey = resolved.get("timestamp")
    hkey = resolved.get("hour")

    def hour_of(rec):
        if hkey and rec.get(hkey) is not None:
            try:
                return int(rec[hkey])
            except Exception:
                pass
        if tkey:
            dt = parse_timestamp(rec.get(tkey))
            if dt:
                return dt.hour
        return None

    rows = []
    for slice_name, fn in TIME_SLICES.items():
        idxs = [i for i in chosen if (h := hour_of(records[i])) is not None and fn(h)]
        if not idxs:
            # widen: scan the whole dataset for this slice
            idxs = []
            step = max(1, len(records) // 600)
            for i in range(0, len(records), step):
                h = hour_of(records[i])
                if h is None or not fn(h):
                    continue
                pos = extract_positions(records[i])
                if pos is not None and len(pos) >= MIN_AIRCRAFT_FOR_CLUSTERING:
                    idxs.append(i)
                if len(idxs) >= 15:
                    break
        if not idxs:
            print(f"[slice {slice_name}] no usable snapshots - skipped")
            continue
        db_vals, km_vals, km_ks = [], [], []
        for i in idxs:
            X = extract_positions(records[i])
            db_vals.append(validity(X, DBSCAN(eps=0.07, min_samples=MIN_SAMPLES).fit_predict(X)))
            best = None
            for K in KMEANS_K_RANGE:
                if len(X) <= K:
                    continue
                lab = KMeans(n_clusters=K, init="k-means++", n_init=10, random_state=42).fit_predict(X)
                try:
                    s = silhouette_score(X, lab)
                except Exception:
                    continue
                if best is None or s > best[0]:
                    best = (s, K, lab)
            if best:
                km_vals.append(validity(X, best[2]))
                km_ks.append(best[1])
        for algo, vals in [("DBSCAN", db_vals), ("KMeans", km_vals)]:
            v = np.array(vals, dtype=float)
            if len(v) == 0:
                continue
            with np.errstate(all="ignore"):
                rows.append(dict(
                    time_slice=slice_name, algorithm=algo, n_snapshots=len(v),
                    silhouette=np.nanmean(v[:, 0]), davies_bouldin=np.nanmean(v[:, 1]),
                    calinski_harabasz=np.nanmean(v[:, 2]), mean_clusters=np.nanmean(v[:, 3]),
                    mean_K=(np.mean(km_ks) if algo == "KMeans" and km_ks else np.nan),
                ))
        print(f"[slice {slice_name}] {len(idxs)} snapshots compared")
    df = pd.DataFrame(rows)
    csv = os.path.join(outdir, "kmeans_vs_dbscan.csv")
    df.to_csv(csv, index=False)
    print(f"[cmp] written {csv}")
    summary.append("PART 2 - K-MEANS vs DBSCAN BY TIME SLICE (eps=0.07 vs silhouette-selected K)\n"
                   + (df.round(3).to_string(index=False) if len(df) else "(no rows - check timestamps)") + "\n")


def part3_bootstrap(records, resolved, outdir, summary):
    print("\n===== PART 3: moving-block bootstrap CIs =====")
    need = ["n_hotspots", "avg_wind", "total_aircraft"]
    missing = [f for f in need if not resolved.get(f)]
    if missing:
        raise RuntimeError(f"Missing scalar fields {missing} - edit CONFIG and re-run.")

    def series(field):
        k = resolved.get(field)
        if not k:
            return None
        v = pd.to_numeric(pd.Series([r.get(k) for r in records]), errors="coerce")
        return v

    df = pd.DataFrame({f: series(f) for f in
                       ["n_hotspots", "avg_wind", "total_aircraft", "risk", "weather_stress", "ci_weather"]})
    df = df.dropna(subset=["n_hotspots", "avg_wind", "total_aircraft"]).reset_index(drop=True)
    n = len(df)
    print(f"[boot] {n} usable records; block length {BLOCK_LEN}; {N_BOOTSTRAP} resamples")
    if n < 10 * BLOCK_LEN:
        print("[boot] WARNING: few blocks - intervals will be wide")

    wind_cat = pd.cut(df["avg_wind"], bins=[-np.inf, 5, 15, np.inf], labels=["Low", "Moderate", "High"])
    counts = Counter(wind_cat.dropna())
    print(f"[boot] wind categories: {dict(counts)}")

    def anova_F(d, cat):
        groups = [d.loc[cat == g, "n_hotspots"].values for g in ["Low", "Moderate", "High"]
                  if (cat == g).sum() >= 2]
        if len(groups) < 2:
            return np.nan
        return stats.f_oneway(*groups).statistic

    pairs = [("avg_wind", "total_aircraft"), ("avg_wind", "n_hotspots")]
    if df["weather_stress"].notna().sum() > 100 and df["risk"].notna().sum() > 100:
        pairs.append(("weather_stress", "risk"))
    if df["ci_weather"].notna().sum() > 100 and df["risk"].notna().sum() > 100:
        pairs.append(("ci_weather", "risk"))

    def pearson(d, a, b):
        s = d[[a, b]].dropna()
        if len(s) < 10 or s[a].std() == 0 or s[b].std() == 0:
            return np.nan
        return stats.pearsonr(s[a], s[b]).statistic

    point = {"anova_F": anova_F(df, wind_cat)}
    for a, b in pairs:
        point[f"r({a},{b})"] = pearson(df, a, b)

    n_blocks = n // BLOCK_LEN
    starts_max = n - BLOCK_LEN
    boot = {k: [] for k in point}
    for _ in range(N_BOOTSTRAP):
        starts = RNG.integers(0, starts_max + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + BLOCK_LEN) for s in starts])
        d = df.iloc[idx].reset_index(drop=True)
        wc = pd.cut(d["avg_wind"], bins=[-np.inf, 5, 15, np.inf], labels=["Low", "Moderate", "High"])
        boot["anova_F"].append(anova_F(d, wc))
        for a, b in pairs:
            boot[f"r({a},{b})"].append(pearson(d, a, b))

    rows = []
    for k, v in boot.items():
        v = np.array(v, dtype=float)
        v = v[np.isfinite(v)]
        lo, hi = (np.percentile(v, [2.5, 97.5]) if len(v) else (np.nan, np.nan))
        rows.append(dict(statistic=k, point_estimate=point[k], ci95_low=lo, ci95_high=hi,
                         n_valid_resamples=len(v)))
        print(f"[boot] {k}: {point[k]:.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
    out = pd.DataFrame(rows)
    csv = os.path.join(outdir, "bootstrap_cis.csv")
    out.to_csv(csv, index=False)
    print(f"[boot] written {csv}")
    summary.append(
        f"PART 3 - MOVING-BLOCK BOOTSTRAP (block={BLOCK_LEN} snapshots, {N_BOOTSTRAP} resamples, n={n})\n"
        f"wind category counts: {dict(counts)}\n"
        + out.round(3).to_string(index=False) + "\n")


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--history", default=os.path.join("data_congestion", "history.jsonl"))
    ap.add_argument("--outdir", default="phase_a_outputs")
    args = ap.parse_args()

    if not os.path.exists(args.history):
        sys.exit(f"History file not found: {args.history}\n"
                 f"Run from your project folder or pass --history <path>.")
    os.makedirs(args.outdir, exist_ok=True)

    records = load_history(args.history)
    if not records:
        sys.exit("No records loaded.")

    summary = [f"PHASE A ANALYSIS SUMMARY - generated {datetime.now():%Y-%m-%d %H:%M}",
               f"history: {os.path.abspath(args.history)}  ({len(records)} records)\n"]
    probe_out = []
    resolved = part0_schema_probe(records, probe_out)

    chosen = []
    for name, fn, needs_chosen in [("Part 1", part1_eps_sweep, False),
                                   ("Part 2", part2_kmeans_vs_dbscan, True),
                                   ("Part 3", part3_bootstrap, False)]:
        try:
            if name == "Part 1":
                chosen = fn(records, args.outdir, summary)
            elif name == "Part 2":
                fn(records, chosen, resolved, args.outdir, summary)
            else:
                fn(records, resolved, args.outdir, summary)
        except Exception as e:
            msg = f"{name} FAILED: {e}"
            print("[error]", msg)
            traceback.print_exc()
            summary.append(msg + "\n")

    path = os.path.join(args.outdir, "phase_a_summary.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(summary))
    print(f"\n===== DONE =====\nSummary written to {path}")
    print("Paste the contents of that file back into the chat to draft Chapter 5.")


if __name__ == "__main__":
    main()
