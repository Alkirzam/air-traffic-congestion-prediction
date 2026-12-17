"""
Multi-window DBSCAN parameter tuning  (companion to tune_dbscan.py)

WHY THIS EXISTS
---------------
tune_dbscan.py selects ONE 30-second window with median traffic and runs the
whole eps x min_samples grid on it:

    windows    = states.groupby("ts_30s").size()
    sample_ts  = <window closest to median traffic>
    sample     = states[states["ts_30s"] == sample_ts]

That makes the sensitivity analysis a sample of size one. On the run of
22 April 2026 the chosen window held 223 aircraft, min_samples >= 5 produced
zero clusters at every eps from 0.005 to 0.095, and the reported optimum
(eps=0.065, min_samples=3) was 2 clusters containing 6 aircraft with 97.3%
of traffic labelled noise.

This script keeps the identical parameter grid and the identical scoring, but
evaluates it across MANY windows sampled across the traffic distribution, then
aggregates. It also reports, for each parameter pair, the proportion of windows
in which a valid partition (>= 2 clusters) formed at all - which is itself a
reportable property of UK airspace density.

USAGE
    py -3.10 tune_dbscan_multiwindow.py
    py -3.10 tune_dbscan_multiwindow.py --states "..\\data_processed\\states_uk.parquet"
    py -3.10 tune_dbscan_multiwindow.py --n-windows 60 --eps-max 0.15

OUTPUTS  (written to data_processed/tuning_multiwindow/)
    tuning_per_window.csv     every window x eps x min_samples result
    tuning_aggregated.csv     means, sds and success rates per parameter pair
    tuning_by_density.csv     aggregated separately for low/medium/high traffic
    best_params.csv           recommended operating point with justification
    eps_sensitivity.png       four-panel figure for the dissertation
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAVE_MPL = True
except Exception:
    HAVE_MPL = False

from sklearn.cluster import DBSCAN
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score)

# ---- identical grid to tune_dbscan.py, with a wider eps ceiling ------------
EPS_RANGE_DEFAULT = np.arange(0.005, 0.1501, 0.005)
MIN_SAMPLES_RANGE = [3, 5, 7, 10, 15, 20]
MIN_AIRCRAFT = 30          # skip near-empty windows
N_WINDOWS_DEFAULT = 40


def find_states(explicit: str | None) -> Path:
    """Locate states_uk.parquet / .csv, trying the sensible places."""
    here = Path(__file__).resolve().parent
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    candidates += [
        here / "data_processed" / "states_uk.parquet",
        here.parent / "data_processed" / "states_uk.parquet",
        here / "data_processed" / "states_uk.csv",
        here.parent / "data_processed" / "states_uk.csv",
    ]
    for c in candidates:
        if c.exists():
            return c
    # allow an explicit .jsonl live-capture file
    if explicit and Path(explicit).suffix == ".jsonl" and Path(explicit).exists():
        return Path(explicit)
    sys.exit("Could not find states_uk.parquet or states_uk.csv.\n"
             "Checked:\n  " + "\n  ".join(str(c) for c in candidates) +
             "\nPass the path explicitly with --states")


def load_states(path: Path) -> pd.DataFrame:
    if path.suffix == ".jsonl":
        return load_states_jsonl(path)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, low_memory=False)
    required = ["lat", "lon", "ts_30s"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        sys.exit(f"Missing columns {missing}. Present: {list(df.columns)[:20]}")
    df = df.dropna(subset=["lat", "lon", "ts_30s"])
    print(f"[load] {len(df):,} state records from {path.name}")
    return df


def load_states_jsonl(path: Path) -> pd.DataFrame:
    """Read live_positions.jsonl (one snapshot per line, each with a 'states'
    list of {lat, lon}) into the long lat/lon/ts_30s frame the sweep expects."""
    import json
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            ts = rec.get("timestamp") or rec.get("ts_30s") or ""
            for pt in (rec.get("states") or rec.get("positions") or []):
                if isinstance(pt, dict) and pt.get("lat") is not None and pt.get("lon") is not None:
                    rows.append((ts, float(pt["lat"]), float(pt["lon"])))
    if not rows:
        sys.exit(f"No usable positions in {path.name}")
    df = pd.DataFrame(rows, columns=["ts_30s", "lat", "lon"])
    print(f"[load] {len(df):,} positions across {df['ts_30s'].nunique()} snapshots from {path.name}")
    return df


def select_windows(states: pd.DataFrame, n_windows: int):
    """Sample windows spread across the traffic distribution, not just the median.
    Returns list of (timestamp, n_aircraft, density_band)."""
    sizes = states.groupby("ts_30s").size()
    usable = sizes[sizes >= MIN_AIRCRAFT].sort_values()
    if usable.empty:
        sys.exit(f"No window has >= {MIN_AIRCRAFT} aircraft. Max was {sizes.max()}.")
    print(f"[windows] {len(sizes)} windows total, {len(usable)} with >= {MIN_AIRCRAFT} aircraft")
    print(f"[windows] traffic per window: min={usable.min()}, median={int(usable.median())}, max={usable.max()}")

    # even spread across the sorted distribution
    idx = np.unique(np.linspace(0, len(usable) - 1, min(n_windows, len(usable))).astype(int))
    chosen = usable.iloc[idx]

    # density band by tercile of the usable distribution
    q1, q2 = usable.quantile([1/3, 2/3])
    out = []
    for ts, n in chosen.items():
        band = "low" if n <= q1 else ("medium" if n <= q2 else "high")
        out.append((ts, int(n), band))
    print(f"[windows] selected {len(out)} windows "
          f"(low={sum(1 for _,_,b in out if b=='low')}, "
          f"medium={sum(1 for _,_,b in out if b=='medium')}, "
          f"high={sum(1 for _,_,b in out if b=='high')})")
    return out


def score(X: np.ndarray, labels: np.ndarray):
    """Validity indices on clustered points only (noise excluded, standard practice)."""
    mask = labels != -1
    k = len(set(labels[mask]))
    noise_ratio = float((~mask).sum()) / len(labels)
    if k < 2 or mask.sum() <= k:
        return dict(n_clusters=k, noise_ratio=noise_ratio, valid=False,
                    silhouette=np.nan, davies_bouldin=np.nan, calinski_harabasz=np.nan)
    Xm, lm = X[mask], labels[mask]
    try:
        return dict(n_clusters=k, noise_ratio=noise_ratio, valid=True,
                    silhouette=silhouette_score(Xm, lm),
                    davies_bouldin=davies_bouldin_score(Xm, lm),
                    calinski_harabasz=calinski_harabasz_score(Xm, lm))
    except Exception:
        return dict(n_clusters=k, noise_ratio=noise_ratio, valid=False,
                    silhouette=np.nan, davies_bouldin=np.nan, calinski_harabasz=np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default=None, help="path to states_uk.parquet or .csv")
    ap.add_argument("--n-windows", type=int, default=N_WINDOWS_DEFAULT)
    ap.add_argument("--eps-min", type=float, default=0.005)
    ap.add_argument("--eps-max", type=float, default=0.150)
    ap.add_argument("--eps-step", type=float, default=0.005)
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()

    states_path = find_states(args.states)
    outdir = Path(args.outdir) if args.outdir else states_path.parent / "tuning_multiwindow"
    outdir.mkdir(parents=True, exist_ok=True)

    print("=" * 64)
    print("Multi-window DBSCAN parameter tuning")
    print("=" * 64)

    states = load_states(states_path)
    windows = select_windows(states, args.n_windows)
    eps_range = np.round(np.arange(args.eps_min, args.eps_max + 1e-9, args.eps_step), 4)
    print(f"[grid] {len(eps_range)} eps values x {len(MIN_SAMPLES_RANGE)} min_samples "
          f"x {len(windows)} windows = {len(eps_range)*len(MIN_SAMPLES_RANGE)*len(windows):,} fits\n")

    rows = []
    for wi, (ts, n_ac, band) in enumerate(windows, 1):
        X = states.loc[states["ts_30s"] == ts, ["lat", "lon"]].values
        for eps in eps_range:
            for ms in MIN_SAMPLES_RANGE:
                labels = DBSCAN(eps=eps, min_samples=ms).fit_predict(X)
                r = score(X, labels)
                r.update(window=str(ts), n_aircraft=n_ac, density_band=band,
                         eps=float(eps), min_samples=ms)
                rows.append(r)
        if wi % 5 == 0 or wi == len(windows):
            print(f"  window {wi}/{len(windows)}  ({n_ac} aircraft, {band})")

    per_window = pd.DataFrame(rows)
    per_window.to_csv(outdir / "tuning_per_window.csv", index=False)

    # ---- aggregate ---------------------------------------------------------
    agg = (per_window.groupby(["eps", "min_samples"])
           .agg(windows_tested=("valid", "size"),
                windows_valid=("valid", "sum"),
                silhouette_mean=("silhouette", "mean"),
                silhouette_sd=("silhouette", "std"),
                davies_bouldin_mean=("davies_bouldin", "mean"),
                calinski_harabasz_mean=("calinski_harabasz", "mean"),
                n_clusters_mean=("n_clusters", "mean"),
                noise_ratio_mean=("noise_ratio", "mean"))
           .reset_index())
    agg["success_rate"] = agg["windows_valid"] / agg["windows_tested"]
    agg.to_csv(outdir / "tuning_aggregated.csv", index=False)

    by_density = (per_window.groupby(["density_band", "eps", "min_samples"])
                  .agg(windows_valid=("valid", "sum"),
                       windows_tested=("valid", "size"),
                       silhouette_mean=("silhouette", "mean"),
                       n_clusters_mean=("n_clusters", "mean"),
                       noise_ratio_mean=("noise_ratio", "mean"))
                  .reset_index())
    by_density.to_csv(outdir / "tuning_by_density.csv", index=False)

    # ---- console summary for min_samples = 3 -------------------------------
    print("\n" + "=" * 64)
    print("AGGREGATED RESULTS  (min_samples = 3)")
    print("=" * 64)
    m3 = agg[agg.min_samples == 3].sort_values("eps")
    print(m3[["eps", "success_rate", "silhouette_mean", "davies_bouldin_mean",
              "calinski_harabasz_mean", "n_clusters_mean", "noise_ratio_mean"]]
          .round(4).to_string(index=False))

    print("\nSUCCESS RATE BY min_samples (fraction of windows yielding >=2 clusters)")
    piv = agg.pivot_table(index="min_samples", values="success_rate", aggfunc="mean").round(3)
    print(piv.to_string())

    # ---- recommend an operating point --------------------------------------
    # require the parameter pair to work in most windows, then prefer good indices
    viable = agg[(agg.success_rate >= 0.80) & (agg.n_clusters_mean >= 2)]
    if viable.empty:
        viable = agg[agg.success_rate >= 0.50]
    if viable.empty:
        print("\n[warn] no parameter pair produced clusters in >=50% of windows")
        best = agg.sort_values("silhouette_mean", ascending=False).head(1)
    else:
        best = viable.sort_values("silhouette_mean", ascending=False).head(1)
    best.to_csv(outdir / "best_params.csv", index=False)
    b = best.iloc[0]
    print("\n" + "=" * 64)
    print("RECOMMENDED OPERATING POINT")
    print("=" * 64)
    print(f"  eps          = {b.eps}")
    print(f"  min_samples  = {int(b.min_samples)}")
    print(f"  works in     = {b.success_rate:.0%} of windows")
    print(f"  silhouette   = {b.silhouette_mean:.4f}")
    print(f"  Davies-Bouldin = {b.davies_bouldin_mean:.4f}")
    print(f"  mean clusters  = {b.n_clusters_mean:.2f}")
    print(f"  mean noise     = {b.noise_ratio_mean:.1%}")

    at07 = agg[(agg.eps.round(3) == 0.07) & (agg.min_samples == 3)]
    if not at07.empty:
        a = at07.iloc[0]
        print(f"\n  For comparison, the dashboard operating point (eps=0.07, min_samples=3):")
        print(f"    success {a.success_rate:.0%}, silhouette {a.silhouette_mean:.4f}, "
              f"DB {a.davies_bouldin_mean:.4f}, clusters {a.n_clusters_mean:.2f}, "
              f"noise {a.noise_ratio_mean:.1%}")

    # ---- figure ------------------------------------------------------------
    if HAVE_MPL:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
        panels = [("silhouette_mean", "Silhouette (higher better)"),
                  ("davies_bouldin_mean", "Davies-Bouldin (lower better)"),
                  ("n_clusters_mean", "Mean cluster count"),
                  ("noise_ratio_mean", "Mean noise fraction")]
        for ax, (col, title) in zip(axes.ravel(), panels):
            for ms in MIN_SAMPLES_RANGE:
                sub = agg[(agg.min_samples == ms) & (agg.windows_valid > 0)].sort_values("eps")
                if len(sub) > 1:
                    ax.plot(sub["eps"], sub[col], marker="o", ms=3, label=f"min_samples={ms}")
            ax.axvline(0.07, ls="--", lw=1, color="grey")
            ax.set_xlabel("eps (degrees)")
            ax.set_title(title)
            ax.grid(alpha=0.3)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(f"DBSCAN sensitivity across {len(windows)} windows "
                     f"(dashed line = dashboard operating point 0.07)")
        fig.tight_layout()
        fig.savefig(outdir / "eps_sensitivity.png", dpi=200)
        print(f"\n[fig] {outdir / 'eps_sensitivity.png'}")

    print(f"\nDONE. Outputs in {outdir}")
    print("Paste tuning_aggregated.csv (min_samples=3 rows) and the recommended "
          "operating point back into the chat to draft Section 5.3.")


if __name__ == "__main__":
    main()
