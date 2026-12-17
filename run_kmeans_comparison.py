#!/usr/bin/env python3
"""
run_kmeans_comparison.py - K-Means Clustering for Air Traffic Hotspot Detection

Implements K-Means clustering alongside DBSCAN for comparative analysis.
Uses elbow method and silhouette analysis for optimal K selection.

Usage:
    python run_kmeans_comparison.py

Outputs:
    - data_processed/hotspots_kmeans.csv
    - data_processed/clustering_comparison.csv
    - data_processed/report_outputs/figures/kmeans_*.png
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple, List
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


# =========================
# CONFIG
# =========================
BASE_DIR = Path(__file__).resolve().parent
STATES_CSV = BASE_DIR / "data_processed" / "states_uk.csv"
STATES_PARQUET = BASE_DIR / "data_processed" / "states_uk.parquet"

OUT_DIR = BASE_DIR / "data_processed"
FIG_DIR = BASE_DIR / "data_processed" / "report_outputs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# K-Means parameters
K_RANGE = range(2, 15)  # Test K from 2 to 14

# DBSCAN parameters (use tuned values or defaults)
DBSCAN_EPS = 0.02  # ~2.2 km
DBSCAN_MIN_SAMPLES = 5

# Regions (same as your existing setup)
REGIONS = {
    "Heathrow_TMA": {"lat": (51.3, 51.6), "lon": (-0.6, 0.1)},
    "Gatwick_TMA": {"lat": (51.0, 51.3), "lon": (-0.4, 0.1)},
    "London_City_TMA": {"lat": (51.4, 51.6), "lon": (-0.1, 0.2)},
}
# =========================


def load_states() -> pd.DataFrame:
    """Load aircraft states from parquet or CSV."""
    if STATES_PARQUET.exists():
        df = pd.read_parquet(STATES_PARQUET)
    elif STATES_CSV.exists():
        df = pd.read_csv(STATES_CSV)
    else:
        raise FileNotFoundError("Missing states file. Run build_states_parquet.py first.")
    
    # Parse timestamps
    if "ts_30s" in df.columns:
        df["ts_30s"] = pd.to_datetime(df["ts_30s"], utc=True, errors="coerce")
    
    return df


def assign_region(lat: float, lon: float) -> str:
    """Assign a point to a region based on lat/lon bounds."""
    for region, bounds in REGIONS.items():
        if bounds["lat"][0] <= lat <= bounds["lat"][1] and bounds["lon"][0] <= lon <= bounds["lon"][1]:
            return region
    return "Other"


def find_optimal_k(X: np.ndarray, k_range: range) -> Tuple[int, pd.DataFrame]:
    """
    Find optimal K using elbow method and silhouette analysis.
    Returns (optimal_k, metrics_df).
    """
    results = []
    
    for k in k_range:
        if k >= len(X):
            break
            
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X)
        
        inertia = kmeans.inertia_
        silhouette = silhouette_score(X, labels) if k > 1 else 0
        
        try:
            db_index = davies_bouldin_score(X, labels)
            ch_index = calinski_harabasz_score(X, labels)
        except:
            db_index = np.nan
            ch_index = np.nan
        
        results.append({
            "k": k,
            "inertia": inertia,
            "silhouette": silhouette,
            "davies_bouldin": db_index,
            "calinski_harabasz": ch_index,
        })
    
    df = pd.DataFrame(results)
    
    # Find optimal K by silhouette score
    optimal_k = df.loc[df["silhouette"].idxmax(), "k"]
    
    return int(optimal_k), df


def plot_elbow_analysis(metrics_df: pd.DataFrame, out_path: Path = None):
    """Plot elbow curve and silhouette scores."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Elbow plot
    axes[0].plot(metrics_df["k"], metrics_df["inertia"], 'bo-', markersize=8)
    axes[0].set_xlabel('Number of Clusters (K)')
    axes[0].set_ylabel('Inertia (Within-cluster SS)')
    axes[0].set_title('Elbow Method')
    axes[0].grid(True, alpha=0.3)
    
    # Silhouette plot
    axes[1].plot(metrics_df["k"], metrics_df["silhouette"], 'go-', markersize=8)
    axes[1].set_xlabel('Number of Clusters (K)')
    axes[1].set_ylabel('Silhouette Score')
    axes[1].set_title('Silhouette Analysis\n(Higher = Better)')
    axes[1].grid(True, alpha=0.3)
    
    # Mark optimal K
    best_k = metrics_df.loc[metrics_df["silhouette"].idxmax(), "k"]
    best_score = metrics_df["silhouette"].max()
    axes[1].axvline(x=best_k, color='r', linestyle='--', label=f'Optimal K={best_k}')
    axes[1].legend()
    
    # Davies-Bouldin (lower is better)
    axes[2].plot(metrics_df["k"], metrics_df["davies_bouldin"], 'ro-', markersize=8)
    axes[2].set_xlabel('Number of Clusters (K)')
    axes[2].set_ylabel('Davies-Bouldin Index')
    axes[2].set_title('Davies-Bouldin Index\n(Lower = Better)')
    axes[2].grid(True, alpha=0.3)
    
    plt.suptitle('K-Means Cluster Optimization', fontsize=14)
    plt.tight_layout()
    
    if out_path:
        plt.savefig(out_path, dpi=200)
        print(f"Saved: {out_path}")
    plt.close()


def run_clustering_comparison(X: np.ndarray, optimal_k: int) -> dict:
    """Run both K-Means and DBSCAN, return comparison metrics."""
    results = {}
    
    # K-Means
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    km_labels = kmeans.fit_predict(X)
    
    results["kmeans"] = {
        "algorithm": "K-Means",
        "n_clusters": optimal_k,
        "silhouette": silhouette_score(X, km_labels),
        "davies_bouldin": davies_bouldin_score(X, km_labels),
        "calinski_harabasz": calinski_harabasz_score(X, km_labels),
        "noise_ratio": 0.0,  # K-Means has no noise concept
    }
    
    # DBSCAN
    dbscan = DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_SAMPLES)
    db_labels = dbscan.fit_predict(X)
    
    n_clusters_db = len(set(db_labels)) - (1 if -1 in db_labels else 0)
    n_noise = (db_labels == -1).sum()
    
    if n_clusters_db >= 2:
        mask = db_labels != -1
        results["dbscan"] = {
            "algorithm": "DBSCAN",
            "n_clusters": n_clusters_db,
            "silhouette": silhouette_score(X[mask], db_labels[mask]) if mask.sum() > n_clusters_db else np.nan,
            "davies_bouldin": davies_bouldin_score(X[mask], db_labels[mask]) if mask.sum() > n_clusters_db else np.nan,
            "calinski_harabasz": calinski_harabasz_score(X[mask], db_labels[mask]) if mask.sum() > n_clusters_db else np.nan,
            "noise_ratio": n_noise / len(db_labels),
        }
    else:
        results["dbscan"] = {
            "algorithm": "DBSCAN",
            "n_clusters": n_clusters_db,
            "silhouette": np.nan,
            "davies_bouldin": np.nan,
            "calinski_harabasz": np.nan,
            "noise_ratio": n_noise / len(db_labels),
        }
    
    return results, km_labels, db_labels


def plot_clustering_comparison(X: np.ndarray, km_labels: np.ndarray, db_labels: np.ndarray, 
                                comparison: dict, out_path: Path = None):
    """Visual comparison of K-Means vs DBSCAN clustering."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # K-Means
    scatter1 = axes[0].scatter(X[:, 1], X[:, 0], c=km_labels, cmap='tab10', s=20, alpha=0.7)
    axes[0].set_xlabel('Longitude')
    axes[0].set_ylabel('Latitude')
    km_info = comparison["kmeans"]
    axes[0].set_title(f'K-Means (K={km_info["n_clusters"]})\n'
                      f'Silhouette={km_info["silhouette"]:.3f}')
    axes[0].grid(True, alpha=0.3)
    
    # DBSCAN
    # Noise points (-1) shown in gray
    colors = db_labels.copy().astype(float)
    colors[db_labels == -1] = -1
    scatter2 = axes[1].scatter(X[:, 1], X[:, 0], c=colors, cmap='tab10', s=20, alpha=0.7)
    axes[1].set_xlabel('Longitude')
    axes[1].set_ylabel('Latitude')
    db_info = comparison["dbscan"]
    axes[1].set_title(f'DBSCAN (eps={DBSCAN_EPS}, min_samples={DBSCAN_MIN_SAMPLES})\n'
                      f'Clusters={db_info["n_clusters"]}, Noise={db_info["noise_ratio"]:.1%}')
    axes[1].grid(True, alpha=0.3)
    
    plt.suptitle('K-Means vs DBSCAN Clustering Comparison', fontsize=14)
    plt.tight_layout()
    
    if out_path:
        plt.savefig(out_path, dpi=200)
        print(f"Saved: {out_path}")
    plt.close()


def plot_comparison_metrics(comparison: dict, out_path: Path = None):
    """Bar chart comparing metrics between algorithms."""
    metrics = ["silhouette", "davies_bouldin", "calinski_harabasz"]
    labels = ["Silhouette\n(higher=better)", "Davies-Bouldin\n(lower=better)", "Calinski-Harabasz\n(higher=better)"]
    
    km = comparison["kmeans"]
    db = comparison["dbscan"]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    km_vals = [km[m] for m in metrics]
    db_vals = [db[m] for m in metrics]
    
    bars1 = ax.bar(x - width/2, km_vals, width, label=f'K-Means (K={km["n_clusters"]})', color='steelblue')
    bars2 = ax.bar(x + width/2, db_vals, width, label=f'DBSCAN (clusters={db["n_clusters"]})', color='darkorange')
    
    ax.set_xlabel('Metric')
    ax.set_ylabel('Score')
    ax.set_title('Clustering Algorithm Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            if not np.isnan(height):
                ax.annotate(f'{height:.3f}',
                            xy=(bar.get_x() + bar.get_width()/2, height),
                            xytext=(0, 3), textcoords="offset points",
                            ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    
    if out_path:
        plt.savefig(out_path, dpi=200)
        print(f"Saved: {out_path}")
    plt.close()


def process_all_windows_kmeans(states: pd.DataFrame, optimal_k: int) -> pd.DataFrame:
    """Process all time windows with K-Means clustering."""
    hotspots = []
    
    windows = sorted(states["ts_30s"].dropna().unique())
    print(f"Processing {len(windows)} windows with K-Means (K={optimal_k})...")
    
    for i, window in enumerate(windows):
        df_w = states[states["ts_30s"] == window].copy()
        
        if len(df_w) < optimal_k:
            continue
        
        # Assign regions
        df_w["region"] = [assign_region(lat, lon) for lat, lon in zip(df_w["lat"], df_w["lon"])]
        
        for region in df_w["region"].unique():
            df_r = df_w[df_w["region"] == region]
            
            if len(df_r) < optimal_k:
                continue
            
            X = df_r[["lat", "lon"]].values
            
            kmeans = KMeans(n_clusters=min(optimal_k, len(df_r)), random_state=42, n_init=10)
            labels = kmeans.fit_predict(X)
            
            # Extract cluster info
            for cluster_id in range(kmeans.n_clusters):
                mask = labels == cluster_id
                cluster_points = df_r[mask]
                
                if len(cluster_points) >= 3:  # Min 3 aircraft per hotspot
                    hotspots.append({
                        "window_start": window,
                        "region": region,
                        "cluster_id": cluster_id,
                        "n_aircraft": len(cluster_points),
                        "centroid_lat": cluster_points["lat"].mean(),
                        "centroid_lon": cluster_points["lon"].mean(),
                        "mean_alt_m": cluster_points["alt_m"].mean() if "alt_m" in cluster_points else np.nan,
                        "algorithm": "kmeans",
                    })
        
        if (i + 1) % 20 == 0:
            print(f"  Processed {i + 1}/{len(windows)} windows")
    
    return pd.DataFrame(hotspots)


def main():
    print("=" * 60)
    print("K-Means Clustering for Air Traffic Hotspot Detection")
    print("=" * 60)
    
    # Load data
    print("\n1. Loading aircraft states...")
    states = load_states()
    print(f"   Total records: {len(states)}")
    print(f"   Time range: {states['ts_30s'].min()} → {states['ts_30s'].max()}")
    
    # Sample for analysis
    print("\n2. Preparing sample for K optimization...")
    sample = states[["lat", "lon"]].dropna().copy()
    
    # Use subset for faster analysis
    if len(sample) > 5000:
        sample = sample.sample(n=5000, random_state=42)
    
    X = sample.values
    print(f"   Sample size: {len(X)} points")
    
    # Find optimal K
    print("\n3. Finding optimal K (elbow method + silhouette)...")
    optimal_k, k_metrics = find_optimal_k(X, K_RANGE)
    print(f"   Optimal K: {optimal_k}")
    
    # Save K analysis
    k_metrics.to_csv(OUT_DIR / "kmeans_k_analysis.csv", index=False)
    
    # Plot elbow analysis
    plot_elbow_analysis(k_metrics, FIG_DIR / "kmeans_elbow_analysis.png")
    
    # Run comparison
    print("\n4. Running K-Means vs DBSCAN comparison...")
    comparison, km_labels, db_labels = run_clustering_comparison(X, optimal_k)
    
    # Save comparison
    comp_df = pd.DataFrame([comparison["kmeans"], comparison["dbscan"]])
    comp_df.to_csv(OUT_DIR / "clustering_comparison.csv", index=False)
    print(f"   Saved: {OUT_DIR / 'clustering_comparison.csv'}")
    
    # Plots
    print("\n5. Generating comparison plots...")
    plot_clustering_comparison(X, km_labels, db_labels, comparison, 
                               FIG_DIR / "kmeans_vs_dbscan_clusters.png")
    plot_comparison_metrics(comparison, FIG_DIR / "kmeans_vs_dbscan_metrics.png")
    
    # Process all windows
    print("\n6. Processing all windows with K-Means...")
    hotspots_km = process_all_windows_kmeans(states, optimal_k)
    hotspots_km.to_csv(OUT_DIR / "hotspots_kmeans.csv", index=False)
    print(f"   Saved: {OUT_DIR / 'hotspots_kmeans.csv'}")
    print(f"   Total K-Means hotspots: {len(hotspots_km)}")
    
    # Summary
    print("\n" + "=" * 60)
    print("COMPARISON SUMMARY")
    print("=" * 60)
    print(f"\n{'Metric':<25} {'K-Means':<15} {'DBSCAN':<15}")
    print("-" * 55)
    for metric in ["n_clusters", "silhouette", "davies_bouldin", "noise_ratio"]:
        km_val = comparison["kmeans"].get(metric, np.nan)
        db_val = comparison["dbscan"].get(metric, np.nan)
        if isinstance(km_val, float):
            print(f"{metric:<25} {km_val:<15.4f} {db_val:<15.4f}")
        else:
            print(f"{metric:<25} {km_val:<15} {db_val:<15}")
    print("=" * 60)
    
    print("\nDone! Check figures in:")
    print(f"  {FIG_DIR}")


if __name__ == "__main__":
    main()
