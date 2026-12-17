#!/usr/bin/env python3
"""
tune_dbscan.py - DBSCAN Parameter Tuning with Silhouette Analysis

This script finds optimal DBSCAN parameters (eps, min_samples) for air traffic
hotspot detection using silhouette score, Davies-Bouldin index, and k-distance analysis.

Usage:
    python tune_dbscan.py

Outputs:
    - data_processed/tuning/dbscan_tuning_results.csv
    - data_processed/tuning/figures/k_distance_plot.png
    - data_processed/tuning/figures/silhouette_heatmap.png
    - data_processed/tuning/figures/eps_comparison.png
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


# =========================
# CONFIG
# =========================
BASE_DIR = Path(__file__).resolve().parent
STATES_CSV = BASE_DIR / "data_processed" / "states_uk.csv"
STATES_PARQUET = BASE_DIR / "data_processed" / "states_uk.parquet"

OUT_DIR = BASE_DIR / "data_processed" / "tuning"
FIG_DIR = OUT_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Parameter ranges to test
EPS_RANGE = np.arange(0.005, 0.10, 0.005)  # ~0.5km to 10km in degrees
MIN_SAMPLES_RANGE = [3, 5, 7, 10, 15, 20]

# For k-distance plot
K_DISTANCE_K = 5
# =========================


def load_states() -> pd.DataFrame:
    """Load aircraft states from parquet or CSV."""
    if STATES_PARQUET.exists():
        df = pd.read_parquet(STATES_PARQUET)
    elif STATES_CSV.exists():
        df = pd.read_csv(STATES_CSV)
    else:
        raise FileNotFoundError(f"Missing states file. Run build_states_parquet.py first.")
    
    # Ensure required columns
    required = ["lat", "lon", "ts_30s"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    
    return df


def compute_k_distance(X: np.ndarray, k: int = 5) -> np.ndarray:
    """Compute k-distance for each point (used for eps estimation)."""
    nn = NearestNeighbors(n_neighbors=k)
    nn.fit(X)
    distances, _ = nn.kneighbors(X)
    k_distances = np.sort(distances[:, k-1])[::-1]  # Sort descending
    return k_distances


def plot_k_distance(X: np.ndarray, k: int = 5, out_path: Path = None):
    """
    Plot k-distance graph to help identify optimal eps.
    The "elbow" in this plot suggests a good eps value.
    """
    k_distances = compute_k_distance(X, k)
    
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(k_distances)), k_distances, 'b-', linewidth=1)
    plt.xlabel('Points (sorted by distance)', fontsize=12)
    plt.ylabel(f'{k}-distance', fontsize=12)
    plt.title(f'K-Distance Graph (k={k}) for eps Estimation\nLook for the "elbow" point', fontsize=14)
    plt.grid(True, alpha=0.3)
    
    # Add annotation for elbow detection hint
    elbow_idx = len(k_distances) // 10  # Rough estimate
    if elbow_idx < len(k_distances):
        plt.axhline(y=k_distances[elbow_idx], color='r', linestyle='--', alpha=0.7, 
                    label=f'Suggested eps ≈ {k_distances[elbow_idx]:.4f}')
        plt.legend()
    
    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=200)
        print(f"Saved: {out_path}")
    plt.close()
    
    return k_distances


def evaluate_dbscan(X: np.ndarray, eps: float, min_samples: int) -> dict:
    """
    Run DBSCAN and compute evaluation metrics.
    Returns dict with metrics or None if clustering failed.
    """
    db = DBSCAN(eps=eps, min_samples=min_samples)
    labels = db.fit_predict(X)
    
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = (labels == -1).sum()
    noise_ratio = n_noise / len(labels)
    
    result = {
        "eps": eps,
        "min_samples": min_samples,
        "n_clusters": n_clusters,
        "n_noise": n_noise,
        "noise_ratio": noise_ratio,
        "silhouette": np.nan,
        "davies_bouldin": np.nan,
        "calinski_harabasz": np.nan,
    }
    
    # Metrics require at least 2 clusters and some non-noise points
    if n_clusters >= 2 and n_noise < len(labels) - 1:
        # Only use non-noise points for metrics
        mask = labels != -1
        if mask.sum() > n_clusters:
            try:
                result["silhouette"] = silhouette_score(X[mask], labels[mask])
                result["davies_bouldin"] = davies_bouldin_score(X[mask], labels[mask])
                result["calinski_harabasz"] = calinski_harabasz_score(X[mask], labels[mask])
            except Exception:
                pass
    
    return result


def run_grid_search(X: np.ndarray, eps_range: np.ndarray, min_samples_range: list) -> pd.DataFrame:
    """Run grid search over eps and min_samples combinations."""
    results = []
    total = len(eps_range) * len(min_samples_range)
    
    print(f"Running grid search: {total} combinations...")
    
    for i, eps in enumerate(eps_range):
        for min_samples in min_samples_range:
            result = evaluate_dbscan(X, eps, min_samples)
            results.append(result)
        
        # Progress
        pct = (i + 1) / len(eps_range) * 100
        print(f"  Progress: {pct:.0f}% (eps={eps:.4f})")
    
    return pd.DataFrame(results)


def plot_silhouette_heatmap(results_df: pd.DataFrame, out_path: Path = None):
    """Plot silhouette score heatmap for eps vs min_samples."""
    pivot = results_df.pivot(index="min_samples", columns="eps", values="silhouette")
    
    plt.figure(figsize=(14, 6))
    im = plt.imshow(pivot.values, aspect='auto', cmap='RdYlGn', origin='lower')
    
    # Labels
    plt.xlabel('eps (degrees)', fontsize=12)
    plt.ylabel('min_samples', fontsize=12)
    plt.title('Silhouette Score Heatmap\n(Higher = Better Clustering)', fontsize=14)
    
    # Ticks
    plt.xticks(range(len(pivot.columns)), [f'{x:.3f}' for x in pivot.columns], rotation=45, ha='right')
    plt.yticks(range(len(pivot.index)), pivot.index)
    
    plt.colorbar(im, label='Silhouette Score')
    plt.tight_layout()
    
    if out_path:
        plt.savefig(out_path, dpi=200)
        print(f"Saved: {out_path}")
    plt.close()


def plot_eps_comparison(results_df: pd.DataFrame, out_path: Path = None):
    """Plot metrics vs eps for different min_samples values."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    metrics = [
        ("n_clusters", "Number of Clusters", axes[0, 0]),
        ("noise_ratio", "Noise Ratio", axes[0, 1]),
        ("silhouette", "Silhouette Score", axes[1, 0]),
        ("davies_bouldin", "Davies-Bouldin Index (lower=better)", axes[1, 1]),
    ]
    
    for metric, title, ax in metrics:
        for ms in sorted(results_df["min_samples"].unique()):
            subset = results_df[results_df["min_samples"] == ms]
            ax.plot(subset["eps"], subset[metric], marker='o', label=f'min_samples={ms}', markersize=4)
        
        ax.set_xlabel('eps (degrees)')
        ax.set_ylabel(metric)
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('DBSCAN Parameter Analysis', fontsize=14)
    plt.tight_layout()
    
    if out_path:
        plt.savefig(out_path, dpi=200)
        print(f"Saved: {out_path}")
    plt.close()


def find_best_params(results_df: pd.DataFrame) -> dict:
    """Find best parameters based on silhouette score."""
    # Filter valid results
    valid = results_df.dropna(subset=["silhouette"])
    
    if valid.empty:
        print("WARNING: No valid clustering results found!")
        return {"eps": 0.02, "min_samples": 5, "score": np.nan}
    
    # Best by silhouette
    best_idx = valid["silhouette"].idxmax()
    best = valid.loc[best_idx]
    
    return {
        "eps": best["eps"],
        "min_samples": int(best["min_samples"]),
        "silhouette": best["silhouette"],
        "davies_bouldin": best["davies_bouldin"],
        "n_clusters": int(best["n_clusters"]),
        "noise_ratio": best["noise_ratio"],
    }


def main():
    print("=" * 60)
    print("DBSCAN Parameter Tuning for Air Traffic Hotspot Detection")
    print("=" * 60)
    
    # Load data
    print("\n1. Loading aircraft states...")
    states = load_states()
    print(f"   Total records: {len(states)}")
    
    # Sample a representative window for tuning
    print("\n2. Selecting representative sample...")
    windows = states.groupby("ts_30s").size()
    # Pick a window with median traffic
    median_traffic = windows.median()
    target_window = windows.iloc[(windows - median_traffic).abs().argsort().iloc[0]]
    sample_ts = windows.index[(windows - median_traffic).abs().argsort().iloc[0]]
    
    sample = states[states["ts_30s"] == sample_ts][["lat", "lon"]].copy()
    print(f"   Sample window: {sample_ts}")
    print(f"   Sample size: {len(sample)} aircraft")
    
    if len(sample) < 10:
        print("   WARNING: Small sample, using all data from first 10 windows")
        unique_windows = states["ts_30s"].unique()[:10]
        sample = states[states["ts_30s"].isin(unique_windows)][["lat", "lon"]].copy()
        print(f"   New sample size: {len(sample)}")
    
    X = sample[["lat", "lon"]].values
    
    # K-distance plot
    print("\n3. Generating k-distance plot...")
    k_distances = plot_k_distance(X, k=K_DISTANCE_K, out_path=FIG_DIR / "k_distance_plot.png")
    
    # Suggest eps from k-distance elbow
    suggested_eps = k_distances[len(k_distances) // 10] if len(k_distances) > 10 else 0.02
    print(f"   Suggested eps from k-distance: {suggested_eps:.4f}")
    
    # Grid search
    print("\n4. Running parameter grid search...")
    results = run_grid_search(X, EPS_RANGE, MIN_SAMPLES_RANGE)
    
    # Save results
    results.to_csv(OUT_DIR / "dbscan_tuning_results.csv", index=False)
    print(f"   Saved: {OUT_DIR / 'dbscan_tuning_results.csv'}")
    
    # Plots
    print("\n5. Generating analysis plots...")
    plot_silhouette_heatmap(results, FIG_DIR / "silhouette_heatmap.png")
    plot_eps_comparison(results, FIG_DIR / "eps_comparison.png")
    
    # Best parameters
    print("\n6. Finding optimal parameters...")
    best = find_best_params(results)
    
    print("\n" + "=" * 60)
    print("OPTIMAL DBSCAN PARAMETERS")
    print("=" * 60)
    print(f"  eps          = {best['eps']:.4f} degrees (~{best['eps'] * 111:.1f} km)")
    print(f"  min_samples  = {best.get('min_samples', 'N/A')}")
    print(f"  silhouette   = {best.get('silhouette', np.nan):.4f}")
    print(f"  n_clusters   = {best.get('n_clusters', 'N/A')}")
    print(f"  noise_ratio  = {best.get('noise_ratio', np.nan):.2%}")
    print("=" * 60)
    
    # Save best params
    best_df = pd.DataFrame([best])
    best_df.to_csv(OUT_DIR / "best_dbscan_params.csv", index=False)
    print(f"\nSaved best params: {OUT_DIR / 'best_dbscan_params.csv'}")
    
    print("\nTuning complete! Check the figures in:")
    print(f"  {FIG_DIR}")


if __name__ == "__main__":
    main()
