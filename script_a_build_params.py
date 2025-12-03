#!/usr/bin/env python3
"""
SCRIPT A — MASTER PARAMS BUILDER (CLEANED)

Inputs:
  - data/race_results_2025.csv
  - data/quali_results_2025.csv
  - data/track_features_2025.csv
  - data/weather_2025.csv
  - data/pitstop_stats_2025.csv
  - data/car_upgrades_2025.csv

Outputs:
  - driver_params.json
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data")

RACE = DATA / "race_results_2025.csv"
QUALI = DATA / "quali_results_2025.csv"
TRACK = DATA / "track_features_2025.csv"
WEATHER = DATA / "weather_2025.csv"
PIT = DATA / "pitstop_stats_2025.csv"
UPGRADES = DATA / "car_upgrades_2025.csv"

OUTFILE = "driver_params.json"

DRIVERS = [
    "Lando Norris",
    "Oscar Piastri",
    "Max Verstappen",
    "George Russell",
    "Kimi Antonelli",
    "Charles Leclerc",
    "Carlos Sainz",
]

# Only use data up to Round 23 (Abu Dhabi is Round 24)
MAX_ROUND_FOR_FORM = 23
RECENCY_LAMBDA = 0.25  # higher = more weight on recent races


def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def exponential_weight(rounds: pd.Series, lam: float) -> np.ndarray:
    max_r = rounds.max()
    return np.exp(-lam * (max_r - rounds))


def main():
    race = load_csv(RACE)
    quali = load_csv(QUALI)
    track = load_csv(TRACK)
    weather = load_csv(WEATHER)
    pit = load_csv(PIT)
    upgrades = load_csv(UPGRADES)

    # Restrict to rounds up to 23 (pre-Abu Dhabi)
    race = race[race["round"] <= MAX_ROUND_FOR_FORM].copy()
    quali = quali[quali["round"] <= MAX_ROUND_FOR_FORM].copy()

    # Merge features
    df = race.merge(
        quali,
        on=["round", "grand_prix", "driver", "team"],
        how="left",
    )
    df = df.merge(
        track, on=["round", "grand_prix"], how="left"
    )
    df = df.merge(
        weather, on=["round", "grand_prix"], how="left"
    )
    df = df.merge(
        pit, on=["round", "grand_prix", "team"], how="left"
    )
    df = df.merge(
        upgrades, on=["round", "grand_prix", "team"], how="left"
    )

    # Ensure numeric, fill NA
    numeric_cols = [
        "points",
        "grid_position",
        "is_abudhabi_like",
        "air_temp",
        "track_temp",
        "humidity",
        "wind_speed",
        "avg_pitstop_time",
        "pitstop_variance",
        "impact_lap_time",
        "is_dnf",
        "is_dsq",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    # Precompute some global means for normalization
    global_quali_mean = df["grid_position"].replace(0, np.nan).mean()
    global_quali_mean = global_quali_mean if not np.isnan(global_quali_mean) else 10.0

    global_track_sim_mean = df["is_abudhabi_like"].mean()
    global_track_sim_mean = global_track_sim_mean if not np.isnan(global_track_sim_mean) else 0.0

    if "impact_lap_time" in df.columns:
        global_upgrade_mean = (-df["impact_lap_time"]).mean()
    else:
        global_upgrade_mean = 0.0

    if "avg_pitstop_time" in df.columns:
        global_pit_mean = (-df["avg_pitstop_time"]).mean()
    else:
        global_pit_mean = 0.0

    results = {}

    for d in DRIVERS:
        sub = df[df["driver"] == d].copy()
        if sub.empty:
            continue

        # Recency weights per race
        w = exponential_weight(sub["round"], RECENCY_LAMBDA)
        w = w / w.sum()

        # ---- Base pace from points ----
        pace_points = float((sub["points"] * w).sum())

        # ---- Qualifying strength ----
        avg_grid = float((sub["grid_position"] * w).sum())
        if avg_grid <= 0:
            avg_grid = global_quali_mean
        quali_strength = 1.0 / (avg_grid + 0.5)

        # Normalize quali vs global
        quali_factor = (quali_strength * (global_quali_mean + 0.5))

        # ---- Track similarity (how much Abu-Dhabi-like races they’ve done well at) ----
        track_similarity = float((sub["is_abudhabi_like"] * w).sum())

        # ---- Weather variance (roughly how chaotic their race conditions have been) ----
        variance_weather = float(
            (sub["wind_speed"] * 0.005 + sub["humidity"] * 0.002).mean()
        )

        # ---- Upgrades: negative lap time = positive performance ----
        if "impact_lap_time" in sub.columns:
            upgrade_score = float((-sub["impact_lap_time"]).mean())
        else:
            upgrade_score = 0.0

        # ---- Pitstop performance: faster = better ----
        if "avg_pitstop_time" in sub.columns:
            pit_perf = float((-sub["avg_pitstop_time"]).mean())
        else:
            pit_perf = 0.0

        # ---- DNF / DSQ rates ----
        total_races = len(sub)
        dnf_events = float(sub["is_dnf"].sum() + sub["is_dsq"].sum())

        # Laplace-smoothed rate, capped at 15%
        raw_rate = dnf_events / total_races if total_races > 0 else 0.0
        dnf_prob = (dnf_events + 0.3) / (total_races + 3.0)
        dnf_prob = float(max(0.01, min(0.15, dnf_prob)))

        # ---- mu_points: calibrated combination ----
        # Start from recent avg points
        mu = pace_points

        # Add modest adjustments (all centered on global means so they don’t blow up)
        mu += 0.15 * pace_points * (quali_factor - 1.0)
        mu += 1.5 * (track_similarity - global_track_sim_mean)
        mu += 2.0 * (upgrade_score - global_upgrade_mean)
        mu += 1.0 * (pit_perf - global_pit_mean)

        mu_points = float(max(0.0, min(30.0, mu)))

        # ---- sigma_points: variability from actual points + DNF risk ----
        # Weighted std of points
        pts = sub["points"].values
        if len(pts) > 1:
            mean_pts = (pts * w).sum()
            var_pts = ((pts - mean_pts) ** 2 * w).sum()
            base_std = float(np.sqrt(var_pts))
        else:
            base_std = 3.0  # fallback

        sigma_points = base_std * (1.0 + 1.5 * dnf_prob)
        sigma_points = float(max(2.0, min(12.0, sigma_points)))

        results[d] = {
            "mu_points": mu_points,
            "sigma_points": sigma_points,
            "dnf_prob": dnf_prob,
            "quali_strength": float(quali_strength),
            "track_similarity": track_similarity,
            "upgrade_score": upgrade_score,
            "pit_perf": pit_perf,
        }

    with open(OUTFILE, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Wrote {OUTFILE}")
    for d, p in results.items():
        print(
            f"{d:16s} -> mu={p['mu_points']:.2f}, sigma={p['sigma_points']:.2f}, "
            f"DNF={p['dnf_prob']:.3f}"
        )


if __name__ == "__main__":
    main()
