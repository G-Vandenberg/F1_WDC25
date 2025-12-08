#!/usr/bin/env python3
"""
SCRIPT A — MASTER PARAMS BUILDER (v3, engine usage -> DNF risk)

Inputs (required):
  - data/race_results_2025.csv
  - data/quali_results_2025.csv
  - data/track_features_2025.csv
  - data/weather_2025.csv

Inputs (optional but recommended):
  - data/engine_usage_abu_dhabi.csv

    Expected format (your current one):
    driver,team,ICE_used,TC_used,MGUH_used,MGUK_used,ES_used,CE_used,EX_used,notes

Output:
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
ENGINE_USAGE = DATA / "engine_usage_abu_dhabi.csv"

OUTFILE = "driver_params.json"

# Only use data up to Round 23 (Abu Dhabi race itself is Round 24)
MAX_ROUND_FOR_FORM = 23
# Decay rate for recency weighting; with the floor in exponential_weight below,
# the last 5–6 races carry ~60% of total weight.
RECENCY_LAMBDA = 0.25


def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def exponential_weight(rounds: pd.Series, lam: float, floor: float = 0.10) -> np.ndarray:
    """
    Recency weights with an exponential shape and a floor.

    Raw (unnormalized) form:
        w_raw = floor + (1 - floor) * exp(-lam * (max_r - round))

    - lam   controls how fast weights decay backwards in time
    - floor ensures early-season races still retain a non-trivial share

    Caller should still normalize with: w = w / w.sum().
    """
    max_r = rounds.max()
    base = np.exp(-lam * (max_r - rounds))
    w_raw = floor + (1.0 - floor) * base
    return w_raw


def build_engine_risk(df: pd.DataFrame) -> pd.DataFrame:
    """
    Turn component usage into a single engine_risk in [0,1] per driver.

    High-level idea:
      - Compute usage ratio per component = used / allocation_limit
      - Average across components for a base wear score
      - Nudge based on notes text (e.g. 'fresh', 'new spec', 'higher cumulative mileage')
    """

    # Approx current PU allocations (you already encoded these implicitly)
    limits = {
        "ICE_used": 4,
        "TC_used": 4,
        "MGUH_used": 4,
        "MGUK_used": 4,
        "ES_used": 2,
        "CE_used": 2,
        "EX_used": 8,
    }

    comp_cols = list(limits.keys())
    rows = []

    for _, row in df.iterrows():
        usage_ratios = []

        for col in comp_cols:
            if col not in row or pd.isna(row[col]):
                continue
            used = float(row[col])
            max_allowed = float(limits[col])

            # Allow a bit above 1 if they've gone over allocation, then clamp
            ratio = used / max_allowed
            ratio = max(0.0, min(ratio, 1.3))  # 0..1.3
            usage_ratios.append(ratio)

        if not usage_ratios:
            base_wear = 0.5  # fallback mid
        else:
            base_wear = float(np.mean(usage_ratios))  # ~0.8–1.1 in your data

        # Normalize base_wear roughly into 0..1 around a reference ~0.9:
        # wear_norm ~ 0 at 0.7, ~1 at 1.1
        wear_norm = (base_wear - 0.7) / 0.4
        wear_norm = float(np.clip(wear_norm, 0.0, 1.0))

        # Text-based tweaks
        note = str(row.get("notes", "")).lower()

        # Fresh / new spec / low mileage -> lower risk
        if "fresh" in note or "new spec" in note:
            wear_norm -= 0.15
        if "low mileage" in note:
            wear_norm -= 0.1

        # Higher cumulative mileage / high usage flags -> higher risk
        if "higher cumulative mileage" in note:
            wear_norm += 0.15
        if "high" in note and "usage" in note:
            wear_norm += 0.1

        wear_norm = float(np.clip(wear_norm, 0.0, 1.0))

        rows.append(
            {
                "driver": row["driver"],
                "engine_risk": wear_norm,
            }
        )

    return pd.DataFrame(rows)


def main():
    # --- Load core datasets ---
    race = load_csv(RACE)
    quali = load_csv(QUALI)
    track = load_csv(TRACK)
    weather = load_csv(WEATHER)

    # Optional engine usage data
    if ENGINE_USAGE.exists():
        eng_raw = load_csv(ENGINE_USAGE)
        eng_features = build_engine_risk(eng_raw)
    else:
        eng_features = pd.DataFrame(columns=["driver", "engine_risk"])

    # Restrict to rounds up to 23 (pre-Abu Dhabi race)
    race = race[race["round"] <= MAX_ROUND_FOR_FORM].copy()
    quali = quali[quali["round"] <= MAX_ROUND_FOR_FORM].copy()

    # --- Merge race-level features into one big DF ---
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

    # Ensure numeric, fill NA
    numeric_cols = [
        "points",
        "grid_position",
        "is_abudhabi_like",
        "air_temp",
        "track_temp",
        "humidity",
        "wind_speed",
        "is_dnf",
        "is_dsq",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    # --- Global means for normalization ---
    if "grid_position" in df.columns:
        global_quali_mean = df["grid_position"].replace(0, np.nan).mean()
        if np.isnan(global_quali_mean):
            global_quali_mean = 10.0
    else:
        global_quali_mean = 10.0

    if "is_abudhabi_like" in df.columns:
        global_track_sim_mean = df["is_abudhabi_like"].mean()
        if np.isnan(global_track_sim_mean):
            global_track_sim_mean = 0.0
    else:
        global_track_sim_mean = 0.0

    results = {}

    # Use *all* drivers present in the race data (handles full grid automatically)
    drivers = sorted(df["driver"].unique())

    for d in drivers:
        sub = df[df["driver"] == d].copy()
        if sub.empty:
            continue

        # Recency weights per race
        w = exponential_weight(sub["round"], RECENCY_LAMBDA)
        w = w / w.sum()

        # ---- Base pace from points (recency-weighted) ----
        pace_points = float((sub["points"] * w).sum())

        # ---- Qualifying strength ----
        if "grid_position" in sub.columns:
            avg_grid = float((sub["grid_position"] * w).sum())
        else:
            avg_grid = 0.0

        if avg_grid <= 0:
            avg_grid = global_quali_mean
        quali_strength = 1.0 / (avg_grid + 0.5)

        # Normalize quali vs global
        quali_factor = (quali_strength * (global_quali_mean + 0.5))

        # ---- Track similarity (Abu-Dhabi-like circuits) ----
        if "is_abudhabi_like" in sub.columns:
            track_similarity = float((sub["is_abudhabi_like"] * w).sum())
        else:
            track_similarity = 0.0

        # ---- Weather “chaos” factor ----
        if ("wind_speed" in sub.columns) and ("humidity" in sub.columns):
            variance_weather = float(
                (sub["wind_speed"] * 0.005 + sub["humidity"] * 0.002).mean()
            )
        else:
            variance_weather = 0.0

        # ---- Engine risk (0 low, 1 high) ----
        row_engine = eng_features[eng_features["driver"] == d]
        if not row_engine.empty:
            engine_risk = float(row_engine["engine_risk"].iloc[0])
        else:
            # If we don't have a row, assume moderate risk
            engine_risk = 0.3

        # ---- DNF / DSQ rates from history ----
        total_races = len(sub)
        dnf_events = float(sub.get("is_dnf", 0).sum() + sub.get("is_dsq", 0).sum())

        if total_races > 0:
            base_dnf_prob = (dnf_events + 0.3) / (total_races + 3.0)
        else:
            base_dnf_prob = 0.01

        # Engine risk scales DNF:
        # engine_risk = 0   -> factor ~0.9 (slightly safer)
        # engine_risk = 0.5 -> factor ~1.1
        # engine_risk = 1   -> factor ~1.3
        dnf_factor = 0.9 + 0.4 * engine_risk
        dnf_prob = base_dnf_prob * dnf_factor

        # Clamp to sane range
        dnf_prob = float(max(0.01, min(0.25, dnf_prob)))

        # ---- mu_points: calibrated combination ----
        mu = pace_points

        # Modest adjustments that *nudge* mu, not dominate it
        mu += 0.15 * pace_points * (quali_factor - 1.0)
        mu += 1.5 * (track_similarity - global_track_sim_mean)

        # Small debuff for high engine risk (they might run detuned / cautious)
        mu -= 1.5 * (engine_risk - 0.3)

        # Clamp to sane scoring range
        mu_points = float(max(0.0, min(30.0, mu)))

        # ---- sigma_points: variability from actual points + DNF risk ----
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
            "variance_weather": variance_weather,
            "engine_risk": engine_risk,
        }

    with open(OUTFILE, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Wrote {OUTFILE}")
    for d, p in results.items():
        print(
            f"{d:16s} -> mu={p['mu_points']:.2f}, "
            f"sigma={p['sigma_points']:.2f}, DNF={p['dnf_prob']:.3f}, "
            f"eng_risk={p['engine_risk']:.2f}"
        )


if __name__ == "__main__":
    main()
