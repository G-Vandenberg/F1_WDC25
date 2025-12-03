#!/usr/bin/env python3
"""
SCRIPT B — Monte Carlo for Abu Dhabi 2025 WDC.
Uses driver_params.json from Script A (v3 with engine_risk).
"""

import json
import numpy as np

PARAMS_FILE = "driver_params.json"

# Drivers still in mathematical WDC contention
TITLE_DRIVERS = ["Lando Norris", "Max Verstappen", "Oscar Piastri"]

# Standing entering Abu Dhabi — set these to your ground truth
BASE_POINTS = {
    "Lando Norris": 408,
    "Max Verstappen": 396,
    "Oscar Piastri": 392,
}

POINTS_TABLE = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1]
N_SIMS = 100_000


def print_title_summary(params: dict) -> None:
    """Print a quick sanity-check table for the title contenders."""
    print("Title Contender Parameter Summary:\n")
    header = (
        f"{'Driver':16s} "
        f"{'mu':>6s} "
        f"{'sigma':>6s} "
        f"{'DNF':>7s} "
        f"{'eng_risk':>8s} "
        f"{'q_strength':>10s} "
        f"{'track_sim':>10s}"
    )
    print(header)
    print("-" * len(header))

    for d in TITLE_DRIVERS:
        if d not in params:
            continue
        p = params[d]
        mu = p["mu_points"]
        sigma = p["sigma_points"]
        dnf = p["dnf_prob"]
        eng = p.get("engine_risk", 0.3)
        qs = p["quali_strength"]
        ts = p.get("track_similarity", 0.0)

        print(
            f"{d:16s} "
            f"{mu:6.2f} "
            f"{sigma:6.2f} "
            f"{dnf:7.3f} "
            f"{eng:8.3f} "
            f"{qs:10.3f} "
            f"{ts:10.3f}"
        )
    print()  # blank line after table


def main():
    with open(PARAMS_FILE, "r") as f:
        params = json.load(f)

    # Use ALL drivers from params as the race grid
    all_drivers = sorted(params.keys())

    # Sanity: filter TITLE_DRIVERS to ones actually present
    title_drivers = [d for d in TITLE_DRIVERS if d in params]

    # --- Print sanity-check summary ---
    print_title_summary(params)

    mu = {d: params[d]["mu_points"] for d in all_drivers}
    sigma = {d: params[d]["sigma_points"] for d in all_drivers}
    dnf_prob = {d: params[d]["dnf_prob"] for d in all_drivers}

    # Normalize quali strength so it's on a small scale
    qs_vals = [params[d]["quali_strength"] for d in all_drivers]
    qs_mean = sum(qs_vals) / len(qs_vals) if qs_vals else 1.0

    strength = {}
    for d in all_drivers:
        p = params[d]
        norm_qs = p["quali_strength"] / qs_mean if qs_mean > 0 else 1.0

        track_similarity = p.get("track_similarity", 0.0)
        engine_risk = p.get("engine_risk", 0.3)  # 0 low, 1 high

        # Positional “bonus”:
        # - Better quali_strength => higher score
        # - Better record at Abu-Dhabi-like tracks => higher score
        # - High engine risk gives a small performance nerf (reliability already in dnf_prob)
        strength[d] = (
            0.8 * (norm_qs - 1.0)
            + 1.5 * track_similarity
            - 0.3 * (engine_risk - 0.3)
        )

    rng = np.random.default_rng(seed=42)

    abu_win_counts = {d: 0 for d in title_drivers}
    wdc_counts = {d: 0 for d in title_drivers}

    for _ in range(N_SIMS):
        # Simulate performance score for every driver
        scores = {}
        for d in all_drivers:
            # DNF event -> effectively last
            if rng.random() < dnf_prob[d]:
                scores[d] = -999.0
            else:
                base_draw = rng.normal(mu[d], sigma[d])
                scores[d] = base_draw + strength[d]

        # Sort into race order (descending score)
        order = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)

        # Abu Dhabi win counts (only track for title contenders)
        winner = order[0]
        if winner in abu_win_counts:
            abu_win_counts[winner] += 1

        # Assign race points
        race_points = {d: 0 for d in all_drivers}
        for i, d in enumerate(order):
            if i < len(POINTS_TABLE):
                race_points[d] = POINTS_TABLE[i]

        # Final WDC points for contenders only
        final_points = {
            d: BASE_POINTS[d] + race_points.get(d, 0) for d in title_drivers
        }

        max_pts = max(final_points.values())
        contenders = [d for d, pts in final_points.items() if pts == max_pts]

        if len(contenders) == 1:
            wdc_counts[contenders[0]] += 1
        else:
            # Tie-breaker: higher mu_points over the season
            best_mu = None
            best_driver = None
            for d in contenders:
                if best_mu is None or mu[d] > best_mu:
                    best_mu = mu[d]
                    best_driver = d
            wdc_counts[best_driver] += 1

    print(f"Simulations: {N_SIMS}")
    print("\nAbu Dhabi Win Probability:")
    for d in title_drivers:
        print(f"  {d:16s}: {abu_win_counts[d] / N_SIMS:.3%}")

    print("\nWDC Probability after Abu Dhabi:")
    for d in title_drivers:
        print(f"  {d:16s}: {wdc_counts[d] / N_SIMS:.3%}")


if __name__ == "__main__":
    main()
