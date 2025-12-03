#!/usr/bin/env python3
"""
SCRIPT B — Monte Carlo for Abu Dhabi 2025 WDC.
Uses driver_params.json from Script A.
"""

import json
import numpy as np

PARAMS_FILE = "driver_params.json"

TITLE_DRIVERS = ["Lando Norris", "Max Verstappen", "Oscar Piastri"]
OTHER_DRIVERS = ["George Russell", "Kimi Antonelli", "Charles Leclerc", "Carlos Sainz"]
DRIVERS = TITLE_DRIVERS + OTHER_DRIVERS

# Standing entering Abu Dhabi — set these to your ground truth
BASE_POINTS = {
    "Lando Norris": 408,
    "Max Verstappen": 396,
    "Oscar Piastri": 392,
}

POINTS_TABLE = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1]
N_SIMS = 100_000


def main():
    with open(PARAMS_FILE, "r") as f:
        params = json.load(f)

    mu = {d: params[d]["mu_points"] for d in DRIVERS}
    sigma = {d: params[d]["sigma_points"] for d in DRIVERS}
    dnf_prob = {d: params[d]["dnf_prob"] for d in DRIVERS}

    # Normalize quali strength so it's on a small scale
    qs_vals = [params[d]["quali_strength"] for d in DRIVERS]
    qs_mean = sum(qs_vals) / len(qs_vals)
    strength = {}
    for d in DRIVERS:
        p = params[d]
        norm_qs = p["quali_strength"] / qs_mean if qs_mean > 0 else 1.0
        strength[d] = (
            0.8 * (norm_qs - 1.0)
            + 1.5 * p["track_similarity"]
            + 1.5 * p["upgrade_score"]
            + 1.0 * p["pit_perf"]
        )

    rng = np.random.default_rng(seed=42)

    abu_win_counts = {d: 0 for d in TITLE_DRIVERS}
    wdc_counts = {d: 0 for d in TITLE_DRIVERS}

    for _ in range(N_SIMS):
        # Simulate performance score
        scores = {}
        for d in DRIVERS:
            if rng.random() < dnf_prob[d]:
                scores[d] = -999.0
            else:
                base_draw = rng.normal(mu[d], sigma[d])
                scores[d] = base_draw + strength[d]

        # Sort into race order
        order = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)

        if order[0] in abu_win_counts:
            abu_win_counts[order[0]] += 1

        race_points = {d: 0 for d in DRIVERS}
        for i, d in enumerate(order):
            if i < len(POINTS_TABLE):
                race_points[d] = POINTS_TABLE[i]

        final_points = {
            d: BASE_POINTS[d] + race_points.get(d, 0) for d in TITLE_DRIVERS
        }

        max_pts = max(final_points.values())
        contenders = [d for d, pts in final_points.items() if pts == max_pts]

        if len(contenders) == 1:
            wdc_counts[contenders[0]] += 1
        else:
            # Tie-breaker: higher mu_points
            best_mu = None
            winner = None
            for d in contenders:
                if best_mu is None or mu[d] > best_mu:
                    best_mu = mu[d]
                    winner = d
            wdc_counts[winner] += 1

    print(f"Simulations: {N_SIMS}")
    print("\nAbu Dhabi Win Probability:")
    for d in TITLE_DRIVERS:
        print(f"  {d:16s}: {abu_win_counts[d] / N_SIMS:.3%}")

    print("\nWDC Probability after Abu Dhabi:")
    for d in TITLE_DRIVERS:
        print(f"  {d:16s}: {wdc_counts[d] / N_SIMS:.3%}")


if __name__ == "__main__":
    main()
