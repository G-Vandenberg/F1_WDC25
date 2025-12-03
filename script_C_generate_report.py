#!/usr/bin/env python3
"""
SCRIPT C — Generate research-style PDF report for F1 WDC 2025 model.

Requires:
  - data/race_results_2025.csv
  - driver_params.json
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

RACE_RESULTS_FILE = DATA_DIR / "race_results_2025.csv"
PARAMS_FILE = ROOT / "driver_params.json"
OUTPUT_PDF = ROOT / "F1_WDC25_Report.pdf"

TITLE_DRIVERS = ["Lando Norris", "Max Verstappen", "Oscar Piastri"]
OTHER_DRIVERS = ["George Russell", "Kimi Antonelli", "Charles Leclerc", "Carlos Sainz"]
ALL_DRIVERS = TITLE_DRIVERS + OTHER_DRIVERS

POINTS_TABLE = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1]

BASE_POINTS = {
    "Lando Norris": 408,
    "Max Verstappen": 396,
    "Oscar Piastri": 392,
}

N_SIMS = 50_000  # smaller for speed in report; Script B can stay at 100k


def load_data():
    race = pd.read_csv(RACE_RESULTS_FILE)
    with open(PARAMS_FILE, "r") as f:
        params = json.load(f)
    return race, params


def compute_base_standings(race: pd.DataFrame):
    # only rounds 1–23
    pre_abu = race[race["round"] <= 23]
    standings = pre_abu.groupby("driver")["points"].sum().to_dict()
    # sanity check vs BASE_POINTS
    for d in TITLE_DRIVERS:
        if d in standings:
            if standings[d] != BASE_POINTS[d]:
                print(f"[WARN] {d} points from CSV = {standings[d]}, BASE_POINTS = {BASE_POINTS[d]}")
    return {d: BASE_POINTS[d] for d in TITLE_DRIVERS}


def build_season_points_timeseries(race: pd.DataFrame):
    pre_abu = race[race["round"] <= 23]
    result = {}
    for d in TITLE_DRIVERS:
        sub = pre_abu[pre_abu["driver"] == d].sort_values("round")
        rounds = sub["round"].values
        cum_points = sub["points"].cumsum().values
        result[d] = (rounds, cum_points)
    return result


def simulate_abu_from_params(params, base_points, n_sims=N_SIMS, seed=123):
    mu = {d: params[d]["mu_points"] for d in ALL_DRIVERS}
    sigma = {d: params[d]["sigma_points"] for d in ALL_DRIVERS}
    dnf_prob = {d: params[d]["dnf_prob"] for d in ALL_DRIVERS}

    qs_vals = [params[d]["quali_strength"] for d in ALL_DRIVERS]
    qs_mean = sum(qs_vals) / len(qs_vals)
    strength = {}
    for d in ALL_DRIVERS:
        p = params[d]
        norm_qs = p["quali_strength"] / qs_mean if qs_mean > 0 else 1.0
        strength[d] = (
            0.8 * (norm_qs - 1.0)
            + 1.5 * p["track_similarity"]
            + 1.5 * p["upgrade_score"]
            + 1.0 * p["pit_perf"]
        )

    rng = np.random.default_rng(seed)

    abu_win_counts = {d: 0 for d in TITLE_DRIVERS}
    wdc_counts = {d: 0 for d in TITLE_DRIVERS}

    for _ in range(n_sims):
        scores = {}
        for d in ALL_DRIVERS:
            if rng.random() < dnf_prob[d]:
                scores[d] = -999.0
            else:
                base_draw = rng.normal(mu[d], sigma[d])
                scores[d] = base_draw + strength[d]

        order = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)

        if order[0] in abu_win_counts:
            abu_win_counts[order[0]] += 1

        race_points = {d: 0 for d in ALL_DRIVERS}
        for i, drv in enumerate(order):
            if i < len(POINTS_TABLE):
                race_points[drv] = POINTS_TABLE[i]

        final_points = {
            d: base_points[d] + race_points.get(d, 0) for d in TITLE_DRIVERS
        }

        max_pts = max(final_points.values())
        contenders = [d for d, pts in final_points.items() if pts == max_pts]

        if len(contenders) == 1:
            wdc_counts[contenders[0]] += 1
        else:
            best_mu = None
            winner = None
            for d in contenders:
                if best_mu is None or mu[d] > best_mu:
                    best_mu = mu[d]
                    winner = d
            wdc_counts[winner] += 1

    abu_win_probs = {d: abu_win_counts[d] / n_sims for d in TITLE_DRIVERS}
    wdc_probs = {d: wdc_counts[d] / n_sims for d in TITLE_DRIVERS}
    return abu_win_probs, wdc_probs


# --------- PLOTTING / PAGES ---------


def title_page(pdf, base_points, abu_win_probs, wdc_probs):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.clf()
    plt.axis("off")

    fig.text(
        0.5,
        0.9,
        "F1 2025 World Drivers’ Championship\nAbu Dhabi Decider — Model Summary",
        ha="center",
        va="top",
        fontsize=18,
        weight="bold",
    )

    y = 0.8
    line_height = 0.03

    fig.text(0.1, y, "Standing entering Abu Dhabi (Round 24):", fontsize=12, weight="bold")
    y -= line_height
    for d in TITLE_DRIVERS:
        fig.text(0.12, y, f"{d}: {base_points[d]} pts", fontsize=11)
        y -= line_height

    y -= line_height

    fig.text(0.1, y, "Abu Dhabi race win probability:", fontsize=12, weight="bold")
    y -= line_height
    for d in TITLE_DRIVERS:
        fig.text(0.12, y, f"{d}: {abu_win_probs[d]:.1%}", fontsize=11)
        y -= line_height

    y -= line_height

    fig.text(0.1, y, "World Drivers’ Championship probability:", fontsize=12, weight="bold")
    y -= line_height
    for d in TITLE_DRIVERS:
        fig.text(0.12, y, f"{d}: {wdc_probs[d]:.1%}", fontsize=11)
        y -= line_height

    y -= 2 * line_height

    bullet_text = [
        "Model inputs:",
        "• Full-season race results (Rounds 1–23)",
        "• Qualifying performance",
        "• Track similarity to Abu Dhabi",
        "• Weather conditions",
        "• Team pit stop performance",
        "• Car upgrade packages",
        "",
        "Outcome is estimated via Monte Carlo simulation of the Abu Dhabi Grand Prix,",
        "sampling race performance from each driver’s calibrated points distribution.",
    ]
    fig.text(0.1, y, "\n".join(bullet_text), fontsize=10, va="top")

    pdf.savefig(fig)
    plt.close(fig)


def data_overview_page(pdf, race, params):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.clf()
    plt.axis("off")

    fig.text(0.5, 0.95, "Data and Parameter Overview", ha="center", va="top", fontsize=16, weight="bold")

    total_races = race["round"].nunique()
    total_rows = len(race)

    y = 0.9
    line = 0.03

    fig.text(0.1, y, f"Race data:", fontsize=12, weight="bold")
    y -= line
    fig.text(0.12, y, f"Rounds modeled: {total_races} (1–23)", fontsize=11)
    y -= line
    fig.text(0.12, y, f"Rows in race_results_2025.csv: {total_rows}", fontsize=11)
    y -= 2 * line

    fig.text(0.1, y, "Per-driver parameters from Script A:", fontsize=12, weight="bold")
    y -= line

    for d in ALL_DRIVERS:
        p = params[d]
        line_txt = (
            f"{d}: μ={p['mu_points']:.2f}, σ={p['sigma_points']:.2f}, "
            f"DNF={p['dnf_prob']:.3f}, quali={p['quali_strength']:.3f}, "
            f"track_sim={p['track_similarity']:.3f}, upgrades={p['upgrade_score']:.3f}, "
            f"pit_perf={p['pit_perf']:.3f}"
        )
        fig.text(0.12, y, line_txt, fontsize=9)
        y -= line
        if y < 0.1:
            break  # don’t overflow; this is just an overview

    pdf.savefig(fig)
    plt.close(fig)


def season_points_page(pdf, ts_data):
    fig, ax = plt.subplots(figsize=(8.27, 5.5))

    for d, (rds, cps) in ts_data.items():
        ax.plot(rds, cps, marker="o", label=d)

    ax.set_title("Cumulative Points over 2025 Season (Rounds 1–23)")
    ax.set_xlabel("Round")
    ax.set_ylabel("Cumulative points")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()

    pdf.savefig(fig)
    plt.close(fig)


def params_plots_page(pdf, params):
    drivers = ALL_DRIVERS
    x = np.arange(len(drivers))

    # mu/sigma
    fig, ax = plt.subplots(figsize=(8.27, 5.5))
    mu_vals = [params[d]["mu_points"] for d in drivers]
    sigma_vals = [params[d]["sigma_points"] for d in drivers]

    ax.bar(x, mu_vals, yerr=sigma_vals, capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels(drivers, rotation=45, ha="right")
    ax.set_title("Expected Abu Dhabi Points (μ) with Volatility (σ)")
    ax.set_ylabel("Expected points")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    pdf.savefig(fig)
    plt.close(fig)

    # DNF probability
    fig, ax = plt.subplots(figsize=(8.27, 5.5))
    dnf_vals = [params[d]["dnf_prob"] for d in drivers]
    ax.bar(x, dnf_vals)
    ax.set_xticks(x)
    ax.set_xticklabels(drivers, rotation=45, ha="right")
    ax.set_title("Per-driver DNF Probability (Abu Dhabi)")
    ax.set_ylabel("DNF probability")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    pdf.savefig(fig)
    plt.close(fig)


def outcome_plots_page(pdf, abu_win_probs, wdc_probs):
    drivers = TITLE_DRIVERS
    x = np.arange(len(drivers))

    # Abu Dhabi win probs
    fig, ax = plt.subplots(figsize=(8.27, 5.0))
    win_vals = [abu_win_probs[d] for d in drivers]
    ax.bar(x, win_vals)
    ax.set_xticks(x)
    ax.set_xticklabels(drivers, rotation=45, ha="right")
    ax.set_title("Abu Dhabi 2025 — Race Win Probability")
    ax.set_ylabel("Probability")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for i, v in enumerate(win_vals):
        ax.text(i, v + 0.005, f"{v:.1%}", ha="center", va="bottom", fontsize=9)

    pdf.savefig(fig)
    plt.close(fig)

    # WDC probs
    fig, ax = plt.subplots(figsize=(8.27, 5.0))
    wdc_vals = [wdc_probs[d] for d in drivers]
    ax.bar(x, wdc_vals)
    ax.set_xticks(x)
    ax.set_xticklabels(drivers, rotation=45, ha="right")
    ax.set_title("World Drivers’ Championship — Title Probability")
    ax.set_ylabel("Probability")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for i, v in enumerate(wdc_vals):
        ax.text(i, v + 0.005, f"{v:.1%}", ha="center", va="bottom", fontsize=9)

    pdf.savefig(fig)
    plt.close(fig)


def main():
    race, params = load_data()
    base_points = compute_base_standings(race)
    ts_data = build_season_points_timeseries(race)
    abu_win_probs, wdc_probs = simulate_abu_from_params(params, base_points)

    with PdfPages(OUTPUT_PDF) as pdf:
        title_page(pdf, base_points, abu_win_probs, wdc_probs)
        data_overview_page(pdf, race, params)
        season_points_page(pdf, ts_data)
        params_plots_page(pdf, params)
        outcome_plots_page(pdf, abu_win_probs, wdc_probs)

    print(f"Report written to: {OUTPUT_PDF}")


if __name__ == "__main__":
    main()
