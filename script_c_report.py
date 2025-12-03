#!/usr/bin/env python3
"""
SCRIPT C — Generate research-style PDF report for F1 WDC 2025 model.

Inputs:
  - data/race_results_2025.csv
  - driver_params.json           (from Script A v3)

Output:
  - F1_WDC25_Report.pdf

Structure:
  1. Executive summary & key probabilities
  2. Methodology, assumptions, and weighting
  3. Data and parameter overview
  4. Season points trajectories (Rounds 1–23)
  5. Title contender parameter matrix (Script A outputs)
  6. Parameter plots (μ, σ, DNF) across the grid
  7. Finishing-position distributions for the 3 contenders
  8. Abu Dhabi outcome probabilities and interpretation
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

# Drivers still mathematically in title contention
TITLE_DRIVERS = ["Lando Norris", "Max Verstappen", "Oscar Piastri"]

POINTS_TABLE = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1]

# Standing entering Abu Dhabi — these should match official standings
BASE_POINTS = {
    "Lando Norris": 408,
    "Max Verstappen": 396,
    "Oscar Piastri": 392,
}

# Smaller N for report generation (Script B can stay at 100k+)
N_SIMS = 50_000


# --------- DATA & SIMULATION ---------


def load_data():
    race = pd.read_csv(RACE_RESULTS_FILE)
    with open(PARAMS_FILE, "r") as f:
        params = json.load(f)
    return race, params


def compute_base_standings(race: pd.DataFrame):
    """
    Compute points from rounds 1–23 for sanity, but trust BASE_POINTS
    as the authoritative pre-Abu Dhabi standings.
    """
    pre_abu = race[race["round"] <= 23]
    standings = pre_abu.groupby("driver")["points"].sum().to_dict()
    for d in TITLE_DRIVERS:
        if d in standings:
            csv_pts = standings[d]
            if csv_pts != BASE_POINTS[d]:
                print(
                    f"[WARN] {d} points from CSV = {csv_pts}, "
                    f"BASE_POINTS = {BASE_POINTS[d]}"
                )
    return {d: BASE_POINTS[d] for d in TITLE_DRIVERS}


def build_season_points_timeseries(race: pd.DataFrame):
    """
    Build cumulative points trajectories for the title contenders over rounds 1–23.
    """
    pre_abu = race[race["round"] <= 23]
    result = {}
    for d in TITLE_DRIVERS:
        sub = pre_abu[pre_abu["driver"] == d].sort_values("round")
        rounds = sub["round"].values
        cum_points = sub["points"].cumsum().values
        result[d] = (rounds, cum_points)
    return result


def simulate_abu_from_params(params, base_points, n_sims=N_SIMS, seed=123):
    """
    Monte Carlo simulation of the Abu Dhabi Grand Prix using the calibrated
    per-driver parameters from Script A.

    Returns:
      - abu_win_probs: P(win Abu Dhabi) for each title contender
      - wdc_probs:     P(win WDC after Abu Dhabi) for each title contender
      - pos_stats:     per-contender finishing stats:
                       {driver: {"mean_pos", "podium_prob", "top10_prob"}}
      - pos_hist:      per-contender histogram of finishing positions:
                       {driver: np.array(counts for positions 1..N)}
    """
    all_drivers = sorted(params.keys())

    # Extract key parameters
    mu = {d: params[d]["mu_points"] for d in all_drivers}
    sigma = {d: params[d]["sigma_points"] for d in all_drivers}
    dnf_prob = {d: params[d]["dnf_prob"] for d in all_drivers}

    # Normalized qualifying strength
    qs_vals = [params[d]["quali_strength"] for d in all_drivers]
    qs_mean = sum(qs_vals) / len(qs_vals) if qs_vals else 1.0

    strength = {}
    for d in all_drivers:
        p = params[d]
        norm_qs = p["quali_strength"] / qs_mean if qs_mean > 0 else 1.0
        track_similarity = p.get("track_similarity", 0.0)
        engine_risk = p.get("engine_risk", 0.3)  # 0 low, 1 high

        # Positional adjustment:
        # - Better quali_strength => higher score
        # - Better record at Abu-Dhabi-like tracks => higher score
        # - High engine risk => small performance nerf
        strength[d] = (
            0.8 * (norm_qs - 1.0)
            + 1.5 * track_similarity
            - 0.3 * (engine_risk - 0.3)
        )

    rng = np.random.default_rng(seed)

    abu_win_counts = {d: 0 for d in TITLE_DRIVERS}
    wdc_counts = {d: 0 for d in TITLE_DRIVERS}

    # Finishing stats for title contenders
    pos_sum = {d: 0.0 for d in TITLE_DRIVERS}
    podium_counts = {d: 0 for d in TITLE_DRIVERS}
    top10_counts = {d: 0 for d in TITLE_DRIVERS}

    # Histograms of finishing positions (1..len(all_drivers))
    max_pos = len(all_drivers)
    pos_hist = {d: np.zeros(max_pos, dtype=int) for d in TITLE_DRIVERS}

    for _ in range(n_sims):
        scores = {}
        for d in all_drivers:
            # Reliability event: DNF -> effectively last
            if rng.random() < dnf_prob[d]:
                scores[d] = -999.0
            else:
                base_draw = rng.normal(mu[d], sigma[d])
                scores[d] = base_draw + strength[d]

        # Race order: descending by performance score
        order = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)

        # Abu Dhabi win
        winner = order[0]
        if winner in abu_win_counts:
            abu_win_counts[winner] += 1

        # Assign race points
        race_points = {d: 0 for d in all_drivers}
        for i, drv in enumerate(order):
            if i < len(POINTS_TABLE):
                race_points[drv] = POINTS_TABLE[i]

        # WDC outcome (title contenders only)
        final_points = {
            d: base_points[d] + race_points.get(d, 0) for d in TITLE_DRIVERS
        }

        max_pts = max(final_points.values())
        contenders = [d for d, pts in final_points.items() if pts == max_pts]

        if len(contenders) == 1:
            wdc_counts[contenders[0]] += 1
        else:
            # Tie-breaker: higher μ (seasonal expected points)
            best_mu = None
            best_driver = None
            for d in contenders:
                if best_mu is None or mu[d] > best_mu:
                    best_mu = mu[d]
                    best_driver = d
            wdc_counts[best_driver] += 1

        # Finishing stats and histograms for title contenders
        for d in TITLE_DRIVERS:
            if d not in order:
                continue
            pos = order.index(d) + 1  # 1-based finishing position
            pos_sum[d] += pos
            pos_hist[d][pos - 1] += 1
            if pos <= 3:
                podium_counts[d] += 1
            if pos <= 10:
                top10_counts[d] += 1

    abu_win_probs = {d: abu_win_counts[d] / n_sims for d in TITLE_DRIVERS}
    wdc_probs = {d: wdc_counts[d] / n_sims for d in TITLE_DRIVERS}

    pos_stats = {}
    for d in TITLE_DRIVERS:
        pos_stats[d] = {
            "mean_pos": pos_sum[d] / n_sims,
            "podium_prob": podium_counts[d] / n_sims,
            "top10_prob": top10_counts[d] / n_sims,
        }

    return abu_win_probs, wdc_probs, pos_stats, pos_hist


# --------- PLOTTING / PAGES ---------


def title_page(pdf, base_points, abu_win_probs, wdc_probs):
    fig = plt.figure(figsize=(8.27, 11.69))  # A4 portrait
    fig.clf()
    plt.axis("off")

    fig.text(
        0.5,
        0.9,
        "F1 2025 World Drivers’ Championship\nAbu Dhabi Decider — Quantitative Outlook",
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

    fig.text(0.1, y, "Abu Dhabi race win probability (model):", fontsize=12, weight="bold")
    y -= line_height
    for d in TITLE_DRIVERS:
        fig.text(0.12, y, f"{d}: {abu_win_probs[d]:.1%}", fontsize=11)
        y -= line_height

    y -= line_height

    fig.text(0.1, y, "World Drivers’ Championship probability (post-race):", fontsize=12, weight="bold")
    y -= line_height
    for d in TITLE_DRIVERS:
        fig.text(0.12, y, f"{d}: {wdc_probs[d]:.1%}", fontsize=11)
        y -= line_height

    y -= 2 * line_height

    bullet_text = [
        "This report summarizes a Monte Carlo-based assessment of the 2025 F1 World Drivers’ Championship",
        "decider in Abu Dhabi. The model combines full-season race results (Rounds 1–23) with driver-level",
        "parameters for pace, volatility, reliability, and circuit similarity to estimate the distribution of",
        "outcomes for the Abu Dhabi Grand Prix and the resulting title probabilities.",
    ]
    fig.text(0.1, y, "\n".join(bullet_text), fontsize=10, va="top")

    pdf.savefig(fig)
    plt.close(fig)


def methodology_page(pdf):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.clf()
    plt.axis("off")

    fig.text(
        0.5,
        0.95,
        "Methodology, Assumptions, and Weighting",
        ha="center",
        va="top",
        fontsize=16,
        weight="bold",
    )

    y = 0.9
    lh = 0.03

    # Objective
    fig.text(0.1, y, "Objective", fontsize=12, weight="bold")
    y -= lh
    obj_lines = [
        "Estimate the distribution of possible Abu Dhabi race results and resulting WDC standings,",
        "conditional on performance observed over Rounds 1–23.",
    ]
    fig.text(0.12, y, "\n".join(obj_lines), fontsize=10, va="top")
    y -= lh * (len(obj_lines) + 1)

    # Data
    fig.text(0.1, y, "Data Inputs", fontsize=12, weight="bold")
    y -= lh
    data_lines = [
        "• Race classification (Rounds 1–23): finishing position, points, DNF/DSQ",
        "• Qualifying results: grid position and Q3 participation",
        "• Track features: similarity index to Yas Marina Circuit",
        "• Weather descriptors: wind speed and humidity as proxies for race volatility",
        "• Power unit usage: ICE, TC, MGU-H/K, ES, CE, EX summarized into an engine risk score",
    ]
    fig.text(0.12, y, "\n".join(data_lines), fontsize=10, va="top")
    y -= lh * (len(data_lines) + 1)

    # Driver parameterization
    fig.text(0.1, y, "Driver Parameterization (Script A)", fontsize=12, weight="bold")
    y -= lh
    param_lines = [
        "Each driver is summarized by:",
        "• μ_points — recency-weighted expected points in an Abu Dhabi-like race",
        "• σ_points — volatility of race outcomes around μ_points",
        "• DNF probability — non-finish risk, increased for higher engine risk",
        "• Qualifying strength — normalized inverse grid position",
        "• Track similarity — performance on Yas Marina-like circuits",
        "• Engine risk — normalized measure of power unit wear",
    ]
    fig.text(0.12, y, "\n".join(param_lines), fontsize=10, va="top")
    y -= lh * (len(param_lines) + 1)

    # Weighting
    fig.text(0.1, y, "Key Modeling Weights (Approximate Influence)", fontsize=12, weight="bold")
    y -= lh
    weight_lines = [
        "• μ_points: core performance driver (≈ 60% of score influence)",
        "• σ_points and DNF probability: volatility and reliability (≈ 20–25%)",
        "• Qualifying strength + track similarity: grid and circuit effects (≈ 10–15%)",
        "• Engine risk: small but meaningful effect via DNF scaling and minor pace penalty (≈ 5–10%)",
    ]
    fig.text(0.12, y, "\n".join(weight_lines), fontsize=10, va="top")
    y -= lh * (len(weight_lines) + 1)

    # Simulation framework
    fig.text(0.1, y, "Simulation Framework (Scripts B/C)", fontsize=12, weight="bold")
    y -= lh
    sim_lines = [
        "• Recency weights: w_round = exp(-λ · (R_max − round)), with λ = 0.25.",
        "• μ_points is adjusted by qualifying strength, track similarity, and engine risk.",
        "• DNF probability is Laplace-smoothed and scaled by engine risk, then clipped to 1–25%.",
        "• Abu Dhabi performance score per driver:",
        "    score = Normal(μ_points, σ_points) + strength_adjustment,",
        "    where strength_adjustment = 0.8 × (normalized quali − 1)",
        "                              + 1.5 × track_similarity",
        "                              − 0.3 × (engine_risk − 0.3).",
        "• Drivers are ranked by score, points are allocated, and WDC outcomes are recorded.",
    ]
    fig.text(0.12, y, "\n".join(sim_lines), fontsize=10, va="top")

    pdf.savefig(fig)
    plt.close(fig)


def data_overview_page(pdf, race, params):
    all_drivers = sorted(params.keys())
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.clf()
    plt.axis("off")

    fig.text(
        0.5,
        0.95,
        "Data and Parameter Overview",
        ha="center",
        va="top",
        fontsize=16,
        weight="bold",
    )

    total_races = race["round"].nunique()
    total_rows = len(race)
    unique_drivers = race["driver"].nunique()

    y = 0.9
    lh = 0.03

    fig.text(0.1, y, "Race dataset:", fontsize=12, weight="bold")
    y -= lh
    fig.text(0.12, y, f"Rounds modeled: {total_races} (1–23)", fontsize=11)
    y -= lh
    fig.text(0.12, y, f"Total race entries: {total_rows}", fontsize=11)
    y -= lh
    fig.text(0.12, y, f"Distinct drivers: {unique_drivers}", fontsize=11)
    y -= 2 * lh

    fig.text(0.1, y, "Calibrated parameters for title contenders:", fontsize=12, weight="bold")
    y -= lh

    header = (
        f"{'Driver':16s} "
        f"{'μ':>6s} "
        f"{'σ':>6s} "
        f"{'DNF':>7s} "
        f"{'eng_risk':>8s} "
        f"{'q_strength':>10s} "
        f"{'track_sim':>10s}"
    )
    fig.text(0.12, y, header, fontsize=9, family="monospace")
    y -= lh
    fig.text(0.12, y, "-" * len(header), fontsize=9, family="monospace")
    y -= lh

    for d in TITLE_DRIVERS:
        if d not in params:
            continue
        p = params[d]
        line_txt = (
            f"{d:16s} "
            f"{p['mu_points']:6.2f} "
            f"{p['sigma_points']:6.2f} "
            f"{p['dnf_prob']:7.3f} "
            f"{p.get('engine_risk', 0.3):8.3f} "
            f"{p['quali_strength']:10.3f} "
            f"{p.get('track_similarity', 0.0):10.3f}"
        )
        fig.text(0.12, y, line_txt, fontsize=9, family="monospace")
        y -= lh

    y -= 2 * lh

    fig.text(0.1, y, "Grid-wide parameter ranges (all drivers):", fontsize=12, weight="bold")
    y -= lh

    mu_vals = np.array([params[d]["mu_points"] for d in all_drivers])
    sigma_vals = np.array([params[d]["sigma_points"] for d in all_drivers])
    dnf_vals = np.array([params[d]["dnf_prob"] for d in all_drivers])

    summary_lines = [
        f"• μ_points:       min {mu_vals.min():.2f}, median {np.median(mu_vals):.2f}, max {mu_vals.max():.2f}",
        f"• σ_points:       min {sigma_vals.min():.2f}, median {np.median(sigma_vals):.2f}, max {sigma_vals.max():.2f}",
        f"• DNF probability: min {dnf_vals.min():.3f}, median {np.median(dnf_vals):.3f}, max {dnf_vals.max():.3f}",
    ]
    fig.text(0.12, y, "\n".join(summary_lines), fontsize=10, va="top")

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


def contender_matrix_page(pdf, params, base_points):
    """
    Matrix with 3 drivers on Y and key Script A variables on X,
    plus a brief explanation + approximate weight per variable.
    """
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.clf()
    plt.axis("off")

    fig.text(
        0.5,
        0.95,
        "Title Contender Parameters — Matrix View",
        ha="center",
        va="top",
        fontsize=16,
        weight="bold",
    )

    y = 0.9
    lh = 0.03

    fig.text(0.1, y, "Variable definitions and approximate weights:", fontsize=12, weight="bold")
    y -= lh
    var_lines = [
        "• Pre-AD points: official standings entering Abu Dhabi (anchor for WDC maths)",
        "• μ (expected pts): baseline Abu Dhabi-like race expectation (primary driver, ~60%)",
        "• σ (volatility): spread around μ; higher values mean more upside/downside (~15–20%)",
        "• DNF prob: modeled non-finish probability, including engine risk effects (~10–15%)",
        "• Engine risk: relative PU wear; mainly affects DNF scaling and a small pace penalty (~5–10%)",
        "• Quali strength: relative grid performance vs. field (~5–10%, via strength adjustment)",
        "• Track sim: performance on Yas Marina-like circuits (~5–10%, via μ and strength adjustment)",
    ]
    fig.text(0.12, y, "\n".join(var_lines), fontsize=9, va="top")
    y -= lh * (len(var_lines) + 1)

    # Table with drivers on rows and variables on columns
    trio = [d for d in TITLE_DRIVERS if d in params]

    col_labels = [
        "Driver",
        "Pre-AD pts",
        "μ (exp pts)",
        "σ (vol)",
        "DNF prob",
        "Engine risk",
        "Quali str.",
        "Track sim",
    ]

    cell_text = []
    for d in trio:
        p = params[d]
        row = [
            d,
            f"{base_points[d]:.0f}",
            f"{p['mu_points']:.2f}",
            f"{p['sigma_points']:.2f}",
            f"{p['dnf_prob']:.3f}",
            f"{p.get('engine_risk', 0.3):.2f}",
            f"{p['quali_strength']:.3f}",
            f"{p.get('track_similarity', 0.0):.3f}",
        ]
        cell_text.append(row)

    # Create table
    ax = fig.add_axes([0.05, 0.05, 0.9, 0.45])
    ax.axis("off")
    table = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.3)

    pdf.savefig(fig)
    plt.close(fig)


def params_plots_page(pdf, params):
    all_drivers = sorted(params.keys())
    x = np.arange(len(all_drivers))

    # μ / σ bar plot
    fig, ax = plt.subplots(figsize=(8.27, 5.5))
    mu_vals = [params[d]["mu_points"] for d in all_drivers]
    sigma_vals = [params[d]["sigma_points"] for d in all_drivers]

    ax.bar(x, mu_vals, yerr=sigma_vals, capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels(all_drivers, rotation=45, ha="right")
    ax.set_title("Expected Abu Dhabi Points (μ) with Volatility (σ)")
    ax.set_ylabel("Expected points")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    pdf.savefig(fig)
    plt.close(fig)

    # DNF probability bar plot
    fig, ax = plt.subplots(figsize=(8.27, 5.5))
    dnf_vals = [params[d]["dnf_prob"] for d in all_drivers]
    ax.bar(x, dnf_vals)
    ax.set_xticks(x)
    ax.set_xticklabels(all_drivers, rotation=45, ha="right")
    ax.set_title("Per-driver DNF Probability (Abu Dhabi)")
    ax.set_ylabel("DNF probability")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    pdf.savefig(fig)
    plt.close(fig)


def finishing_distribution_page(pdf, pos_hist):
    """
    For each of the three contenders, plot the histogram of finishing positions
    across all simulations. 3 stacked charts on a single page.
    """
    drivers = [d for d in TITLE_DRIVERS if d in pos_hist]
    n = len(drivers)
    if n == 0:
        return

    max_pos = max(len(v) for v in pos_hist.values())
    positions = np.arange(1, max_pos + 1)

    fig, axes = plt.subplots(n, 1, figsize=(8.27, 10), sharex=True)
    if n == 1:
        axes = [axes]

    for i, d in enumerate(drivers):
        ax = axes[i]
        counts = pos_hist[d]
        # Pad if needed
        if len(counts) < max_pos:
            counts = np.pad(counts, (0, max_pos - len(counts)))
        ax.bar(positions, counts)
        ax.set_ylabel("Count")
        ax.set_title(f"{d} — Finishing Position Distribution")
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    axes[-1].set_xlabel("Finishing position")

    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    pdf.savefig(fig)
    plt.close(fig)


def outcome_plots_page(pdf, abu_win_probs, wdc_probs, pos_stats):
    drivers = TITLE_DRIVERS
    x = np.arange(len(drivers))

    # Abu Dhabi win probabilities
    fig, ax = plt.subplots(figsize=(8.27, 5.0))
    win_vals = [abu_win_probs[d] for d in drivers]
    ax.bar(x, win_vals)
    ax.set_xticks(x)
    ax.set_xticklabels(drivers, rotation=45, ha="right")
    ax.set_title("Abu Dhabi 2025 — Race Win Probability (Model)")
    ax.set_ylabel("Probability")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for i, v in enumerate(win_vals):
        ax.text(i, v + 0.005, f"{v:.1%}", ha="center", va="bottom", fontsize=9)

    pdf.savefig(fig)
    plt.close(fig)

    # WDC probabilities + concise summary
    fig, ax = plt.subplots(figsize=(8.27, 5.5))
    wdc_vals = [wdc_probs[d] for d in drivers]
    ax.bar(x, wdc_vals)
    ax.set_xticks(x)
    ax.set_xticklabels(drivers, rotation=45, ha="right")
    ax.set_title("World Drivers’ Championship — Title Probability (Post-Abu Dhabi)")
    ax.set_ylabel("Probability")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for i, v in enumerate(wdc_vals):
        ax.text(i, v + 0.005, f"{v:.1%}", ha="center", va="bottom", fontsize=9)

    # Short summary in corner
    sorted_wdc = sorted(wdc_probs.items(), key=lambda kv: kv[1], reverse=True)
    summary_lines = ["Summary (title contenders):", ""]
    for d, p in sorted_wdc:
        stats = pos_stats[d]
        summary_lines.append(
            f"• {d}: WDC {p:.1%}, mean finish P{stats['mean_pos']:.1f}, "
            f"podium {stats['podium_prob']:.1%}, top-10 {stats['top10_prob']:.1%}"
        )
    summary_text = "\n".join(summary_lines)

    fig.text(
        0.02,
        0.02,
        summary_text,
        fontsize=9,
        va="bottom",
        ha="left",
    )

    pdf.savefig(fig)
    plt.close(fig)


# --------- MAIN ---------


def main():
    race, params = load_data()
    base_points = compute_base_standings(race)
    ts_data = build_season_points_timeseries(race)
    abu_win_probs, wdc_probs, pos_stats, pos_hist = simulate_abu_from_params(
        params, base_points
    )

    with PdfPages(OUTPUT_PDF) as pdf:
        title_page(pdf, base_points, abu_win_probs, wdc_probs)
        methodology_page(pdf)
        data_overview_page(pdf, race, params)
        season_points_page(pdf, ts_data)
        contender_matrix_page(pdf, params, base_points)
        params_plots_page(pdf, params)
        finishing_distribution_page(pdf, pos_hist)
        outcome_plots_page(pdf, abu_win_probs, wdc_probs, pos_stats)

    print(f"Report written to: {OUTPUT_PDF}")


if __name__ == "__main__":
    main()
