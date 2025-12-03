import fastf1
import pandas as pd
from pathlib import Path


# === Config ===
YEAR = 2025
CACHE_DIR = ".fastf1_cache"                 # same cache dir as race script
OUTPUT_CSV = Path("data") / "quali_results_2025.csv"


def main():
    # Ensure cache directory exists
    Path(CACHE_DIR).mkdir(parents=True, exist_ok=True)

    # Enable FastF1 cache
    fastf1.Cache.enable_cache(CACHE_DIR)

    # Get full 2025 schedule (no testing)
    schedule = fastf1.get_event_schedule(
        YEAR,
        include_testing=False
    )

    rows = []

    for _, event in schedule.iterrows():
        round_num = int(event["RoundNumber"])

        # Skip non-championship / tests
        if round_num <= 0:
            continue

        grand_prix_name = event["EventName"]  # e.g. "Australian Grand Prix"
        print(f"Loading QUALI for round {round_num}: {grand_prix_name}")

        # Qualifying session ("Q")
        session = fastf1.get_session(YEAR, grand_prix_name, "Q")
        session.load(laps=False, telemetry=False, weather=False, messages=False)

        results = session.results  # pandas DataFrame

        # Columns: FullName, TeamName, Position, Q1, Q2, Q3, Status, etc.
        for _, r in results.iterrows():
            pos = r.get("Position")
            if pd.isna(pos):
                grid_position = None
            else:
                grid_position = int(pos)

            made_q3 = int(pd.notna(r.get("Q3")))

            rows.append(
                {
                    "round": round_num,
                    "grand_prix": grand_prix_name,
                    "driver": r["FullName"],
                    "team": r["TeamName"],
                    "grid_position": grid_position,
                    "made_q3": made_q3,
                }
            )

    df = pd.DataFrame(rows)

    # Sort by round then grid position
    df = df.sort_values(["round", "grid_position"], na_position="last")

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)

    print(f"✅ Saved {len(df)} rows of quali data to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
