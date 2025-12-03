import fastf1
import pandas as pd
from pathlib import Path


# === Config ===
YEAR = 2025
CACHE_DIR = ".fastf1_cache"                      # same cache dir you already use
OUTPUT_CSV = Path("data") / "pitstop_stats_2025.csv"


def main():
    # Make sure cache directory exists
    Path(CACHE_DIR).mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(CACHE_DIR)

    # Get full season schedule (no testing)
    schedule = fastf1.get_event_schedule(
        YEAR,
        include_testing=False
    )

    rows = []

    for _, event in schedule.iterrows():
        round_num = int(event["RoundNumber"])
        if round_num <= 0:
            continue  # skip non-championship / tests

        grand_prix_name = event["EventName"]
        print(f"Loading pit stop data for round {round_num}: {grand_prix_name}")

        # Race session
        session = fastf1.get_session(YEAR, grand_prix_name, "R")

        # *** key change: load EVERYTHING, no keyword flags ***
        try:
            session.load()
        except Exception as e:
            print(f"  ⚠️ Could not load session for {grand_prix_name}: {e}")
            continue

        laps = session.laps

        # Pit stop info lives on laps with PitInTime and PitOutTime
        if "PitInTime" not in laps.columns or "PitOutTime" not in laps.columns:
            print(f"  ⚠️ No pit stop timing columns for {grand_prix_name}, skipping")
            continue

        pit_laps = laps[(laps["PitInTime"].notna()) & (laps["PitOutTime"].notna())].copy()

        if pit_laps.empty:
            print(f"  ⚠️ No pit stops found for {grand_prix_name}, skipping")
            continue

        # Duration in seconds for each stop
        pit_laps["pitstop_time_s"] = (
            pit_laps["PitOutTime"] - pit_laps["PitInTime"]
        ).dt.total_seconds()

        # Group by team and compute stats
        grouped = pit_laps.groupby("Team")["pitstop_time_s"]

        for team, series in grouped:
            avg = series.mean()
            var = series.var(ddof=0)  # population variance

            rows.append(
                {
                    "round": round_num,
                    "grand_prix": grand_prix_name,
                    "team": team,
                    "avg_pitstop_time": round(float(avg), 3),
                    "pitstop_variance": round(float(var), 3),
                }
            )

    df = pd.DataFrame(rows)

    # Sort nicely
    df = df.sort_values(["round", "team"])

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)

    print(f"✅ Saved {len(df)} team-level pit stop rows to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
