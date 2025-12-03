import fastf1
import pandas as pd
from pathlib import Path


# === Config ===
YEAR = 2025
CACHE_DIR = ".fastf1_cache"          # folder for FastF1's cache
OUTPUT_CSV = Path("data") / "race_results_2025.csv"


# === Helpers ===
def status_flags(status: str) -> tuple[int, int]:
    """
    Convert FastF1 'Status' text into is_dnf / is_dsq flags.

    Rough logic:
      - DSQ if status contains 'Disqualified' or starts with 'DSQ'
      - Finished if status mentions 'Finished', 'lap' (lapped), or starts with '+'
      - Everything else (Accident, Gearbox, Engine, Crash, etc) -> DNF
    """
    if status is None:
        return 0, 0

    s = str(status).strip().lower()
    is_dsq = int("disqualified" in s or s.startswith("dsq"))

    finished_keywords = ("finished", "lap")
    is_finished_like = any(k in s for k in finished_keywords) or s.startswith("+")

    if is_dsq:
        is_dnf = 0
    else:
        is_dnf = int(not is_finished_like)

    return is_dnf, is_dsq


def main():
    # Enable cache (strongly recommended by FastF1 docs)
    fastf1.Cache.enable_cache(CACHE_DIR)

    # Grab the full 2025 event schedule (no testing events)
    schedule = fastf1.get_event_schedule(
        YEAR,
        include_testing=False,
    )

    rows = []

    for _, event in schedule.iterrows():
        round_num = int(event["RoundNumber"])

        # Ignore any non-championship/test events (they have RoundNumber == 0)
        if round_num <= 0:
            continue

        grand_prix_name = event["EventName"]  # e.g. "Australian Grand Prix"

        print(f"Loading round {round_num}: {grand_prix_name}")

        # Get the race session ("R" = Race)
        session = fastf1.get_session(YEAR, grand_prix_name, "R")
        # We only need results, so disable heavy stuff
        session.load(laps=False, telemetry=False, weather=False, messages=False)

        results = session.results  # SessionResults is a pandas DataFrame

        # Expected columns include: FullName, TeamName, Position, Status, Points, etc. :contentReference[oaicite:1]{index=1}
        for _, r in results.iterrows():
            position = r.get("Position")
            if pd.isna(position):
                pos_int = None
            else:
                pos_int = int(position)

            pts_val = r.get("Points")
            points = int(pts_val) if pd.notna(pts_val) else 0

            status = r.get("Status") or ""
            is_dnf, is_dsq = status_flags(status)

            is_win = int(pos_int == 1)
            is_podium = int(pos_int in (1, 2, 3))

            rows.append(
                {
                    "round": round_num,
                    "grand_prix": grand_prix_name,
                    "driver": r["FullName"],   # e.g. "Lando Norris"
                    "team": r["TeamName"],     # e.g. "McLaren"
                    "position": pos_int,
                    "points": points,
                    "is_dnf": is_dnf,
                    "is_dsq": is_dsq,
                    "is_podium": is_podium,
                    "is_win": is_win,
                }
            )

    df = pd.DataFrame(rows)

    # Sort like a normal results sheet: by round, then classified position
    df = df.sort_values(["round", "position"], na_position="last")

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)

    print(f"✅ Saved {len(df)} rows to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
