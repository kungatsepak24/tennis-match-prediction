#!/usr/bin/env python3
"""Remove duplicate matches and tournaments from the raw ESPN download.

    python3 remove_duplicates.py            write the cleaned files
    python3 remove_duplicates.py --check    compare with the cleaned files already there, change nothing

Inputs : espn_data/matches.csv, espn_data/tournaments.csv      (espn_tennis_scraper.py)
Outputs: espn_data/matches_clean.csv, espn_data/tournaments_clean.csv
         espn_data/duplicates_removed.csv                      (every removed match and the copy that was kept)

ESPN sometimes lists one match twice under different ids. Two rows are the same match when the event,
draw, round and both players are the same. The copy to keep is chosen in this order:
  1. a match that was played (or decided) over one that is only scheduled
  2. the copy with more sets recorded
  3. the higher match id

A tournament with men's and women's draws is listed once per tour. Those rows become one, with tour "both".

This rule was worked out from the original cleaned files, whose code was not saved, and it recreates them.
"""
import argparse
import io
import sys
from pathlib import Path

import pandas as pd

D = Path(__file__).resolve().parent / "espn_data"


def read(name):
    # everything stays text, so the rows that are kept are written back exactly as they came
    return pd.read_csv(D / name, dtype=str, keep_default_na=False)


def clean_matches(m):
    """Return (matches without duplicates, table of removed matches)."""
    if not m["match_id"].is_unique:
        sys.exit("matches.csv has repeated match ids - run espn_tennis_scraper.py again")
    swap = m["p1_id"] > m["p2_id"]                          # the same two players can be listed in either order
    key = [m["event_id"], m["draw"], m["round"], m["p1_id"].where(~swap, m["p2_id"]), m["p2_id"].where(~swap, m["p1_id"])]
    group = m.groupby(key, sort=False).ngroup()

    rank = pd.DataFrame({
        "group": group,
        "played": m["status"] != "STATUS_SCHEDULED",
        "sets": m["p1_sets"].str.split().str.len(),
        "id": m["match_id"].astype("int64"),
    }).sort_values(["group", "played", "sets", "id"])
    best = rank.index.to_series().groupby(rank["group"]).last()   # row number of the copy to keep, per group
    keep = group.map(best)

    gone = m.index[keep != m.index]
    gone = gone[group[gone].argsort(kind="stable")]         # copies of one match stay together
    r, k = m.loc[gone].reset_index(drop=True), m.loc[keep[gone]].reset_index(drop=True)
    both_played = (r["status"] != "STATUS_SCHEDULED") & (k["status"] != "STATUS_SCHEDULED")
    removed = pd.DataFrame({
        "removed_match_id": r["match_id"], "kept_match_id": k["match_id"],
        "season": r["season"], "tournament": r["tournament"], "draw": r["draw"], "round": r["round"],
        "players": r["p1_name"] + " v " + r["p2_name"], "removed_status": r["status"],
        "removed_score": r["p1_sets"] + " | " + r["p2_sets"], "kept_score": k["p1_sets"] + " | " + k["p2_sets"],
        "conflict": both_played & (r["p1_winner"] != k["p1_winner"]),   # the copies disagree about whether player 1 won
    })
    return m[keep == m.index], removed


def clean_tournaments(t, matches):
    """One row per event, with the number of matches left after cleaning."""
    tours = t.groupby("event_id")["tour"].agg(lambda s: s.iloc[0] if s.nunique() == 1 else "both")
    t = t.drop_duplicates("event_id").copy()
    t["tour"] = t["event_id"].map(tours)
    t["num_matches"] = t["event_id"].map(matches["event_id"].value_counts()).fillna(0).astype(int).astype(str)
    return t.sort_values(["start", "event_id"])


def as_csv(df):
    text = io.StringIO()
    df.to_csv(text, index=False, lineterminator="\r\n")      # same line endings as the scraper
    return text.getvalue().encode("utf-8")


def main():
    ap = argparse.ArgumentParser(description="Remove duplicate matches and tournaments from the raw ESPN download.")
    ap.add_argument("--check", action="store_true", help="compare with the existing cleaned files and change nothing")
    args = ap.parse_args()

    raw_m, raw_t = read("matches.csv"), read("tournaments.csv")
    matches, removed = clean_matches(raw_m)
    tournaments = clean_tournaments(raw_t, matches)
    print(f"matches     {len(raw_m):,} -> {len(matches):,} ({len(removed):,} duplicates, "
          f"{int(removed['conflict'].sum())} where the copies disagree about whether player 1 won)")
    print(f"tournaments {len(raw_t):,} -> {len(tournaments):,}")

    same = True
    for name, df in [("matches_clean.csv", matches), ("tournaments_clean.csv", tournaments), ("duplicates_removed.csv", removed)]:
        new, path = as_csv(df), D / name
        if args.check:
            ok = path.exists() and path.read_bytes() == new
            same &= ok
            print(f"  [{'OK' if ok else 'DIFFERENT'}] {name}")
        else:
            path.write_bytes(new)
            print(f"  wrote {name}")
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
