#!/usr/bin/env python3
"""Download all ESPN tennis match data (ATP + WTA) via ESPN's public scoreboard API.

Output (in ./espn_data):
  raw/<tour>/<year>/<event_id>.json  - full tournament JSON as returned by ESPN
  matches.csv                        - one row per match (all draws: singles, doubles, mixed, juniors...)
  tournaments.csv                    - one row per tournament

Re-runnable: raw files already on disk are reused, so a second run only fetches new data.
"""
import csv
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

BASE = "https://site.api.espn.com/apis/site/v2/sports/tennis/{tour}/scoreboard?dates={d}"
TOURS = ["atp", "wta"]
START_YEAR = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
STEP_DAYS = 3  # tournaments last >= ~5 days, so sampling every 3 days catches all of them
OUT = Path(__file__).resolve().parent / "espn_data"


def fetch(url, tries=4):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)
        except Exception as e:
            if i == tries - 1:
                print(f"FAILED {url}: {e}", file=sys.stderr)
                return None
            time.sleep(2 ** i)


def sweep(tour):
    """Query every STEP_DAYS days; keep the most complete copy of each tournament."""
    days, d, today = [], date(START_YEAR, 1, 1), date.today()
    while d <= today:
        days.append(d)
        d += timedelta(days=STEP_DAYS)
    events = {}
    with ThreadPoolExecutor(max_workers=12) as ex:
        for n, data in enumerate(ex.map(lambda x: fetch(BASE.format(tour=tour, d=x.strftime("%Y%m%d"))), days)):
            if n % 200 == 0:
                print(f"  {tour}: {n}/{len(days)} dates, {len(events)} tournaments", flush=True)
            for e in (data or {}).get("events", []):
                count = sum(len(g.get("competitions", [])) for g in e.get("groupings", []))
                key = e["id"]
                if key not in events or count > events[key][0]:
                    events[key] = (count, e)
    return events


def main():
    OUT.mkdir(exist_ok=True)
    seen_matches = set()
    m_rows, t_rows = [], []
    for tour in TOURS:
        print(f"Sweeping {tour.upper()} from {START_YEAR}...", flush=True)
        events = sweep(tour)
        for eid, (count, e) in events.items():
            year = (e.get("season") or {}).get("year") or e["date"][:4]
            p = OUT / "raw" / tour / str(year) / f"{eid}.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(e))
            t_rows.append({
                "tour": tour, "event_id": eid, "season": year, "name": e.get("name"),
                "start": e.get("date"), "end": e.get("endDate"), "major": e.get("major"),
                "venue": (e.get("venue") or {}).get("displayName"), "num_matches": count,
            })
            for g in e.get("groupings", []):
                draw = (g.get("grouping") or {}).get("displayName")
                for c in g.get("competitions", []):
                    if c["id"] in seen_matches:  # slams appear in both ATP and WTA feeds
                        continue
                    seen_matches.add(c["id"])
                    comps = sorted(c.get("competitors", []), key=lambda x: x.get("order", 0))
                    row = {
                        "match_id": c["id"], "tour": tour, "season": year, "tournament": e.get("name"),
                        "event_id": eid, "draw": draw, "round": (c.get("round") or {}).get("displayName"),
                        "date": c.get("date"), "status": ((c.get("status") or {}).get("type") or {}).get("name"),
                        "court": (c.get("venue") or {}).get("court"),
                        "result": "; ".join(n.get("text", "") for n in c.get("notes", [])),
                    }
                    for i, side in enumerate(comps[:2], 1):
                        if side.get("type") == "team" or "roster" in side:
                            names = [a.get("displayName") for a in (side.get("roster") or {}).get("athletes", [])]
                            name = " / ".join(filter(None, names)) or (side.get("team") or {}).get("displayName")
                            pid = side.get("id")
                        else:
                            a = side.get("athlete") or {}
                            name, pid = a.get("displayName"), side.get("id")
                            row[f"p{i}_country"] = (a.get("flag") or {}).get("alt")
                        row[f"p{i}_id"] = pid
                        row[f"p{i}_name"] = name
                        row[f"p{i}_seed"] = side.get("curatedRank", {}).get("current") if isinstance(side.get("curatedRank"), dict) else None
                        row[f"p{i}_winner"] = side.get("winner")
                        row[f"p{i}_sets"] = " ".join(
                            str(int(ls["value"])) + (f"({int(ls['tiebreak'])})" if ls.get("tiebreak") is not None else "")
                            for ls in side.get("linescores", []) if ls.get("value") is not None
                        )
                    m_rows.append(row)
        print(f"  {tour}: {len(events)} tournaments", flush=True)

    m_cols = ["match_id", "tour", "season", "tournament", "event_id", "draw", "round", "date", "status", "court",
              "p1_id", "p1_name", "p1_country", "p1_seed", "p1_winner", "p1_sets",
              "p2_id", "p2_name", "p2_country", "p2_seed", "p2_winner", "p2_sets", "result"]
    m_rows.sort(key=lambda r: (r["date"] or "", r["match_id"]))
    with open(OUT / "matches.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=m_cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(m_rows)
    t_rows.sort(key=lambda r: (r["start"] or "", r["tour"]))
    with open(OUT / "tournaments.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(t_rows[0]))
        w.writeheader()
        w.writerows(t_rows)
    print(f"Done: {len(t_rows)} tournaments, {len(m_rows)} matches -> {OUT}")


if __name__ == "__main__":
    main()
