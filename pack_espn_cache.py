#!/usr/bin/env python3
"""Pack the ESPN core-API cache the ATP build needs (ATP weekly rankings + men's player cards) into ONE file.

Why: the project lives on an iCloud-synced Desktop; thousands of tiny cache files can stall on read
while iCloud syncs them. A file that doesn't read within a few seconds is fetched again from ESPN.
Output: espn_data/espn_core_atp.json  {"rankings": {"<year>/<week>": {...}}, "athletes": {"<id>": {...}}}
"""
import json
import subprocess
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
D = ROOT / "espn_data"
CACHE = D / "raw_core"
CORE = "https://sports.core.api.espn.com/v2/sports/tennis"
stats = {"cache": 0, "refetched": 0, "missing": 0}


def read_or_fetch(path, url):
    if path.exists():
        try:
            out = subprocess.run(["cat", str(path)], capture_output=True, timeout=4, check=True).stdout
            stats["cache"] += 1
            return json.loads(out)
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError, json.JSONDecodeError):
            pass
    for _ in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                stats["refetched"] += 1
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                stats["refetched"] += 1
                return None
        except Exception:
            pass
    stats["missing"] += 1
    return None


def main():
    m = pd.read_parquet(D / "matches_final.parquet", columns=["draw", "season", "p1_id", "p2_id"])
    m = m[m["draw"] == "Men's Singles"]
    years = range(int(m["season"].min()), int(m["season"].max()) + 1)
    pids = sorted(set(m["p1_id"].dropna()) | set(m["p2_id"].dropna()))
    rjobs = [(y, w) for y in years for w in range(1, 54)]

    def rk(j):
        y, w = j
        return f"{y}/{w}", read_or_fetch(CACHE / "rankings" / "atp" / str(y) / f"{w}.json",
                                         f"{CORE}/leagues/atp/seasons/{y}/types/2/weeks/{w}/rankings/1")

    def ath(pid):
        a = read_or_fetch(CACHE / "athletes" / f"{pid}.json", f"{CORE}/athletes/{pid}")
        keep = ("id", "displayName", "hand", "height", "dateOfBirth")
        return pid, ({k: a.get(k) for k in keep} if a else None)

    with ThreadPoolExecutor(max_workers=16) as ex:
        rankings = {k: v for k, v in ex.map(rk, rjobs) if v and v.get("ranks")}
        athletes = dict(ex.map(ath, pids))
    # keep only what the build uses from ranking lists
    for k, v in rankings.items():
        rankings[k] = {"date": v.get("date") or v.get("lastUpdated"),
                       "ranks": [{"current": r.get("current"), "points": r.get("points"),
                                  "athlete": {"$ref": (r.get("athlete") or {}).get("$ref", "")}} for r in v["ranks"]]}
    out = D / "espn_core_atp.json"
    out.write_text(json.dumps({"rankings": rankings, "athletes": athletes}))
    print(f"Packed {len(rankings)} ATP ranking weeks + {len(athletes)} player cards -> {out.name} "
          f"(from cache {stats['cache']}, re-fetched {stats['refetched']}, failed {stats['missing']})")


if __name__ == "__main__":
    main()
