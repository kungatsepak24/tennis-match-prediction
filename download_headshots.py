#!/usr/bin/env python3
"""Download ESPN headshots for every player in the ATP men's singles dataset.

Saves dashboard/img/players/<espn_id>.png (full size, as ESPN serves it) and
dashboard/img/players/index.json  {espn_id: true/false}. Already-downloaded photos are skipped.
"""
import json
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "dashboard" / "img" / "players"
URL = "https://a.espncdn.com/i/headshots/tennis/players/full/{}.png"


def fetch(pid):
    p = OUT / f"{pid}.png"
    if p.exists() and p.stat().st_size > 1000:
        return pid, True
    for _ in range(3):
        try:
            req = urllib.request.Request(URL.format(pid), headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                data = r.read()
            if r.headers.get_content_type().startswith("image/") and len(data) > 1000:
                p.write_bytes(data)
                return pid, True
            return pid, False
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return pid, False
        except Exception:
            pass
    return pid, None  # network failure - retry on next run


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    m = pd.read_parquet(ROOT / "espn_data" / "atp_mens_singles.parquet", columns=["p1_id", "p2_id"])
    ids = sorted(set(m["p1_id"].dropna()) | set(m["p2_id"].dropna()), key=int)
    with ThreadPoolExecutor(max_workers=12) as ex:
        res = dict(ex.map(fetch, ids))
    (OUT / "index.json").write_text(json.dumps({k: v for k, v in res.items() if v is not None}))
    got = sum(1 for v in res.values() if v)
    size = sum(f.stat().st_size for f in OUT.glob("*.png")) / 1e6
    print(f"{len(ids)} players: {got} photos, {sum(1 for v in res.values() if v is False)} without a photo on ESPN, "
          f"{sum(1 for v in res.values() if v is None)} failed (re-run to retry); {size:.0f} MB")


if __name__ == "__main__":
    main()
