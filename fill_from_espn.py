#!/usr/bin/env python3
"""Fill remaining blanks in matches_enriched.parquet from ESPN's own core API
(the data behind espn.com player cards and ranking pages).

From ESPN:   weekly rankings (top 100 historically, top 150 recently) -> pre-match rank where blank
             player card: hand, height, date of birth              -> hand / height / age where blank
             match venue: indoor flag                              -> new `indoor` column (per edition)
Not on ESPN: surface, per-match serve/return stats (statsSource = none) - left as is.

Responses are cached in espn_data/raw_core/ so re-runs only fetch what's new.
Output: espn_data/matches_filled.parquet (+ .csv)
"""
import json
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
D = ROOT / "espn_data"
CACHE = D / "raw_core"
CORE = "https://sports.core.api.espn.com/v2/sports/tennis"


def get(url, cache_path):
    """Fetch JSON with retry; cache it (404 cached as null)."""
    p = CACHE / cache_path
    if p.exists():
        return json.loads(p.read_text())
    data = None
    for i in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                data = json.load(r)
            break
        except urllib.error.HTTPError as e:
            if e.code == 404:
                break
            time.sleep(2 ** i)
        except Exception:
            time.sleep(2 ** i)
    else:
        return None  # transient failure: don't cache
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data))
    return data


def pmap(fn, items, label):
    out = []
    with ThreadPoolExecutor(max_workers=16) as ex:
        for i, r in enumerate(ex.map(fn, items)):
            out.append(r)
            if i % 500 == 0:
                print(f"  {label}: {i}/{len(items)}", flush=True)
    return out


def main():
    m = pd.read_parquet(D / "matches_enriched.parquet")
    singles = ~m["is_doubles"].fillna(False) & m["gender"].notna()
    seasons = range(int(m["season"].min()), int(m["season"].max()) + 1)

    # ---------- 1. weekly rankings ----------
    jobs = [(t, y, w) for t in ("atp", "wta") for y in seasons for w in range(1, 54)]

    def fetch_rank(j):
        t, y, w = j
        d = get(f"{CORE}/leagues/{t}/seasons/{y}/types/2/weeks/{w}/rankings/1", f"rankings/{t}/{y}/{w}.json")
        if not d or not d.get("ranks"):
            return []
        date = pd.Timestamp(d.get("date") or d.get("lastUpdated")).tz_localize(None).normalize()
        rows = []
        for r in d["ranks"]:
            mm = re.search(r"athletes/(\d+)", (r.get("athlete") or {}).get("$ref", ""))
            if mm:
                rows.append((t, date, mm.group(1), r.get("current"), r.get("points")))
        return rows

    rk = pd.DataFrame([x for rows in pmap(fetch_rank, jobs, "ranking weeks") for x in rows],
                      columns=["tour", "rdate", "pid", "rank", "points"]).drop_duplicates(["tour", "rdate", "pid"])
    depth = rk.groupby(["tour", "rdate"])["rank"].max()
    print(f"ESPN rankings: {rk.groupby(['tour', 'rdate']).ngroups} weekly lists, "
          f"{rk.rdate.min().date()} -> {rk.rdate.max().date()}, depth {int(depth.min())}-{int(depth.max())}")

    m["p1_rank_source"] = pd.Series(np.where(m["p1_rank"].notna(), "sackmann", None), dtype="string")
    m["p2_rank_source"] = pd.Series(np.where(m["p2_rank"].notna(), "sackmann", None), dtype="string")
    agree = []
    rk = rk.sort_values("rdate")
    for side in ("p1", "p2"):
        left = m.loc[singles, ["match_order", "match_date", "gender", f"{side}_id"]].rename(
            columns={"gender": "tour", f"{side}_id": "pid"}).dropna()
        left["pid"] = left["pid"].astype(str).astype(object)
        left["tour"] = left["tour"].astype(str).astype(object)
        j = pd.merge_asof(left.sort_values("match_date"), rk, left_on="match_date", right_on="rdate",
                          by=["tour", "pid"], direction="backward", tolerance=pd.Timedelta(days=14)).set_index("match_order")
        er = m["match_order"].map(j["rank"])
        ep = m["match_order"].map(j["points"])
        ed = m["match_order"].map(j["rdate"])
        both = er.notna() & m[f"{side}_rank"].notna()
        agree.append((er[both] == m.loc[both, f"{side}_rank"].astype(float)).mean())
        fill = er.notna() & m[f"{side}_rank"].isna()
        m.loc[fill, f"{side}_rank"] = er[fill].astype("int64")
        m.loc[fill, f"{side}_rank_points"] = ep[fill].round().astype("int64")
        m.loc[fill, f"{side}_rank_date"] = ed[fill]
        m.loc[fill, f"{side}_rank_source"] = "espn"
        print(f"  {side}: filled {int(fill.sum())} ranks from ESPN")
    print(f"  check: ESPN rank == Sackmann rank where both exist: {np.mean(agree):.1%}")

    # ---------- 2. player cards ----------
    ids = sorted(set(m.loc[singles, "p1_id"].dropna()) | set(m.loc[singles, "p2_id"].dropna()))

    def fetch_ath(pid):
        a = get(f"{CORE}/athletes/{pid}", f"athletes/{pid}.json") or {}
        hand = (a.get("hand") or {}).get("abbreviation")
        h = a.get("height")
        dob = a.get("dateOfBirth")
        return pid, (hand if hand in ("R", "L") else None), (round(h * 2.54) if h else None), (dob[:10] if dob else None)

    ath = pd.DataFrame(pmap(fetch_ath, ids, "players"), columns=["pid", "hand", "height_cm", "dob"]).set_index("pid")
    ath["dob"] = pd.to_datetime(ath["dob"], errors="coerce")
    print(f"ESPN player cards: {len(ath)} players; hand {ath.hand.notna().mean():.0%}, "
          f"height {ath.height_cm.notna().mean():.0%}, dob {ath.dob.notna().mean():.0%}")
    for side in ("p1", "p2"):
        pid = m[f"{side}_id"].where(singles)
        a = ath.reindex(pid.astype(object).values)
        a.index = m.index
        for col, val in (("hand", a["hand"]), ("height_cm", a["height_cm"])):
            both = val.notna() & m[f"{side}_{col}"].notna()
            same = (val[both].astype(str) == m.loc[both, f"{side}_{col}"].astype(str)).mean() if col == "hand" else \
                ((val[both].astype(float) - m.loc[both, f"{side}_{col}"].astype(float)).abs() <= 2).mean()
            fill = val.notna() & m[f"{side}_{col}"].isna()
            m.loc[fill, f"{side}_{col}"] = val[fill].astype(m[f"{side}_{col}"].dtype.numpy_dtype if col == "height_cm" else str)
            print(f"  {side}_{col}: filled {int(fill.sum())}, agrees with Sackmann {same:.1%}")
        age = ((m["match_date"] - a["dob"]).dt.days / 365.25).round(2)
        fill = age.notna() & m[f"{side}_age"].isna()
        m.loc[fill, f"{side}_age"] = age[fill]
        print(f"  {side}_age: filled {int(fill.sum())}")

    # ---------- 3. indoor flag (one match per edition) ----------
    rep = m.sort_values("match_order").drop_duplicates("edition_id")[["edition_id", "event_id", "match_id", "tour"]]

    def fetch_indoor(r):
        eid, ev, mid, tour = r
        d = get(f"{CORE}/leagues/{tour}/events/{ev}/competitions/{mid}", f"comps/{ev}/{mid}.json") or {}
        return eid, (d.get("venue") or {}).get("indoor")

    ind = dict(pmap(fetch_indoor, list(rep.itertuples(index=False, name=None)), "editions"))
    m["indoor"] = m["edition_id"].map(ind).astype("boolean")
    print(f"Indoor flag: {m['indoor'].notna().mean():.1%} of rows; indoor share {m['indoor'].mean():.1%}")

    # ---------- report ----------
    s = m[singles & m["completed"]]
    cols = ["surface", "p1_rank", "p1_hand", "p1_height_cm", "p1_age", "p1_svpt", "indoor"]
    print("\nStill blank on completed singles (share of rows):")
    print(s.groupby("season")[cols].agg(lambda x: x.isna().mean()).to_string(float_format=lambda v: f"{v:.0%}"))
    m.to_parquet(D / "matches_filled.parquet", index=False)
    m.to_csv(D / "matches_filled.csv", index=False)
    print(f"\nWrote {len(m)} rows x {m.shape[1]} cols -> matches_filled.parquet / .csv")


if __name__ == "__main__":
    main()
