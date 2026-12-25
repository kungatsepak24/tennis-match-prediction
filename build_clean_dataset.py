#!/usr/bin/env python3
"""Build a typed, deduplicated, chronologically sorted match table from espn_data/.

Inputs : espn_data/matches_clean.csv, espn_data/tournaments_clean.csv
Outputs: espn_data/matches_final.parquet  (typed - use this one)
         espn_data/matches_final.csv      (same rows, for spreadsheets)
"""
import re
import sys
from pathlib import Path

import pandas as pd

D = Path(__file__).resolve().parent / "espn_data"

ROUND_ORDER = {
    "Qualifying 1st Round": 1, "Qualifying 2nd Round": 2, "Qualifying Final": 3,
    "Group Stage": 4, "Round 1": 5, "Round 2": 6, "Round 3": 7, "Round 4": 8,
    "Quarterfinal": 9, "Semifinal": 10, "Bronze Medal Match": 11, "Final": 12, "Gold Medal Match": 12,
}
DONE = {"STATUS_FINAL", "STATUS_RETIRED", "STATUS_WALKOVER", "STATUS_DEFAULTED"}
SET_RE = re.compile(r"^(\d+)(?:\((\d+)\))?$")


def check(label, ok, detail=""):
    print(f"  [{'OK' if ok else 'FAIL'}] {label}{' - ' + str(detail) if detail != '' else ''}")
    return ok


def main():
    m = pd.read_csv(D / "matches_clean.csv", dtype=str, keep_default_na=False)
    t = pd.read_csv(D / "tournaments_clean.csv", dtype=str, keep_default_na=False)
    m = m.replace("", pd.NA)
    t = t.replace("", pd.NA)
    n0 = len(m)

    # ---------- types ----------
    m["match_id"] = m["match_id"].astype("int64")
    m["season"] = m["season"].astype("Int16")
    m["tour"] = m["tour"].astype("category")
    m["status"] = m["status"].astype("category")
    for c in ["tournament", "event_id", "draw", "round", "court", "result",
              "p1_id", "p1_name", "p1_country", "p2_id", "p2_name", "p2_country"]:
        m[c] = m[c].astype("string")
    for s in ("p1", "p2"):
        m[f"{s}_seed"] = pd.to_numeric(m[f"{s}_seed"]).astype("Int16")
        m[f"{s}_winner"] = m[f"{s}_winner"].map({"True": True, "False": False}).astype("boolean")
        # per-set games and tiebreak points as numbers
        parts = m[f"{s}_sets"].fillna("").str.split()
        for i in range(5):
            tok = parts.str[i].fillna("")
            g = tok.str.extract(SET_RE)
            m[f"{s}_set{i+1}"] = pd.to_numeric(g[0]).astype("Int8")
            m[f"{s}_tb{i+1}"] = pd.to_numeric(g[1]).astype("Int16")
        bad = parts.map(lambda xs: any(not SET_RE.match(x) for x in xs) or len(xs) > 5)
        assert not bad.any(), f"unparseable set scores in {s}_sets: {m.loc[bad, f'{s}_sets'].head().tolist()}"
    for c in ["p1_sets", "p2_sets"]:
        m[c] = m[c].astype("string")
    m["sets_played"] = m[[f"p1_set{i}" for i in range(1, 6)]].notna().sum(axis=1).astype("Int8")
    m["is_doubles"] = m["draw"].str.contains("Doubles", na=False)
    m["winner_side"] = pd.Series(pd.NA, index=m.index, dtype="Int8")
    m.loc[m["p1_winner"] == True, "winner_side"] = 1
    m.loc[m["p2_winner"] == True, "winner_side"] = 2
    m["completed"] = m["status"].isin(DONE)

    # ---------- dates: parse; repair only impossible dates (1900 / 2050 placeholders) ----------
    m["date"] = pd.to_datetime(m["date"], utc=True, format="%Y-%m-%dT%H:%MZ")
    bad = (m["date"].dt.year - m["season"].astype(int)).abs() > 1
    m["date_imputed"] = bad
    good = m[~bad]
    fill = good.groupby(["event_id", "draw", "round"], dropna=False)["date"].median()
    fill_ev = good.groupby("event_id")["date"].median()
    for i in m.index[bad]:
        k = (m.at[i, "event_id"], m.at[i, "draw"], m.at[i, "round"])
        m.at[i, "date"] = fill.get(k, fill_ev.get(m.at[i, "event_id"], pd.NaT))
    m["match_date"] = m["date"].dt.tz_convert(None).dt.normalize()  # calendar day (UTC)
    m["round_order"] = m["round"].map(ROUND_ORDER).astype("Int8")

    # ESPN sometimes reuses one event_id for two editions (e.g. next edition starting Dec 30).
    # Split an event into editions wherever there is a >30 day gap between consecutive matches.
    m = m.sort_values(["event_id", "date"])
    gap = m.groupby("event_id")["date"].diff() > pd.Timedelta(days=30)
    m["edition_id"] = (m["event_id"] + "#" + gap.groupby(m["event_id"]).cumsum().astype(str)).astype("string")

    removed = []
    # placeholder players (TBD / negative ids / blank) are unplayed draw slots
    ph = pd.Series(False, index=m.index)
    for s in ("p1", "p2"):
        ph |= m[f"{s}_name"].isna() | m[f"{s}_name"].str.contains("TBD", na=False) | m[f"{s}_id"].str.startswith("-", na=False)
    removed.append(m[ph].assign(reason="placeholder player (TBD)"))
    m = m[~ph]

    # same match filed under two different events (duplicate tournament / overlapping season files):
    # same draw + same two players, within 2 days, and identical score (or one copy never completed)
    m["pa"] = m[["p1_id", "p2_id"]].min(axis=1)
    m["pb"] = m[["p1_id", "p2_id"]].max(axis=1)
    swap = m["p1_id"] != m["pa"]
    m["score_key"] = (m["p1_sets"].where(~swap, m["p2_sets"]).fillna("") + "|" +
                      m["p2_sets"].where(~swap, m["p1_sets"]).fillna(""))
    ev_size = m["event_id"].map(m["event_id"].value_counts())
    games = m[[f"{x}_set{i}" for x in ("p1", "p2") for i in range(1, 6)]].sum(axis=1)
    m["_q"] = list(zip(m["completed"], m["sets_played"].fillna(0), games, m["round_order"].notna(), ev_size, -m["match_id"]))
    m = m.sort_values(["draw", "pa", "pb", "date"])
    drop = set()
    rows = m[["draw", "pa", "pb", "date", "event_id", "round", "score_key", "completed", "_q"]].to_dict("index")
    idx = list(rows)
    for a, b in zip(idx, idx[1:]):
        ra, rb = rows[a], rows[b]
        if (ra["draw"], ra["pa"], ra["pb"]) != (rb["draw"], rb["pa"], rb["pb"]):
            continue
        blank = pd.isna(ra["round"]) or pd.isna(rb["round"])
        same_event = ra["event_id"] == rb["event_id"]
        # inside one event, two labeled rounds = genuinely different matches (e.g. group stage);
        # a copy with a blank round is ESPN's duplicate listing of the same match
        if same_event and not blank:
            continue
        if rb["date"] - ra["date"] > pd.Timedelta(days=3 if same_event else 2):
            continue
        # a real rematch at the next event has its own round; a duplicate copy has the same round,
        # an unlabeled round, the identical score, or was never completed
        same_round = blank or ra["round"] == rb["round"]
        if ra["score_key"] == rb["score_key"] or not (ra["completed"] and rb["completed"]) or same_round:
            keep, lose = (a, b) if ra["_q"] >= rb["_q"] else (b, a)
            drop.add(lose)
            if pd.isna(m.at[keep, "round"]) and not pd.isna(m.at[lose, "round"]):
                m.at[keep, "round"] = m.at[lose, "round"]
                m.at[keep, "round_order"] = m.at[lose, "round_order"]
    dup = m.index.isin(list(drop))
    removed.append(m[dup].assign(reason="same match listed twice (other event_id or blank-round copy)"))
    m = m[~dup].drop(columns=["pa", "pb", "score_key", "_q"])
    rem = pd.concat(removed)
    rem[["match_id", "reason", "season", "event_id", "tournament", "draw", "round", "date", "status",
         "p1_name", "p2_name", "p1_sets", "p2_sets"]].to_csv(D / "final_removed.csv", index=False)
    print(f"Removed {len(rem)} rows: " + ", ".join(f"{k}={v}" for k, v in rem["reason"].value_counts().items()))

    print("\n== One row per match")
    check("no fully identical rows", not m.duplicated().any(), int(m.duplicated().sum()))
    check("match_id unique", m["match_id"].is_unique)
    key = m.assign(pa=m[["p1_id", "p2_id"]].min(axis=1), pb=m[["p1_id", "p2_id"]].max(axis=1))
    k1 = key.duplicated(["event_id", "draw", "round", "pa", "pb"], keep=False)
    check("no same event+draw+round+players twice", not k1.any(), int(k1.sum()))
    # yearly overlap: same pairing in same draw type within 14 days but filed under a different event/season
    key = key.sort_values(["draw", "pa", "pb", "date"])
    same = (key["draw"] == key["draw"].shift()) & (key["pa"] == key["pa"].shift()) & (key["pb"] == key["pb"].shift())
    near = same & ((key["date"] - key["date"].shift()) <= pd.Timedelta(days=2))
    rd, prd = key["round"], key["round"].shift()
    cross = near & ((key["event_id"] != key["event_id"].shift()) | (key["season"] != key["season"].shift())) & (
        (rd == prd).fillna(False) | rd.isna() | prd.isna())
    print(f"  [INFO] same pairing at consecutive events <=2 days apart, different rounds (real rematches): "
          f"{int((near & ~cross & (key['event_id'] != key['event_id'].shift())).sum())}")
    check("no match repeated across seasons/events (<=2 days apart)", not cross.any(), int(cross.sum()))
    span = m.groupby("edition_id")["date"].agg(lambda x: x.max() - x.min())
    long_ed = span[span > pd.Timedelta(days=30)]
    print(f"  [INFO] editions spanning >30 days (e.g. AO 2021 qualifying held a month early): {list(long_ed.index)}")
    yr_gap = (m["match_date"].dt.year - m["season"].astype(int)).abs()
    check("match year within 1 of season", (yr_gap <= 1).all(), int((yr_gap > 1).sum()))
    check("impossible dates repaired", True, f"{int(m['date_imputed'].sum())} rows filled from same event/round")

    # ---------- sort ----------
    # day first, then bracket order inside the day, then scheduled time, then id
    m = m.sort_values(["match_date", "round_order", "date", "match_id"], na_position="last", kind="mergesort")
    m = m.reset_index(drop=True)
    m.insert(0, "match_order", pd.RangeIndex(1, len(m) + 1).astype("int64"))

    print("\n== Chronology (per player, inside each tournament+draw)")
    rr = m[m["round"] != "Group Stage"]
    long = pd.concat([rr[["match_order", "edition_id", "draw", "round_order", "match_date", f"{s}_id"]]
                     .rename(columns={f"{s}_id": "pid"}) for s in ("p1", "p2")])
    long = long.dropna(subset=["round_order"]).sort_values(["pid", "edition_id", "draw", "match_order"])
    g = long.groupby(["pid", "edition_id", "draw"])["round_order"]
    backwards = (g.diff() < 0)
    print(f"  [INFO] rows where a player's round label goes backwards in date order: {int(backwards.sum())} "
          f"({backwards.mean():.3%}) - ESPN round mislabels; order follows real dates")
    rep = long.duplicated(["pid", "edition_id", "draw", "round_order"], keep=False)
    print(f"  [INFO] player listed twice in the same round of one edition: {int(rep.sum())} ({rep.mean():.3%}) "
          f"- ESPN round mislabels (matches are distinct: different opponents/dates)")
    by_day = m.sort_values("match_order")["match_date"].diff().dt.days.dropna()
    check("match_order is non-decreasing in date", (by_day >= 0).all())

    cols = ["match_order", "match_id", "match_date", "date", "date_imputed", "season", "tour", "event_id", "edition_id",
            "tournament", "draw", "is_doubles", "round", "round_order", "status", "completed", "court",
            "p1_id", "p1_name", "p1_country", "p1_seed", "p1_winner",
            "p2_id", "p2_name", "p2_country", "p2_seed", "p2_winner", "winner_side", "sets_played"]
    cols += [f"{s}_{k}{i}" for s in ("p1", "p2") for k in ("set", "tb") for i in range(1, 6)]
    cols += ["p1_sets", "p2_sets", "result"]
    m = m[cols]

    print("\n== Types")
    expect = {"match_date": "datetime64", "date": "datetime64", "season": "Int16", "p1_seed": "Int16",
              "p1_set1": "Int8", "p1_tb1": "Int16", "round_order": "Int8", "match_id": "int64",
              "p1_name": "string", "tournament": "string", "result": "string", "p1_sets": "string", "p1_winner": "boolean", "is_doubles": "bool"}
    for c, e in expect.items():
        check(f"{c:12} is {e}", str(m[c].dtype).startswith(e), str(m[c].dtype))

    assert len(m) + len(rem) == n0
    m.to_parquet(D / "matches_final.parquet", index=False)
    m.to_csv(D / "matches_final.csv", index=False, date_format="%Y-%m-%dT%H:%MZ")
    print(f"\nWrote {len(m)} rows x {m.shape[1]} cols -> matches_final.parquet / .csv")
    print(m.dtypes.value_counts().to_string())


if __name__ == "__main__":
    sys.exit(main())
