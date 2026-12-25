"""Fills the 2026 gap for the match predictor from TennisMyLife CSVs (external/tennismylife/).

The Sackmann archive in this project stops in early June 2026. These files add, for tour matches: serve stats,
rankings, tournament level, best-of and wildcard entries; and Challenger results the ratings would otherwise miss.
Source: https://stats.tennismylife.org/tennis-match-database - personal, educational, non-commercial use only,
no redistribution of the files.

Players are matched to Sackmann ids by full name, or by birth date plus a shared name when spellings differ.
"""
import glob
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TML = ROOT / "external" / "tennismylife"
S_DIR = ROOT / "external" / "sackmann" / "atp"
# birth-date matches checked by hand and found to be different people
NOT_SAME = {("Lucas Andrade Da Silva", "Tiago Silva"), ("Thanh Minh Truong", "Ha Minh Duc Vu"),
            ("Victor Bini", "Joao Victor Couto Loureiro")}
STATS = ("svpt", "1stWon", "2ndWon", "bpSaved", "bpFaced")


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return " ".join(re.sub(r"[^a-z ]", " ", s.replace("'", "")).split())


def _people(d, extra=()):
    """One row per player id: name and birth date (from age on the tournament date)."""
    p = pd.concat([d[[f"{w}_id", f"{w}_name", f"{w}_age", "tourney_date"]].set_axis(["id", "name", "age", "date"], axis=1)
                   for w in ("winner", "loser")])
    p = p[p["id"].notna()]
    day = pd.to_datetime(p["date"].astype(str), format="%Y%m%d")
    p["born"] = day - pd.to_timedelta(p["age"] * 365.25, unit="D")
    return p.groupby("id").agg(name=("name", "last"), born=("born", "median"))


def read(kind):
    f = TML / kind
    return pd.read_csv(f, low_memory=False) if f.exists() else None


def load():
    """(tour main draw + ATP qualifying, Challengers) with Sackmann player ids in winner_id / loser_id.
    Players unknown to Sackmann get 't<TennisMyLife id>'. Returns (None, None) when the files are absent."""
    main, quali, chal = (read(f) for f in ("2026.csv", "2026_atp_quali.csv", "2026_challenger.csv"))
    if main is None or quali is None or chal is None:
        return None, None, {}
    main = main[main["winner_id"].notna() & main["loser_id"].notna()].assign(q=False)
    quali = quali[quali["winner_id"].notna() & quali["loser_id"].notna()].assign(q=True)
    chal = chal[chal["winner_id"].notna() & chal["loser_id"].notna()]
    ours = _people(pd.concat([main, quali, chal]))
    files = [f for y in range(2016, 2027) for f in glob.glob(str(S_DIR / f"atp_matches*_{y}.csv"))]
    cols = [f"{w}_{c}" for w in ("winner", "loser") for c in ("id", "name", "age")] + ["tourney_date"]
    sack = _people(pd.concat([pd.read_csv(f, usecols=cols, low_memory=False) for f in files]))
    sack["n"] = sack["name"].map(norm)
    by_name = sack.groupby("n").groups
    by_compact = sack.assign(k=sack["n"].str.replace(" ", "")).groupby("k").groups   # Seongchan Hong = Seong Chan Hong
    born = sack["born"].values.astype("datetime64[D]")
    tokens = [set(w for w in n.split() if len(w) > 2) for n in sack["n"]]
    ids, how = {}, {"name": 0, "birth date": 0, "new": 0, "name but different birth date": 0}
    pairs = []
    for pid, r in ours.iterrows():
        n, b, hit = norm(r["name"]), r["born"], None
        cand = list(by_name.get(n, by_compact.get(n.replace(" ", ""), [])))
        gap = lambda c: abs((sack.at[c, "born"] - b).days) if pd.notna(b) and pd.notna(sack.at[c, "born"]) else 0
        if cand:
            best = min(cand, key=gap)
            if gap(best) <= 400:
                hit = best; how["name"] += 1
            else:
                how["name but different birth date"] += 1
        elif pd.notna(b):
            # Sackmann ages are rounded to 0.1 year, so allow 45 days; the names must share a word
            days = np.abs((born - np.datetime64(b, "D")).astype(float))
            mine = set(w for w in n.split() if len(w) > 2)
            near = [(-len(tokens[i] & mine), days[i], i) for i in np.where(days <= 45)[0] if tokens[i] & mine]
            near.sort()
            # one clear best match only (more shared words than the runner-up, or a shared surname)
            if near and (len(near) == 1 or near[0][0] < near[1][0]) and (r["name"], sack["name"].iloc[near[0][2]]) not in NOT_SAME:
                hit = sack.index[near[0][2]]; how["birth date"] += 1; pairs.append((r["name"], sack.at[hit, "name"]))
        if hit is None:
            how["new"] += 1
        ids[pid] = f"t{pid}" if hit is None else int(hit)
    for d in (main, quali, chal):
        for w in ("winner", "loser"):
            d[f"{w}_id"] = d[f"{w}_id"].map(ids).astype(object)
    return pd.concat([main, quali], ignore_index=True), chal.reset_index(drop=True), {**how, "pairs": pairs}


def _link(t, rows, p1, p2, won, dates, qual):
    """{row: matching record of t}: same two players and winner, tournament start within 21 days, same stage."""
    known = {}
    for i, r in enumerate(t.itertuples(index=False)):
        known.setdefault((str(r.winner_id), str(r.loser_id)), []).append(i)
    tdate = pd.to_datetime(t["tourney_date"].astype(str), format="%Y%m%d").values
    rec = t.to_dict("records")
    p1, p2 = (x.astype("Int64").astype(str).values for x in (p1, p2))
    out = {}
    for i in rows:
        c = known.get((p1[i], p2[i]) if won[i] else (p2[i], p1[i]), [])
        gap = lambda j: abs((tdate[j] - np.datetime64(dates[i])) / np.timedelta64(1, "D"))
        c = [j for j in c if gap(j) <= 21 and rec[j]["q"] == qual[i]]
        if c:
            out[i] = rec[min(c, key=gap)]
    return out


def match_ranks():
    """Every 2026 player ranking printed next to a match (tour, qualifying, Challenger): id (Sackmann), date, rank, points."""
    t, c, _ = load()
    if t is None:
        return pd.DataFrame(columns=["id", "date", "rank", "points"])
    a = pd.concat([t, c])
    x = pd.concat([a[[f"{w}_id", "tourney_date", f"{w}_rank", f"{w}_rank_points"]].set_axis(["id", "date", "rank", "points"], axis=1)
                   for w in ("winner", "loser")])
    x["date"] = pd.to_datetime(x["date"].astype(str), format="%Y%m%d")
    return x[x["rank"].notna()]


def fill_stats(m):
    """For the Dashboard: fill missing 2026 serve stats and match minutes in the atp_mens_singles table.
    Existing values are never overwritten; a match is filled only when both players' stats are complete."""
    t, _, _ = load()
    if t is None:
        return m, 0
    m = m.reset_index(drop=True).copy()
    stats = ("ace", "df", "svpt", "1stIn", "1stWon", "2ndWon", "SvGms", "bpSaved", "bpFaced")
    cols = [f"{s}_{x}" for s in ("p1", "p2") for x in stats]
    rows = np.where((m["season"] == 2026) & m[cols].isna().all(axis=1) & m["p1_winner"].notna())[0]
    won = m["p1_winner"].fillna(False).astype(bool).values
    qual = m["round"].astype(str).str.contains("Qual").values
    idx, vals, mins = [], [], {}
    for i, r in _link(t, rows, m["p1_sack_id"], m["p2_sack_id"], won, m["match_date"].values, qual).items():
        v = [r[f"{w}_{x}"] for w in (("w", "l") if won[i] else ("l", "w")) for x in stats]
        if all(x == x for x in v) and r["w_svpt"] > 0 and r["l_svpt"] > 0:
            idx.append(i); vals.append(v)
        if pd.isna(m["minutes"].iat[i]) and r["minutes"] == r["minutes"] and r["minutes"] > 0:
            mins[i] = r["minutes"]
    if idx:
        new = pd.DataFrame(vals, index=idx, columns=cols)
        for c in cols:
            m.loc[idx, c] = new[c].astype("int64").astype(m[c].dtype)
        v = pd.Series(mins)
        m.loc[v.index, "minutes"] = v.astype("int64").astype(m["minutes"].dtype)
    return m, len(idx)


def fill_tour(df, sack_ids):
    """Fill missing serve stats, rankings, level, best-of and wildcard entries of tour matches in load()'s frame.
    sack_ids: (p1, p2) Sackmann ids per row. Existing values are never overwritten."""
    t, _, _ = load()
    if t is None:
        return df, dict(linked=0)
    df = df.copy()
    level = df["level"].values.astype(object); bo = df["best_of"].values.copy()
    col = {c: df[c].values.copy() for s in ("p1", "p2") for c in [f"{s}_{x}" for x in STATS] + [f"{s}_{x}" for x in ("entry", "rank", "rank_points")]}
    no_level, ev_level, linked, filled, ranks = df["level_missing"].values, {}, 0, 0, 0
    qual = df["round"].astype(str).str.contains("Qual").values
    rows = np.where((df["season"].values == 2026) & (no_level | np.isnan(col["p1_svpt"]) | np.isnan(col["p1_rank"]) | np.isnan(col["p2_rank"])))[0]
    for i, r in _link(t, rows, *sack_ids, df["p1_won"].astype(bool).values, df["date"].values, qual).items():
        won = bool(df["p1_won"].iat[i]); linked += 1
        a, b = ("w", "l") if won else ("l", "w")
        if np.isnan(col["p1_svpt"][i]) and all(r[f"{w}_{x}"] == r[f"{w}_{x}"] for w in "wl" for x in STATS):
            filled += 1
            for s, w in (("p1", a), ("p2", b)):
                for x in STATS:
                    col[f"{s}_{x}"][i] = r[f"{w}_{x}"]
        for s, w in (("p1", "winner" if won else "loser"), ("p2", "loser" if won else "winner")):
            if col[f"{s}_entry"][i] is None and isinstance(r[f"{w}_entry"], str):
                col[f"{s}_entry"][i] = r[f"{w}_entry"]
            if np.isnan(col[f"{s}_rank"][i]) and r[f"{w}_rank"] == r[f"{w}_rank"]:   # rank on the tournament date
                col[f"{s}_rank"][i], col[f"{s}_rank_points"][i] = r[f"{w}_rank"], r[f"{w}_rank_points"]
                ranks += 1
        ev_level.setdefault(df["event_id"].iat[i], []).append(r["tourney_level"])
    # level and best-of belong to the whole event, so rows that could not be linked get them too
    ev = df["event_id"].values
    for i in np.where(no_level & (df["season"].values == 2026))[0]:
        if ev[i] in ev_level:
            v = pd.Series(ev_level[ev[i]]).mode().iat[0]
            level[i] = v if v in ("G", "M", "F") else "A"
            bo[i] = 5.0 if v == "G" and not qual[i] else 3.0
    for c, v in col.items():
        df[c] = v
    df["level"], df["best_of"], df["slam"] = level, bo, level == "G"
    return df, dict(looked_at=len(rows), linked=linked, stats_filled=filled, ranks_filled=ranks)
