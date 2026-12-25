#!/usr/bin/env python3
"""Build the public website from openly licensed data only.

    python3 build_public_site.py --work <folder>             everything: data, models, pages
    python3 build_public_site.py --work <folder> --pages     only the pages, from data built before

The private site (dashboard/) uses ESPN and TennisMyLife data that may not be republished. This script never reads
either. It makes a match table from Jeff Sackmann's files (CC BY-NC-SA 4.0) in the format the other scripts expect,
runs copies of those scripts on it inside the work folder (one small change, for team events), and writes the finished site to <folder>/site.

The open files give the day a tournament started, not the day of each match, so match dates are estimated from the
round. They end with Roland Garros 2026.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SACK, CHART = ROOT / "external" / "sackmann" / "atp", ROOT / "external" / "charting"
SCRIPTS = ["match_results.py", "predict_tml.py", "predict_elo.py", "predict_rating.py", "predict_model.py", "predict_score.py", "build_dashboard_data.py"]
STATS = ["ace", "df", "svpt", "1stIn", "1stWon", "2ndWon", "SvGms", "bpSaved", "bpFaced"]
TEAM = {"ATP Cup": "ATP Cup", "Atp Cup": "ATP Cup", "United Cup": "United Cup", "World Team Cup": "World Team Cup"}
REPO = "https://github.com/kungatsepak24/tennis-match-prediction"

# days after the start of the tournament on which each round is usually played
WEEK = {"R64": 0, "R32": 1, "R16": 3, "QF": 4, "SF": 5, "F": 6, "BR": 6, "RR": 2, "ER": 0}
TWO_WEEKS = {"R128": 1, "R64": 3, "R32": 5, "R16": 7, "QF": 8, "SF": 10, "F": 11}
SLAM = {"R128": 0, "R64": 2, "R32": 4, "R16": 6, "QF": 8, "SF": 11, "F": 13}


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().replace("'", "")
    return " ".join(sorted(re.sub(r"[^a-z ]", " ", s.replace("-", " ")).split()))


def country_names():
    """IOC code -> the country name the site's pages use (js/site.js keeps the list)."""
    text = (ROOT / "dashboard" / "js" / "site.js").read_text()
    pairs = re.search(r'fromEntries\("([^"]+)"', text).group(1).split(",")
    return {**{code: name for name, code in (p.split(":") for p in pairs)}, "LIB": "Lebanon", "BAH": "Bahamas", "TOG": "Togo"}


def round_names(m):
    """R128, R64 ... -> Round 1, Round 2 ..., counted from the first round of each event."""
    order = ["R128", "R64", "R32", "R16"]
    first = m[m["round"].isin(order)].assign(k=lambda d: d["round"].map(order.index)).groupby("tourney_id")["k"].min()
    k = m["round"].map({r: i for i, r in enumerate(order)}) - m["tourney_id"].map(first) + 1
    fixed = {"QF": "Quarterfinal", "SF": "Semifinal", "F": "Final", "RR": "Group Stage", "ER": "Round 1", "BR": "Bronze Medal Match"}
    name = m["round"].map(fixed).where(k.isna(), "Round " + k.fillna(0).astype(int).astype(str))
    name = name.mask((m["round"] == "F") & (m["tourney_level"] == "O"), "Gold Medal Match")
    return name.mask(m["tourney_name"].isin(set(TEAM.values())), "Group Stage")       # team events have no draw


def match_table():
    """All tour-level main-draw matches since 2007, one row per match, in the shape of atp_mens_singles.parquet."""
    m = pd.concat([pd.read_csv(f, low_memory=False).assign(season=int(f.stem[-4:])) for f in sorted(SACK.glob("atp_matches_2*.csv"))], ignore_index=True)
    m = m[(m["tourney_level"] != "D") & (m["tourney_name"] != "Laver Cup")].reset_index(drop=True)      # Davis Cup and exhibitions
    m["tourney_name"] = m["tourney_name"].str.strip().replace(TEAM)
    m.loc[(m["tourney_name"] == "Dusseldorf") & (m["season"] <= 2012), "tourney_name"] = "World Team Cup"
    m.loc[(m["tourney_name"] == "Lyon") & (m["season"] <= 2009), "tourney_name"] = "Lyon indoor"         # another event of the same name
    olympics = m["tourney_name"].str.contains("Olympics")
    m.loc[olympics, ["tourney_name", "tourney_level"]] = ["Olympics", "O"]                                # some years are filed as a normal event

    start = pd.to_datetime(m["tourney_date"].astype(str))
    size = pd.to_numeric(m["draw_size"], errors="coerce").fillna(32)
    day = np.where(m["tourney_level"] == "G", m["round"].map(SLAM), np.where(size >= 96, m["round"].map(TWO_WEEKS), m["round"].map(WEEK)))
    m["match_date"] = start + pd.to_timedelta(pd.Series(day, index=m.index).fillna(0), unit="D")
    m["round_name"] = round_names(m)
    order = {r: i for i, r in enumerate(["ER", "R128", "R64", "R32", "RR", "R16", "QF", "SF", "BR", "F"])}
    m = m.assign(o=m["round"].map(order)).sort_values(["match_date", "tourney_id", "o", "match_num"], kind="stable").reset_index(drop=True)

    # one number per tournament name, the same every year (the source changes its own numbers)
    from build_dashboard_data import T_NAME
    usual = m["tourney_name"].map(lambda n: T_NAME.get(n, n))
    number = {n: 1001 + i for i, n in enumerate(sorted(usual.unique()))}
    # two events that share a usual name in one year (moved or doubled in 2020 and 2021) need different numbers
    seen, no = {}, []
    for n, raw, y in zip(usual, m["tourney_name"], m["season"]):
        k = seen.setdefault((n, y), {}).setdefault(raw, len(seen[(n, y)]))
        no.append(number[n] + 1000 * k)

    # player 1 is the one with the lower id, so the order says nothing about the result
    p1w = (m["winner_id"] < m["loser_id"]).values
    pick = lambda w, l: np.where(p1w, m[w], m[l])
    other = lambda w, l: np.where(p1w, m[l], m[w])
    ioc, out = country_names(), {}
    out["match_order"] = out["match_id"] = np.arange(len(m))
    out["match_date"], out["date"] = m["match_date"], m["match_date"].dt.tz_localize("UTC")
    out["season"], out["event_id"] = m["season"].astype("Int16"), [f"{a}-{y}" for a, y in zip(no, m["season"])]
    out["tournament"], out["sack_tourney"] = usual, m["tourney_name"]
    out["round"] = m["round_name"]
    s = m["score"].fillna("").astype(str)
    out["status"] = np.select([s.str.contains("W/O", case=False), s.str.contains("RET", case=False), s.str.contains("DEF", case=False)],
                              ["STATUS_WALKOVER", "STATUS_RETIRED", "STATUS_DEFAULTED"], "STATUS_FINAL")
    out["surface"], out["tourney_level"], out["best_of"] = m["surface"], m["tourney_level"], m["best_of"]
    out["minutes"], out["result_conflict"] = m["minutes"], False
    for side, val, won in (("p1", pick, p1w), ("p2", other, ~p1w)):
        out[f"{side}_id"] = val("winner_id", "loser_id").astype(int).astype(str)
        out[f"{side}_sack_id"] = val("winner_id", "loser_id").astype(int)
        out[f"{side}_winner"] = won
        out[f"{side}_name"] = val("winner_name", "loser_name")
        out[f"{side}_country"] = [ioc.get(c, c) for c in val("winner_ioc", "loser_ioc")]
        for new, old in (("seed", "seed"), ("entry", "entry"), ("hand", "hand"), ("height_cm", "ht"), ("age", "age"), ("rank", "rank"), ("rank_points", "rank_points")):
            out[f"{side}_{new}"] = val(f"winner_{old}", f"loser_{old}")
        for c in STATS:
            out[f"{side}_{c}"] = val(f"w_{c}", f"l_{c}")

    # "7-6(5) 4-6 [10-8]" from the winner's side -> games per set for each player; the number in brackets is the loser's points
    g = np.full((len(m), 5, 4), np.nan)
    for i, text in enumerate(s):
        for k, (a, b, tb) in enumerate(re.findall(r"(\d+)-(\d+)(?:\((\d+)\))?", text)[:5]):
            a, b = int(a), int(b)
            g[i, k, 0], g[i, k, 1] = (a, b) if p1w[i] else (b, a)
            if tb:
                g[i, k, 2 if (g[i, k, 0] < g[i, k, 1]) else 3] = int(tb)
    for k in range(5):
        for j, c in enumerate(("p1_set", "p2_set", "p1_tb", "p2_tb")):
            out[f"{c}{k + 1}"] = g[:, k, j]
    out["sets_played"] = np.isfinite(g[:, :, 0]).sum(axis=1)

    t = pd.DataFrame(out)
    whole = [c for c in t if re.search(r"_(seed|set\d|tb\d|rank|rank_points|height_cm|sack_id)$", c) or c[3:] in STATS] + ["minutes", "best_of", "sets_played"]
    for c in whole:
        t[c] = pd.to_numeric(t[c], errors="coerce").round().astype("Int64")
    for c in ("p1_winner", "p2_winner"):
        t[c] = t[c].astype("boolean")
    for c in ("p1_age", "p2_age"):
        t[c] = pd.to_numeric(t[c], errors="coerce").astype(float)
    for c in ("round", "surface", "tourney_level", "p1_entry", "p2_entry", "p1_hand", "p2_hand", "tournament", "sack_tourney", "event_id"):
        t[c] = t[c].astype(object).where(t[c].notna(), None).astype("string")
    return t


def prepare(work):
    """Work folder with copies of the scripts and only open data in it."""
    for d in ("espn_data/predict", "external", "dashboard/data", "dashboard/img/players/small"):
        (work / d).mkdir(parents=True, exist_ok=True)
    for name, src in (("sackmann", SACK.parent), ("charting", CHART)):
        link = work / "external" / name
        if not link.exists():
            link.symlink_to(src)
    for f in SCRIPTS:
        shutil.copy(ROOT / f, work / f)
    f = work / "build_dashboard_data.py"                                  # team events have no draw page
    text = f.read_text()
    assert 'str.contains("Davis Cup")' in text
    f.write_text(text.replace('str.contains("Davis Cup")', 'str.contains("Davis Cup|ATP Cup|United Cup|World Team Cup")'))

    D = work / "espn_data"                                                # the folder name the scripts expect; no ESPN data in it
    t = match_table()
    t.to_parquet(D / "atp_mens_singles.parquet", index=False)
    t[["event_id", "season", "surface"]].to_parquet(D / "matches_enriched.parquet", index=False)
    pd.DataFrame([dict(tour="none", name="", start="2000-01-01T00:00Z", end="2000-01-02T00:00Z")]).to_csv(D / "tournaments_clean.csv", index=False)

    people = pd.read_csv(SACK / "atp_players.csv", low_memory=False).set_index("player_id")
    played = set(t["p1_sack_id"]) | set(t["p2_sack_id"])
    born = pd.to_datetime(people["dob"].dropna().astype(int).astype(str), format="%Y%m%d", errors="coerce").dropna()
    lists = pd.concat([pd.read_csv(f) for f in SACK.glob("atp_rankings_*.csv")]).drop_duplicates(["ranking_date", "player"])
    last = lists[lists["ranking_date"] == lists["ranking_date"].max()].nsmallest(150, "rank")
    asof = pd.to_datetime(str(last["ranking_date"].iloc[0]))
    core = {"athletes": {str(i): {"dateOfBirth": str(d.date())} for i, d in born.items() if i in played},
            "rankings": {"last": {"date": str((asof - pd.Timedelta(days=4)).date()),       # the scripts add four days
                                  "ranks": [{"athlete": {"$ref": f"/athletes/{int(r.player)}"}, "current": int(r.rank), "points": int(r.points)}
                                            for r in last.itertuples()]}}}
    (D / "espn_core_atp.json").write_text(json.dumps(core))

    # only the photos with a free licence, renamed to the open data's player ids
    src = ROOT / "dashboard" / "img" / "players"
    ids = {}
    for side in ("p1", "p2"):
        ids.update({norm(n): i for n, i in zip(t[f"{side}_name"], t[f"{side}_id"])})
    credit, missing = {}, []
    dst = work / "dashboard" / "img" / "players"
    for old, c in json.loads((src / "credits.json").read_text()).items():
        new = ids.get(norm(c["player"]))
        if not new or not c.get("lic", "").startswith("CC BY"):
            missing.append(c["player"]); continue
        shutil.copy(src / f"{old}.png", dst / f"{new}.png")
        shutil.copy(src / "small" / f"{old}.webp", dst / "small" / f"{new}.webp")
        credit[new] = c
    (dst / "credits.json").write_text(json.dumps(credit, ensure_ascii=False))
    (dst / "index.json").write_text(json.dumps({i: True for i in credit}))
    print(f"{len(t):,} matches, {t['match_date'].min().date()} to {t['match_date'].max().date()}; rankings of {asof.date()}; "
          f"{len(credit)} free photos" + (f"; no player found for {missing}" if missing else ""))
    return str(asof.date())


def run(work, *cmd):
    print("\n>", " ".join(cmd), flush=True)
    subprocess.run([sys.executable, *cmd], cwd=work, check=True)


def main():
    ap = argparse.ArgumentParser(description="Build the public website from openly licensed data only.")
    ap.add_argument("--work", required=True, type=Path, help="folder for the build (outside the project is best)")
    ap.add_argument("--pages", action="store_true", help="only make the pages again")
    a = ap.parse_args()
    work = a.work.resolve()
    if not a.pages:
        asof = prepare(work)
        run(work, "predict_elo.py")
        run(work, "predict_model.py")
        run(work, "predict_score.py", "--cached")
        run(work, "build_dashboard_data.py", "--asof", asof)
    from public_pages import make_pages
    make_pages(ROOT / "dashboard", work, work / "site", REPO)


if __name__ == "__main__":
    main()
