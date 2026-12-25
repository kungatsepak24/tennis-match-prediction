#!/usr/bin/env python3
"""Precompute dashboard numbers for every ATP men's singles player and season.

Writes
  dashboard/data/players.json         index: one entry per player (for search) + global info
  dashboard/data/shard_<k>.json       per-player season data and match list, players grouped into 128 shards
                                      (few files: the project sits on an iCloud-synced Desktop)
  dashboard/data/home.json            front page: top 100, form, latest finals
  dashboard/data/finals.json          every final, oldest first
  dashboard/data/tournaments.json     one line per tournament; t_<slug>.json has every main-draw match
Definitions match dashboard_stats.py.
"""
import argparse
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

import predict_tml as TML
from match_results import fix_results

ROOT = Path(__file__).resolve().parent
D, C = ROOT / "espn_data", ROOT / "external" / "charting"
S = ROOT / "external" / "sackmann" / "atp"
OUT = ROOT / "dashboard" / "data"
PLAYED = {"STATUS_FINAL", "STATUS_RETIRED", "STATUS_DEFAULTED"}
SHARDS = 128
SURF = {"Hard": "H", "Clay": "C", "Grass": "G", "Carpet": "P"}
# tournament names: Sackmann's stable names, tidied. ESPN renumbers events and sponsors rename them.
T_NAME = {"Astana": "Almaty", "Tour Finals": "ATP Finals", "Canada Masters": "Canadian Open", "Indian Wells Masters": "Indian Wells",
          "Cincinnati Masters": "Cincinnati", "Miami Masters": "Miami", "Monte Carlo Masters": "Monte-Carlo", "Rome Masters": "Rome",
          "Madrid Masters": "Madrid", "Shanghai Masters": "Shanghai", "Paris Masters": "Paris Masters", "Hamburg Masters": "Hamburg Masters",
          "s Hertogenbosch": "'s-Hertogenbosch", "Bastad": "B\u00e5stad", "Kitzbuhel": "Kitzb\u00fchel", "Dusseldorf": "D\u00fcsseldorf",
          "NextGen Finals": "Next Gen Finals", "Bogota": "Bogot\u00e1", "Sao Paulo": "S\u00e3o Paulo", "Cordoba": "C\u00f3rdoba",
          "Marbella CH": "Marbella", "Parma CH": "Parma", "Estoril": "Estoril", "London Olympics": "Olympics", "Paris Olympics": "Olympics",
          "Rio Olympics": "Olympics", "Antwerp": "European Open", "Murray River Open": "Melbourne", "Pune": "Maharashtra Open", "Chennai": "Maharashtra Open",
          # the same event after a move or a respelling
          "Casablanca": "Marrakech", "Costa Do Sauipe": "S\u00e3o Paulo", "Vina del Mar": "Santiago", "Nur-Sultan": "Almaty", "Brussels": "European Open",
          "Us Open": "US Open", "ATP Rio de Janeiro": "Rio de Janeiro", "Rio De Janeiro": "Rio de Janeiro", "St Petersburg": "St. Petersburg",
          "Adelaide 1": "Adelaide", "Tokyo Olympics": "Olympics", "Masters Cup": "ATP Finals", "Poertschach": "P\u00f6rtschach"}
T_SLAM = {"Australian Open", "Roland Garros", "Wimbledon", "US Open"}
T_1000 = {"Indian Wells", "Miami", "Monte-Carlo", "Madrid", "Rome", "Canadian Open", "Cincinnati", "Shanghai", "Paris Masters", "Hamburg Masters"}
T_500 = {"Rotterdam", "Dallas", "Doha", "Rio de Janeiro", "Acapulco", "Dubai", "Barcelona", "Munich", "Hamburg", "Halle", "Queen's Club",
         "Washington", "Tokyo", "Beijing", "Basel", "Vienna"}
ST = ["ace", "df", "svpt", "1stIn", "1stWon", "2ndWon", "SvGms", "bpSaved", "bpFaced"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().replace("'", "")
    return " ".join(sorted(re.sub(r"[^a-z ]", " ", s.replace("-", " ")).split()))


def pct(a, b):
    return None if not b or pd.isna(b) or pd.isna(a) else round(100 * float(a) / float(b), 1)


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else round(float(o), 2)
    if o is pd.NA or o is pd.NaT:
        return None
    if isinstance(o, pd.Timestamp):
        return str(o.date())
    return o


def score(r):
    out = []
    for i in range(1, 6):
        a, b = r[f"me_set{i}"], r[f"op_set{i}"]
        if pd.isna(a) or pd.isna(b):
            break
        tb = r[f"me_tb{i}"] if a < b else r[f"op_tb{i}"]
        out.append(f"{int(a)}-{int(b)}" + (f"({int(tb)})" if pd.notna(tb) else ""))
    return " ".join(out)


KEPT = set()


def save(name, data):
    """Write a data file only if it changed: the project sits in iCloud, which re-uploads every rewritten file."""
    KEPT.add(name)
    f, text = OUT / name, json.dumps(clean(data), separators=(",", ":"))
    if not f.exists() or f.read_text() != text:
        f.write_text(text)


def winner_score(r):
    """Score from the winner's side, for a row of the one-line-per-match table."""
    p1w, sets = bool(r.p1_winner), []
    for i in range(1, 6):
        a, b = getattr(r, f"p1_set{i}"), getattr(r, f"p2_set{i}")
        if pd.isna(a) or pd.isna(b):
            break
        a, b = (a, b) if p1w else (b, a)
        tb = getattr(r, f"p{'2' if p1w else '1'}_tb{i}") if a > b else getattr(r, f"p{'1' if p1w else '2'}_tb{i}")
        sets.append(f"{int(a)}-{int(b)}" + (f"({int(tb)})" if pd.notna(tb) else ""))
    return " ".join(sets)


def slugify(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower().replace("'", "")
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")


def tournament_names(m):
    """Tournament name for each match (None for team events). Named season by season, because numbers were reused
    (315 was the Masters Cup before Shanghai); seasons the Sackmann files lack take the number's latest name."""
    no = m["event_id"].str.split("-").str[0]
    known = m[m["sack_tourney"].notna()].assign(no=no, nm=m["sack_tourney"].str.strip())
    size = known.groupby(["no", "season"])["nm"].agg(["size", lambda x: x.mode().iat[0]]).set_axis(["n", "nm"], axis=1)
    size = size[size["n"] >= 5]["nm"]                                      # a stray match or two proves nothing
    last = size.groupby("no").last()
    key = pd.Series([size.get((n, y), last.get(n)) for n, y in zip(no, m["season"])], index=m.index, dtype=object)
    name = key.map(lambda k: None if k is None or pd.isna(k) else T_NAME.get(k, k)).astype(object)
    name[((no == "110") & (m["season"] >= 2026)) | ((no == "29") & (m["season"] <= 2009))] = "Lyon indoor"
    name[(name == "D\u00fcsseldorf") & (m["season"] <= 2012)] = None      # World Team Cup
    name[m["tournament"].fillna("").str.contains("Davis Cup")] = None
    return name.where(name.notna(), None)


def write_tournaments(done):
    """tournaments.json + t_<slug>.json: main-draw matches of every edition."""
    d = done[done["tname"].notna() & ~done["round"].fillna("").astype(str).str.startswith("Qualifying") & done["round"].notna()]
    index = []
    for name, g in d.groupby("tname"):
        eds = []
        for y, e in g.groupby("season"):
            fin = e[e["round"].isin(["Final", "Gold Medal Match"])]
            if fin.empty:
                continue
            real = fin.index[-1]          # an abandoned event was once entered with extra "finals"
            rows = [[str(r.match_date.date()), r.p1_id if r.p1_winner else r.p2_id, r.p2_id if r.p1_winner else r.p1_id, winner_score(r),
                     "Semifinal" if r.Index in fin.index and r.Index != real else r.round,
                     None if pd.isna(a := r.p1_seed if r.p1_winner else r.p2_seed) else int(a),
                     None if pd.isna(b := r.p2_seed if r.p1_winner else r.p1_seed) else int(b),
                     {"STATUS_RETIRED": 1, "STATUS_DEFAULTED": 1, "STATUS_WALKOVER": 2}.get(r.status, 0)] for r in e.itertuples()]
            sf = e["surface"].dropna()
            eds.append({"y": int(y), "name": e["tournament"].iloc[-1], "surface": sf.mode().iat[0] if len(sf) else None, "rows": rows})
        if not eds:
            continue
        slug, last = slugify(name), eds[-1]
        champ = next(r for r in reversed(last["rows"]) if r[4] in ("Final", "Gold Medal Match"))
        level = ("Grand Slam" if name in T_SLAM else "Masters 1000" if name in T_1000 else "ATP 500" if name in T_500 else
                 name if name in ("ATP Finals", "Olympics", "Next Gen Finals") else "ATP 250")
        index.append({"slug": slug, "name": name, "official": last["name"], "no": g["event_id"].iloc[-1].split("-")[0], "level": level, "surface": last["surface"], "years": [e["y"] for e in eds],
                      "date": champ[0], "champion": champ[1], "runner_up": champ[2], "score": champ[3]})
        save(f"t_{slug}.json", {"slug": slug, "name": name, "level": level, "editions": eds})
    index.sort(key=lambda t: t["date"][5:])
    save("tournaments.json", index)
    return index


def serve_stats(t, n):
    sw = t["me_1stWon"] + t["me_2ndWon"]
    rw = t["op_svpt"] - t["op_1stWon"] - t["op_2ndWon"]
    return {"matches": int(n),
            "first_in": pct(t["me_1stIn"], t["me_svpt"]),
            "first_won": pct(t["me_1stWon"], t["me_1stIn"]),
            "second_won": pct(t["me_2ndWon"], t["me_svpt"] - t["me_1stIn"]),
            "serve_pts_won": pct(sw, t["me_svpt"]),
            "return_pts_won": pct(rw, t["op_svpt"]),
            "total_pts_won": pct(sw + rw, t["me_svpt"] + t["op_svpt"]),
            "bp_saved": pct(t["me_bpSaved"], t["me_bpFaced"]),
            "bp_converted": pct(t["op_bpFaced"] - t["op_bpSaved"], t["op_bpFaced"]),
            "aces_pm": round(t["me_ace"] / n, 1) if n else None,
            "df_pm": round(t["me_df"] / n, 1) if n else None}


def main(asof=None):
    asof = pd.Timestamp(asof or pd.Timestamp.today()).normalize()
    m = pd.read_parquet(D / "atp_mens_singles.parquet")
    m, swapped, moved = fix_results(m)
    print(f"results corrected: {len(swapped)} winners, {len(moved)} matches moved back a round")
    m, n_tml = TML.fill_stats(m)   # 2026 serve stats the Sackmann files lack
    print(f"serve stats added from TennisMyLife: {n_tml} matches")
    # long view: one row per player per match
    parts = []
    for me, op in (("p1", "p2"), ("p2", "p1")):
        x = m.rename(columns={**{c: "me_" + c[3:] for c in m.columns if c.startswith(me + "_")},
                              **{c: "op_" + c[3:] for c in m.columns if c.startswith(op + "_")}})
        parts.append(x)
    L = pd.concat(parts, ignore_index=True).dropna(subset=["me_id"])
    L["month"] = L["match_date"].dt.month
    P = L[L["status"].isin(PLAYED) & L["me_winner"].notna()].copy()
    P["won"] = P["me_winner"].astype(bool)
    print(f"{L['me_id'].nunique()} players, {len(P)} player-matches played")

    # ---------- player identity ----------
    ident = L.sort_values("match_order").groupby("me_id").agg(
        name=("me_name", lambda x: x.mode().iat[0]), country=("me_country", "last"), hand=("me_hand", "last"),
        height=("me_height_cm", "last"), sack_id=("me_sack_id", lambda x: x.dropna().mode().iat[0] if x.notna().any() else None),
        first=("match_date", "min"), last=("match_date", "max"))
    photos = json.loads((ROOT / "dashboard" / "img" / "players" / "index.json").read_text())
    dob = {}
    core = json.loads((D / "espn_core_atp.json").read_text())
    for pid, a in core["athletes"].items():
        if a and a.get("dateOfBirth"):
            dob[pid] = a["dateOfBirth"][:10]

    # ---------- ranking history: Sackmann weekly (all ranks, to Jun 2026) + ESPN weekly (top 100-150, +4 days) ----------
    rk = pd.concat([pd.read_csv(f) for f in S.glob("atp_rankings_*.csv")]).drop_duplicates(["ranking_date", "player"])
    rk = rk[rk["ranking_date"] >= 20061201]
    sid2pid = {int(v): k for k, v in ident["sack_id"].dropna().items()}
    rk = rk[rk["player"].isin(sid2pid)]
    rk = pd.DataFrame({"pid": rk["player"].map(sid2pid), "date": pd.to_datetime(rk["ranking_date"].astype(str)),
                       "rank": rk["rank"], "points": rk["points"]})
    rows = []
    for d in core["rankings"].values():
        dt = pd.Timestamp(d["date"]).tz_localize(None).normalize() + pd.Timedelta(days=4)
        for r in d["ranks"]:
            pid = r["athlete"]["$ref"].split("/athletes/")[-1].split("?")[0]
            rows.append((pid, dt, r["current"], r["points"]))
    er = pd.DataFrame(rows, columns=["pid", "date", "rank", "points"])
    er = er[er["date"] > rk["date"].max()]  # Sackmann first; ESPN only after Sackmann ends
    R = pd.concat([rk, er]).sort_values(["pid", "date"])
    R["season"] = R["date"].dt.year
    R["month"] = R["date"].dt.month
    r_month = R.groupby(["pid", "season", "month"]).last()
    best_rank = R.groupby("pid")["rank"].min()
    latest = R[R["date"] <= asof].groupby("pid").last()
    latest = latest[latest["date"] >= asof - pd.Timedelta(days=60)]  # "current" rank only if the list is recent

    # ---------- charting (shot distribution) ----------
    cm = pd.read_csv(C / "charting-m-matches.csv", encoding_errors="ignore", dtype=str)
    cm = cm[cm["Date"].str[:4].str.isdigit()]
    name2pid = {norm(n): pid for pid, n in ident["name"].items()}
    shots = pd.read_csv(C / "charting-m-stats-ShotTypes.csv")
    shots = shots[shots["row"].isin(["Fgs", "Bgs", "Net"])].pivot_table(index=["match_id", "player"], columns="row",
                                                                         values="shots", aggfunc="sum").fillna(0)
    ov = pd.read_csv(C / "charting-m-stats-Overview.csv")
    ov = ov[ov["set"] == "Total"].set_index(["match_id", "player"])["serve_pts"]
    sh = shots.join(ov, how="outer").fillna(0).reset_index()
    sh["season"] = sh["match_id"].str[:4].astype(int)
    sh["pid"] = sh["player"].map(lambda n: name2pid.get(norm(n)))
    shot_ps = sh.dropna(subset=["pid"]).groupby(["pid", "season"]).agg(
        n=("match_id", "nunique"), fh=("Fgs", "sum"), bh=("Bgs", "sum"), net=("Net", "sum"), sv=("serve_pts", "sum"))

    # ---------- per player-season aggregates ----------
    stat_cols = [f"me_{s}" for s in ST] + [f"op_{s}" for s in ST]
    withstats = P.dropna(subset=["me_svpt", "op_svpt"])
    withstats = withstats[withstats["me_svpt"] > 0]
    sv = withstats.groupby(["me_id", "season"])[stat_cols].sum()
    sv_n = withstats.groupby(["me_id", "season"]).size()
    sv_m = withstats.groupby(["me_id", "season", "month"])[["me_1stIn", "me_svpt"]].sum()
    wl = P.groupby(["me_id", "season"])["won"].agg(["sum", "size"])
    wl_m = P.groupby(["me_id", "season", "month"])["won"].agg(["sum", "size"])
    surf = P.groupby(["me_id", "season", "surface"])["won"].agg(["sum", "size"])
    titles = P[(P["round"] == "Final") & P["won"]].groupby(["me_id", "season"])["tournament"].apply(list)
    finals = P[P["round"] == "Final"].groupby(["me_id", "season"]).size()
    lastm = P.sort_values("match_order").groupby(["me_id", "season"]).tail(1).set_index(["me_id", "season"])
    up = L[(L["status"] == "STATUS_SCHEDULED") & (L["date"].dt.tz_convert(None) >= asof)].sort_values("date")
    up = up.groupby("me_id").head(1).set_index("me_id")
    rec8 = P.sort_values("match_order").groupby(["me_id", "season"]).tail(8)
    recent = {k: [{"date": r.match_date, "opp": r.op_name, "opp_id": r.op_id, "won": bool(r.won), "score": score(r),
                   "round": r["round"], "tournament": r.tournament} for _, r in g.iterrows()]
              for k, g in rec8.groupby(["me_id", "season"])}
    top_opp = P[P["won"] & P["op_rank"].notna()].sort_values("op_rank").groupby(["me_id", "season"]).head(1).set_index(["me_id", "season"])

    t = pd.read_csv(D / "tournaments_clean.csv", parse_dates=["start", "end"])
    t = t[t["tour"].isin(["atp", "both"]) & (t["start"].dt.tz_convert(None) > asof)].sort_values("start")
    next_t = None if t.empty else {"name": t.iloc[0]["name"], "start": str(t.iloc[0].start.date()), "end": str(t.iloc[0].end.date())}

    # ---------- finished matches, one line each ----------
    done = m[m["status"].isin(PLAYED | {"STATUS_WALKOVER"}) & m["p1_winner"].notna()].sort_values("match_order")
    done = done[done["p1_winner"].astype(bool) != done["p2_winner"].astype("boolean").fillna(False).astype(bool)].copy()  # ESPN names no winner for a few old matches: leave them out
    done["tname"] = tournament_names(done)
    tours = write_tournaments(done)               # draws include walkovers; everything below counts played matches only
    done = done[done["status"].isin(PLAYED)]
    slugs = {t["name"]: (t["slug"], set(t["years"])) for t in tours}
    mine, finals_list = {}, []
    for r in done.itertuples(index=False):
        w, l = (r.p1_id, r.p2_id) if r.p1_winner else (r.p2_id, r.p1_id)
        rnd, day, sc = r.round if isinstance(r.round, str) else "", str(r.match_date.date()), winner_score(r)
        sf = SURF.get(r.surface, "") if isinstance(r.surface, str) else ""
        slug, years = slugs.get(r.tname, (None, ()))
        ev = (r.tournament, slug if r.season in years else None)
        for me, op, won in ((w, l, 1), (l, w, 0)):
            mine.setdefault(me, []).append([day, op, won, sc, ev, sf, rnd, int(r.season)])
        if rnd == "Final":
            finals_list.append({"date": day, "winner": w, "loser": l, "score": sc, "tournament": r.tournament, "slug": ev[1], "surface": r.surface, "season": int(r.season)})

    credits_f = ROOT / "dashboard" / "img" / "players" / "credits.json"
    credit = json.loads(credits_f.read_text()) if credits_f.exists() else {}
    lists_of = dict(list(R[R["date"] <= asof].groupby(["pid", "season"], sort=False)))     # looked up once per player and season below
    surf_of = {}
    for (pp, ss, sf), r in surf.iterrows():
        surf_of.setdefault((pp, ss), []).append((sf, r["sum"], r["size"]))
    shards = {k: {} for k in range(SHARDS)}
    index, has_wl = [], set(wl.index.get_level_values(0))
    for pid, info in ident.iterrows():
        if pid not in has_wl:
            continue
        seasons = {}
        for season in sorted(wl.loc[pid].index):
            w, n = wl.loc[(pid, season)]
            prev = wl.loc[(pid, season - 1)] if (pid, season - 1) in wl.index else None
            months = []
            for mo in range(1, 13):
                k = (pid, season, mo)
                rm = r_month.loc[(pid, season, mo)] if (pid, season, mo) in r_month.index else None
                if k not in wl_m.index and rm is None:
                    continue
                mw, mn = wl_m.loc[k] if k in wl_m.index else (None, 0)
                s1 = sv_m.loc[k] if k in sv_m.index else None
                months.append({"m": MONTHS[mo - 1], "played": int(mn), "win_pct": pct(mw, mn) if mn else None,
                               "first_in": pct(s1["me_1stIn"], s1["me_svpt"]) if s1 is not None else None,
                               "rank": None if rm is None else rm["rank"], "points": None if rm is None else rm["points"]})
            serve = serve_stats(sv.loc[(pid, season)], sv_n.loc[(pid, season)]) if (pid, season) in sv.index else None
            serve_prev = serve_stats(sv.loc[(pid, season - 1)], sv_n.loc[(pid, season - 1)]) if (pid, season - 1) in sv.index else None
            lm = lastm.loc[(pid, season)]
            # ranking: latest list in that season (current season: latest on/before today)
            rs = lists_of.get((pid, season), R.iloc[:0])
            rank = None
            if len(rs):
                r_last = rs.iloc[-1]
                r_prior = rs[rs["date"] <= r_last["date"] - pd.Timedelta(days=28)]
                rank = {"rank": r_last["rank"], "points": r_last["points"], "date": r_last["date"],
                        "change_4w": (r_last["points"] - r_prior.iloc[-1]["points"]) if len(r_prior) else None}
            sp = shot_ps.loc[(pid, season)] if (pid, season) in shot_ps.index else None
            shot = None
            if sp is not None and (sp.fh + sp.bh + sp.net + sp.sv) > 0:
                tot = sp.fh + sp.bh + sp.net + sp.sv
                shot = {"charted": sp.n, "forehand": pct(sp.fh, tot), "backhand": pct(sp.bh, tot),
                        "serve": pct(sp.sv, tot), "volley": pct(sp.net, tot)}
            surfaces = {}
            for sf, won, n_sf in surf_of.get((pid, season), []):
                surfaces[sf] = {"w": won, "l": n_sf - won}
            to = top_opp.loc[(pid, season)] if (pid, season) in top_opp.index else None
            seasons[str(season)] = {
                "w": w, "l": n - w, "win_pct": pct(w, n),
                "win_pct_change": round(pct(w, n) - pct(*prev), 1) if prev is not None else None,
                "months": months, "rank": rank, "serve": serve,
                "serve_change": None if not serve or not serve_prev else
                {k: round(serve[k] - serve_prev[k], 1) for k in serve if k not in ("matches", "aces_pm", "df_pm")
                 and serve[k] is not None and serve_prev[k] is not None},
                "titles": titles.get((pid, season), []), "finals": int(finals.get((pid, season), 0)),
                "surfaces": surfaces, "shots": shot, "recent": recent.get((pid, season), []),
                "best_win": None if to is None else {"name": to.op_name, "rank": to.op_rank, "tournament": to.tournament},
                "last_match": {"date": lm.match_date, "tournament": lm.tournament, "round": lm["round"],
                               "surface": lm.surface, "opp": lm.op_name, "opp_id": lm.op_id, "opp_country": lm.op_country,
                               "won": bool(lm.won), "score": score(lm),
                               "minutes": None if pd.isna(lm.minutes) else int(lm.minutes)}}
        u = up.loc[pid] if pid in up.index else None
        cur = latest.loc[pid] if pid in latest.index else None
        rec = {"id": pid, "name": info["name"], "country": info["country"], "hand": info["hand"],
               "height": info["height"], "dob": dob.get(pid), "photo": bool(photos.get(pid)),
               "best_rank": best_rank.get(pid), "first": info["first"], "last": info["last"],
               "current": None if cur is None else {"rank": cur["rank"], "points": cur["points"], "date": cur["date"]},
               "upcoming": None if u is None else {"date": u["date"], "tournament": u.tournament, "opp": u.op_name, "opp_id": u.op_id},
               "seasons": seasons}
        evs = list(dict.fromkeys(x[4] for x in mine.get(pid, [])))        # match list: tournaments kept once, rows point at them
        eix = {e: i for i, e in enumerate(evs)}
        rec["events"], rec["matches"] = evs, [x[:4] + [eix[x[4]]] + x[5:] for x in mine.get(pid, [])]
        if pid in credit:
            rec["credit"] = credit[pid]
        shards[int(pid) % SHARDS][pid] = rec
        total_w = sum(s["w"] for s in seasons.values())
        total_l = sum(s["l"] for s in seasons.values())
        index.append({"id": pid, "name": info["name"], "country": info["country"], "photo": rec["photo"],
                      "rank": None if cur is None else cur["rank"], "best": rec["best_rank"],
                      "seasons": [int(x) for x in seasons], "wl": [total_w, total_l], "last": info["last"]})

    OUT.mkdir(parents=True, exist_ok=True)
    for k, v in shards.items():
        save(f"shard_{k}.json", v)
    index.sort(key=lambda r: (r["rank"] is None, r["rank"] or 0, -sum(r["wl"])))
    meta = {"asof": str(asof.date()), "shards": SHARDS, "next_tournament": next_t,
            "sources": ["ESPN (results, rankings, photos)", "Jeff Sackmann tennis_atp (CC BY-NC-SA 4.0)",
                        "TennisMyLife (2026 serve stats; personal, non-commercial use)",
                        "Match Charting Project (CC BY-NC-SA 4.0)",
                        "Wikimedia Commons photos: see dashboard/img/players/credits.json"]}
    save("players.json", {"meta": meta, "players": index})
    # ---------- front page ----------
    lists = R[R["date"] <= asof]
    before = lists[lists["date"] <= latest["date"].max() - pd.Timedelta(days=28)].groupby("pid").last()
    last_day = done["match_date"].max()
    form_from = str((last_day - pd.Timedelta(days=70)).date())
    ranking = []
    for r in index:
        if not r["rank"] or r["rank"] > 100:
            continue
        x, rows = latest.loc[r["id"]], mine.get(r["id"], [])
        now = [z for z in rows if z[7] == int(last_day.year)]
        lately = [z for z in rows if z[0] >= form_from]
        ranking.append({"id": r["id"], "rank": x["rank"], "points": x["points"], "was": before["rank"].get(r["id"]),
                        "w": sum(z[2] for z in now), "l": sum(1 - z[2] for z in now), "t": len(titles.get((r["id"], int(last_day.year)), [])), "form": [z[2] for z in rows[-10:]],
                        "lately": [sum(z[2] for z in lately), sum(1 - z[2] for z in lately)]})
    home = {"season": int(last_day.year), "last_match": str(last_day.date()), "ranking_date": latest["date"].max(), "form_from": form_from,
            "ranking": ranking, "finals": finals_list[-12:][::-1]}
    # the race for No. 1: every ranking list of the season for the current top five
    yr = lists[(lists["date"] >= f"{int(last_day.year)}-01-01") & lists["pid"].isin([r["id"] for r in ranking[:5]])]
    pts = yr.pivot_table(index="date", columns="pid", values="points", aggfunc="last").sort_index()
    home["race"] = {"dates": [str(pd.Timestamp(d).date()) for d in pts.index], "points": {p: list(pts[p]) for p in pts.columns}}
    save("home.json", home)
    save("finals.json", [[f["date"], f["winner"], f["loser"], f["score"], f["tournament"], SURF.get(f["surface"], "") if isinstance(f["surface"], str) else "", f["slug"], f["season"]] for f in finals_list])
    # surface per ESPN tournament number (event id = <number>-<year>), latest known edition; all tours
    allm = pd.read_parquet(D / "matches_enriched.parquet", columns=["event_id", "season", "surface"]).dropna()
    allm["event_no"] = allm["event_id"].str.split("-").str[0]
    ev = allm.sort_values("season").groupby("event_no")["surface"].agg(lambda x: x.iloc[-1])
    save("events.json", ev.to_dict())
    for old in [*OUT.glob("shard_*.json"), *OUT.glob("t_*.json")]:      # left over from an earlier layout
        if old.name not in KEPT:
            old.unlink()
    print(f"{len(done)} finished matches; {len(tours)} tournaments; events.json: {len(ev)} tournaments with a surface")

    size = sum(f.stat().st_size for f in OUT.glob("*.json")) / 1e6
    top100 = [r for r in index if r["rank"] and r["rank"] <= 100]
    print(f"Wrote {len(index)} players into {SHARDS} shards + index ({size:.1f} MB). "
          f"Current top 100 with a photo: {sum(r['photo'] for r in top100)}/{len(top100)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", help="day the results were pulled (YYYY-MM-DD); use when rebuilding without new results")
    main(ap.parse_args().asof)
