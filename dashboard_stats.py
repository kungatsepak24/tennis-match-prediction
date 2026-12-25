#!/usr/bin/env python3
"""Compute every number on the 'Tennis Performance Dashboard' design for one ATP player + season.

usage: python3 dashboard_stats.py "Jannik Sinner" 2026 [--asof 2026-11-27]

Data
  espn_data/atp_mens_singles.parquet       results, rank/points, serve & return stats, minutes (atp_mens_singles.py)
  espn_data/tournaments_clean.csv          tournament calendar (next tournament)
  external/charting/charting-m-*.csv       Match Charting Project (CC BY-NC-SA 4.0): shot distribution
Writes espn_data/dashboard_<player>_<season>.json
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
D, C = ROOT / "espn_data", ROOT / "external" / "charting"
PLAYED = {"STATUS_FINAL", "STATUS_RETIRED", "STATUS_DEFAULTED"}  # walkovers are not played matches


def player_view(m, pid):
    """One row per match from the player's point of view (me_* / op_* columns)."""
    out = []
    for me, op in (("p1", "p2"), ("p2", "p1")):
        x = m[m[f"{me}_id"] == pid].copy()
        ren = {c: "me_" + c[3:] for c in x.columns if c.startswith(f"{me}_")}
        ren.update({c: "op_" + c[3:] for c in x.columns if c.startswith(f"{op}_")})
        out.append(x.rename(columns=ren))
    return pd.concat(out).sort_values("match_order")


def pct(a, b):
    return round(100 * a / b, 1) if b else None


def serve_block(v):
    s = v.dropna(subset=["me_svpt", "op_svpt"])
    s = s[s["me_svpt"] > 0]
    if s.empty:
        return {"matches_with_stats": 0}
    t = s[[c for c in s.columns if c.startswith(("me_", "op_"))]].sum(numeric_only=True)
    serve_won = t.me_1stWon + t.me_2ndWon
    return_won = t.op_svpt - t.op_1stWon - t.op_2ndWon
    return {
        "matches_with_stats": len(s),
        "first_serve_in_pct": pct(t.me_1stIn, t.me_svpt),
        "first_serve_won_pct": pct(t.me_1stWon, t.me_1stIn),
        "second_serve_won_pct": pct(t.me_2ndWon, t.me_svpt - t.me_1stIn),
        "service_points_won_pct": pct(serve_won, t.me_svpt),          # "serve efficiency"
        "return_points_won_pct": pct(return_won, t.op_svpt),
        "total_points_won_pct": pct(serve_won + return_won, t.me_svpt + t.op_svpt),
        "break_points_saved_pct": pct(t.me_bpSaved, t.me_bpFaced),
        "break_points_converted_pct": pct(t.op_bpFaced - t.op_bpSaved, t.op_bpFaced),
        "aces_per_match": round(t.me_ace / len(s), 1),
        "double_faults_per_match": round(t.me_df / len(s), 1),
    }


def fmt_score(r):
    sets = []
    for i in range(1, 6):
        a, b = r.get(f"me_set{i}"), r.get(f"op_set{i}")
        if pd.isna(a) or pd.isna(b):
            break
        tb = r.get(f"me_tb{i}") if a < b else r.get(f"op_tb{i}")
        sets.append(f"{int(a)}-{int(b)}" + (f"({int(tb)})" if pd.notna(tb) else ""))
    return " ".join(sets)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("player")
    ap.add_argument("season", type=int)
    ap.add_argument("--asof", default=pd.Timestamp.today().strftime("%Y-%m-%d"))
    a = ap.parse_args()
    asof = pd.Timestamp(a.asof)

    m = pd.read_parquet(D / "atp_mens_singles.parquet")
    names = pd.concat([m[["p1_id", "p1_name"]].set_axis(["id", "name"], axis=1),
                       m[["p2_id", "p2_name"]].set_axis(["id", "name"], axis=1)])
    hits = names[names["name"].str.lower() == a.player.lower()]
    if hits.empty:
        raise SystemExit(f"player not found: {a.player}")
    pid = hits["id"].mode().iat[0]
    v = player_view(m, pid)
    v = v[v["match_date"] <= asof]
    played = v[v["status"].isin(PLAYED) & v["me_winner"].notna()]
    cur = played[played["season"] == a.season]
    prev = played[played["season"] == a.season - 1]
    out = {"player": a.player, "espn_id": pid, "season": a.season, "asof": str(asof.date())}

    # --- header: rank, points, photo - from the latest weekly list on/before asof (ESPN lists, top 100-150;
    #     their dates sit 4 days before the official Monday list - see atp_mens_singles.py alignment check)
    core = json.loads((D / "espn_core_atp.json").read_text())["rankings"]
    lists = []
    for d in core.values():
        dt = pd.Timestamp(d["date"]).tz_localize(None).normalize() + pd.Timedelta(days=4)
        me = [r for r in d["ranks"] if r["athlete"]["$ref"].split("/athletes/")[-1].split("?")[0] == pid]
        lists.append((dt, me[0] if me else None))
    lists = sorted(x for x in lists if x[0] <= asof)
    if lists and lists[-1][1]:
        dt, r = lists[-1]
        prior = [x for x in lists if x[0] <= dt - pd.Timedelta(days=28)]
        p_pts = prior[-1][1]["points"] if prior and prior[-1][1] else None
        out["ranking"] = {"rank": int(r["current"]), "points": int(r["points"]), "list_date": str(dt.date()),
                          "points_change_4w": int(r["points"] - p_pts) if p_pts is not None else None, "source": "espn"}
    else:  # outside ESPN's top 100-150: fall back to the last pre-match rank we have
        rk = v.dropna(subset=["me_rank"]).sort_values("match_date")
        out["ranking"] = None if rk.empty else {
            "rank": int(rk.iloc[-1].me_rank), "points": int(rk.iloc[-1].me_rank_points),
            "list_date": str(rk.iloc[-1].me_rank_date.date()), "points_change_4w": None,
            "source": rk.iloc[-1].me_rank_source}
    out["photo_url"] = f"https://a.espncdn.com/i/headshots/tennis/players/full/{pid}.png"

    # --- KPI tiles: win rate, 1st serve %
    wr = lambda x: pct(int(x["me_winner"].sum()), len(x))
    out["win_rate"] = {"pct": wr(cur), "record": f"{int(cur.me_winner.sum())}-{int((~cur.me_winner).sum())}",
                       "change_vs_prev_season": round(wr(cur) - wr(prev), 1) if len(cur) and len(prev) else None}
    sv_cur, sv_prev = serve_block(cur), serve_block(prev)
    out["serve_return"] = sv_cur
    out["serve_return_change_vs_prev_season"] = {k: round(sv_cur[k] - sv_prev[k], 1) for k in sv_cur
                                                 if k.endswith("_pct") and sv_cur.get(k) is not None and sv_prev.get(k) is not None}
    out["stats_coverage"] = f"{sv_cur.get('matches_with_stats', 0)} of {len(cur)} matches"

    # --- season performance: win % by month (+ the KPI sparkline)
    cm = cur.assign(month=cur["match_date"].dt.strftime("%b"), mnum=cur["match_date"].dt.month)
    out["season_performance_monthly"] = [
        {"month": g.month.iat[0], "played": len(g), "win_pct": wr(g)} for _, g in cm.groupby("mnum")]

    # --- last match
    if len(played):
        r = played.iloc[-1]
        out["last_match"] = {
            "date": str(r.match_date.date()), "tournament": r.tournament, "round": r["round"], "surface": r.surface,
            "opponent": r.op_name, "opponent_country": r.op_country, "result": "Won" if r.me_winner else "Lost",
            "score": fmt_score(r), "duration_min": None if pd.isna(r.minutes) else int(r.minutes)}

    # --- upcoming match / next tournament
    up = v[(v["status"] == "STATUS_SCHEDULED") & (v["date"].dt.tz_convert(None) >= asof)]
    out["upcoming_match"] = None if up.empty else {
        "datetime_utc": str(up.iloc[0].date), "tournament": up.iloc[0].tournament, "opponent": up.iloc[0].op_name}
    t = pd.read_csv(D / "tournaments_clean.csv", parse_dates=["start", "end"])
    t = t[t["tour"].isin(["atp", "both"]) & (t["start"].dt.tz_convert(None) > asof)].sort_values("start")
    out["next_tournament"] = None if t.empty else {
        "name": t.iloc[0]["name"], "start": str(t.iloc[0].start.date()), "end": str(t.iloc[0].end.date())}

    # --- shot distribution (Match Charting Project; only charted matches)
    cm_m = pd.read_csv(C / "charting-m-matches.csv", encoding_errors="ignore", dtype=str)
    mine = cm_m[((cm_m["Player 1"] == a.player) | (cm_m["Player 2"] == a.player)) &
                cm_m["Date"].str.startswith(str(a.season))]["match_id"]
    st = pd.read_csv(C / "charting-m-stats-ShotTypes.csv")
    st = st[st["match_id"].isin(mine) & (st["player"] == a.player)]
    ov = pd.read_csv(C / "charting-m-stats-Overview.csv")
    ov = ov[ov["match_id"].isin(mine) & (ov["player"] == a.player) & (ov["set"] == "Total")]
    shots = st.groupby("row")["shots"].sum()
    dist = {"Forehand": shots.get("Fgs", 0), "Backhand": shots.get("Bgs", 0),
            "Serve": ov["serve_pts"].sum(), "Volley/Net": shots.get("Net", 0)}
    tot = sum(dist.values())
    out["shot_distribution"] = {"charted_matches": int(len(mine)),
                                "pct": {k: pct(int(x), tot) for k, x in dist.items()} if tot else None}

    # --- not available from any free source
    out["not_available"] = {
        "max_serve_speed_kmh": "only in Grand Slam point-by-point data (Hawk-Eye), which ends at 2024 US Open",
        "avg_reaction_time_s": "no public source - needs tracking data (Hawk-Eye/club systems)"}

    f = D / f"dashboard_{re.sub(r'[^a-z]+', '_', a.player.lower())}_{a.season}.json"
    f.write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out, indent=2, default=str))
    print(f"\n-> {f}")


if __name__ == "__main__":
    main()
