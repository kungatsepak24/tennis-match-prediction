#!/usr/bin/env python3
"""Step 1 of the match predictor: surface-aware Elo for ATP men's singles, plus an honest backtest.

    python3 predict_elo.py            -> tune on 2016-2023, test on 2024-2026, print report
    python3 predict_elo.py --no-tune  -> use the default parameters

Every prediction is made *before* the match is fed into the ratings (pure walk-forward),
so the backtest never sees the future.
"""
import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import predict_tml as TML
from match_results import fix_results

ROOT = Path(__file__).resolve().parent
D = ROOT / "espn_data"
OUT = ROOT / "espn_data" / "predict"
PLAYED = {"STATUS_FINAL", "STATUS_RETIRED", "STATUS_DEFAULTED"}
SURFACES = ("Hard", "Clay", "Grass")  # Carpet folds into Hard
TUNE = (2016, 2023)
TEST = (2024, 2026)

DEFAULT = dict(a=250.0, b=5.0, c=0.4,   # K = a / (matches + b) ** c   (FiveThirtyEight-style)
               w=0.5,                    # blend: w * surface Elo + (1 - w) * overall Elo
               slam=1.1,                 # K multiplier for Grand Slams (best-of-5)
               ret=0.5)                  # K multiplier when the match ended in a retirement


def tour_matches():
    """Played tour matches in date order, with ESPN's wrong winners corrected. Matches with no known winner are left out."""
    m, _, _ = fix_results(pd.read_parquet(D / "atp_mens_singles.parquet"))
    m = m[m["status"].isin(PLAYED) & m["p1_winner"].notna() & m["p1_id"].notna() & m["p2_id"].notna()]
    m = m[m["p1_winner"].astype(bool) != m["p2_winner"].astype("boolean").fillna(False).astype(bool)]
    return m.sort_values(["match_date", "match_order"]).reset_index(drop=True)


def load(fill=True, verbose=False):
    """Tour matches. fill=True adds the 2026 serve stats / level / best-of that the Sackmann files lack."""
    m = tour_matches()
    surf = m["surface"].where(m["surface"].isin(SURFACES), "Hard").fillna("Hard")
    df = pd.DataFrame({
        "date": m["match_date"].values, "season": m["season"].astype(int).values,
        "p1": m["p1_id"].astype(str).values, "p2": m["p2_id"].astype(str).values,
        "p1_name": m["p1_name"].values, "p2_name": m["p2_name"].values,
        "p1_won": m["p1_winner"].astype(bool).values,
        "surface": surf.values, "slam": (m["tourney_level"] == "G").fillna(False).values,
        "retired": (m["status"] != "STATUS_FINAL").values,
        "p1_rank": m["p1_rank"].astype("Float64").to_numpy(float, na_value=np.nan), "p2_rank": m["p2_rank"].astype("Float64").to_numpy(float, na_value=np.nan),
        "tournament": m["tournament"].values, "round": m["round"].values,
        "tid": m["event_id"].astype(str).str.split("-").str[0].values,   # tournament number, same every year
        **{f"{s}_{c}": m[f"{s}_{c}"].astype(object).where(m[f"{s}_{c}"].notna(), None).values
           for s in ("p1", "p2") for c in ("country", "entry")},
        **{f"{s}_{c}": pd.to_numeric(m[f"{s}_{c}"], errors="coerce").astype(float).values for s in ("p1", "p2")
           for c in ("svpt", "1stWon", "2ndWon", "bpSaved", "bpFaced", "rank_points", "age", "height_cm")},
        "p1_left": (m["p1_hand"] == "L").fillna(False).astype(bool).values, "p2_left": (m["p2_hand"] == "L").fillna(False).astype(bool).values,
        "best_of": pd.to_numeric(m["best_of"], errors="coerce").fillna(
            pd.Series(np.where((m["tourney_level"] == "G").fillna(False), 5, 3), index=m.index)).astype(float).values,
        "level": m["tourney_level"].fillna("A").values, "level_missing": m["tourney_level"].isna().values.astype(bool),
        "event_id": m["event_id"].astype(str).values,
        "sets": pd.to_numeric(m["sets_played"], errors="coerce").fillna(2).astype(float).values,
        "ga": sum(pd.to_numeric(m[f"p1_set{i}"], errors="coerce").fillna(0) for i in range(1, 6)).astype(float).values,
        "gb": sum(pd.to_numeric(m[f"p2_set{i}"], errors="coerce").fillna(0) for i in range(1, 6)).astype(float).values,
    })
    if fill:
        df, info = TML.fill_tour(df, (m["p1_sack_id"], m["p2_sack_id"]))
        if verbose:
            print("2026 fill:", info)
    # the last Wimbledon qualifying round is best of 5; the source labels it 3 in some years
    w = df["tournament"].astype(str).str.contains("Wimbledon") & (df["round"].astype(str) == "Qualifying Final") & (df["season"] >= 2022)
    df.loc[w, "best_of"] = 5.0
    return df


# ---------------- Challenger + qualifying matches (Sackmann), used only to update player state ----------------
ROUND_DAY = {"Q1": -3, "Q2": -2, "Q3": -1, "Q4": -1, "R128": 0, "R64": 1, "R32": 1, "R16": 3, "QF": 4, "SF": 5, "F": 6, "RR": 2}


def _games(score):
    ga = gb = 0
    for st in str(score).split():
        g = st.split("(")[0].split("-")
        if len(g) == 2 and g[0].isdigit() and g[1].isdigit():
            ga += int(g[0]); gb += int(g[1])
    return ga, gb


def load_extra(df, fill=True):
    """Sackmann qual/challenger matches in load()'s schema (p1 = winner). Players are keyed by ESPN id when
    they appear in the tour data, else 's<sackmann id>'. Rows that duplicate a tour match are dropped."""
    import glob
    S_DIR = ROOT / "external" / "sackmann" / "atp"
    q = pd.concat([pd.read_csv(f, low_memory=False) for f in sorted(glob.glob(str(S_DIR / "atp_matches_qual_chall_*.csv")))])
    if fill:
        _, c, _ = TML.load()                     # Challengers after the Sackmann files end (early June 2026)
        if c is not None:
            pair = lambda x, col: [tuple(sorted((TML.norm(a), TML.norm(b)))) if col == "name" else tuple(sorted((str(a), str(b))))
                                   for a, b in zip(x[f"winner_{col}"], x[f"loser_{col}"])]
            day = lambda x: pd.to_datetime(x["tourney_date"].astype(str), format="%Y%m%d").values
            have = {}
            q26 = q[q["tourney_date"] >= 20251201]
            for col in ("id", "name"):           # a few players have two ids, so compare names as well
                for pr, d in zip(pair(q26, col), day(q26)):
                    have.setdefault(pr, []).append(d)
            seen = lambda pr, d: any(abs(d - e) <= np.timedelta64(10, "D") for e in have.get(pr, []))
            new = [not (seen(i, d) or seen(n, d)) for i, n, d in zip(pair(c, "id"), pair(c, "name"), day(c))]
            q = pd.concat([q, c[new]], ignore_index=True)
    q = q[q["score"].notna() & ~q["score"].astype(str).str.contains("W/O|DEF|ABD|Walkover|unfinished", case=False)]
    m = pd.read_parquet(D / "atp_mens_singles.parquet", columns=["p1_id", "p2_id", "p1_sack_id", "p2_sack_id"])
    sid = {}
    for a, b in (("p1_sack_id", "p1_id"), ("p2_sack_id", "p2_id")):
        x = m[[a, b]].dropna()
        sid.update(dict(zip(x[a].astype(int), x[b].astype(str))))
    key = lambda v: v if isinstance(v, str) else sid.get(int(v), f"s{int(v)}")
    date = pd.to_datetime(q["tourney_date"].astype(str)) + pd.to_timedelta(q["round"].map(ROUND_DAY).fillna(1), unit="D")
    g = q["score"].map(_games)
    out = pd.DataFrame({
        "date": date.values, "season": date.dt.year.values,
        "p1": q["winner_id"].map(key).values, "p2": q["loser_id"].map(key).values,
        "p1_name": q["winner_name"].values, "p2_name": q["loser_name"].values, "p1_won": True,
        "surface": q["surface"].where(q["surface"].isin(SURFACES), "Hard").fillna("Hard").values,
        "slam": False, "retired": q["score"].astype(str).str.contains("RET").values,
        "best_of": q["best_of"].fillna(3).astype(float).values,
        "level": np.where(q["tourney_level"].astype(str) == "C", "CH", "Q"),
        "sets": q["score"].astype(str).str.count("-").clip(1, 5).astype(float).values,
        "ga": [x[0] for x in g], "gb": [x[1] for x in g],
        **{f"{s}_{c}": pd.to_numeric(q[f"{w}_{c}"], errors="coerce").astype(float).values
           for s, w in (("p1", "w"), ("p2", "l")) for c in ("svpt", "1stWon", "2ndWon", "bpSaved", "bpFaced")},
    })
    # drop duplicates of tour matches (same pair within 10 days)
    pair = lambda a, b: np.where(a < b, a + "|" + b, b + "|" + a)
    t = pd.DataFrame({"k": pair(df["p1"].values, df["p2"].values), "d": df["date"].values})
    o = pd.DataFrame({"k": pair(out["p1"].values, out["p2"].values), "d": out["date"].values, "i": np.arange(len(out))})
    j = o.merge(t, on="k", suffixes=("", "_t"))
    dup = set(j.loc[(j["d"] - j["d_t"]).abs() <= pd.Timedelta(days=10), "i"])
    out = out[~np.isin(np.arange(len(out)), list(dup))].reset_index(drop=True)
    return out, len(dup)


def make_stream(df, extra):
    """Tour rows (tidx = row in df) and extra rows (tidx = -1) in one chronological order."""
    a = df.assign(tidx=np.arange(len(df)), kmult=1.0)
    b = extra.assign(tidx=-1)
    s = pd.concat([a, b], ignore_index=True, sort=False)
    s["_o"] = np.where(s["tidx"] >= 0, s["tidx"], -1)
    return s.sort_values(["date"], kind="stable").reset_index(drop=True).drop(columns="_o")


def run_elo(df, p):
    """Walk forward through matches; return pre-match P(p1 wins) per match and the final ratings."""
    elo = defaultdict(lambda: 1500.0)
    selo = {s: defaultdict(lambda: 1500.0) for s in SURFACES}
    n = defaultdict(int)
    ns = {s: defaultdict(int) for s in SURFACES}
    k = lambda games: p["a"] / (games + p["b"]) ** p["c"]
    prob = np.empty(len(df))
    pre = np.empty((len(df), 4))  # pre-match overall A, overall B, surface A, surface B
    kmult = df["kmult"].values if "kmult" in df else np.ones(len(df))
    ga = df["ga"].values if "ga" in df else np.zeros(len(df))
    gb = df["gb"].values if "gb" in df else np.zeros(len(df))
    mov = p.get("mov", 0.0)
    cols = zip(df["p1"], df["p2"], df["p1_won"], df["surface"], df["slam"], df["retired"], kmult, ga, gb)
    for i, (a, b, a_won, s, slam, ret, km, g1, g2) in enumerate(cols):
        ra = p["w"] * selo[s][a] + (1 - p["w"]) * elo[a]
        rb = p["w"] * selo[s][b] + (1 - p["w"]) * elo[b]
        prob[i] = 1 / (1 + 10 ** ((rb - ra) / 400))
        pre[i] = (elo[a], elo[b], selo[s][a], selo[s][b])
        mult = (p["slam"] if slam else 1.0) * (p["ret"] if ret else 1.0) * km
        if mov and g1 + g2 > 0 and not ret:  # margin of victory: lopsided wins move ratings more
            mult *= max(0.25, 1 + mov * (abs(g1 - g2) / (g1 + g2) - 0.25))
        res = 1.0 if a_won else 0.0
        # overall
        ea = 1 / (1 + 10 ** ((elo[b] - elo[a]) / 400))
        ka, kb = k(n[a]) * mult, k(n[b]) * mult
        elo[a] += ka * (res - ea)
        elo[b] -= kb * (res - ea)
        # surface
        sa, sb = selo[s][a], selo[s][b]
        es = 1 / (1 + 10 ** ((sb - sa) / 400))
        selo[s][a] += k(ns[s][a]) * mult * (res - es)
        selo[s][b] -= k(ns[s][b]) * mult * (res - es)
        n[a] += 1; n[b] += 1; ns[s][a] += 1; ns[s][b] += 1
    return prob, dict(elo=elo, selo=selo, n=n, ns=ns, pre=pre)


def run_tour(df, stream, p):
    """Run Elo over `stream` (tour + extra rows, or just df) and return results in df's row order."""
    if stream is None:
        return run_elo(df, p)
    prob, R = run_elo(stream, p)
    m = stream["tidx"].values >= 0
    idx = stream["tidx"].values[m]
    out, pre = np.empty(len(df)), np.empty((len(df), 4))
    out[idx], pre[idx] = prob[m], R["pre"][m]
    return out, {**R, "pre": pre}


def metrics(y, prob):
    prob = np.clip(prob, 1e-6, 1 - 1e-6)
    return dict(n=int(len(y)), acc=float(np.mean((prob > 0.5) == y)),
                logloss=float(-np.mean(y * np.log(prob) + (1 - y) * np.log(1 - prob))),
                brier=float(np.mean((prob - y) ** 2)))


def rank_baseline(df, train, test):
    """Logistic on log(rank2) - log(rank1), fitted on the train window; 'higher rank wins' for accuracy."""
    x = np.log(df["p2_rank"].fillna(2000)) - np.log(df["p1_rank"].fillna(2000))
    y = df["p1_won"].values.astype(float)
    xt, yt = x[train].values, y[train]
    beta = 0.0
    for _ in range(50):  # Newton on a 1-parameter logistic (no intercept: sides are arbitrary)
        pr = 1 / (1 + np.exp(-beta * xt))
        beta += np.sum((yt - pr) * xt) / np.sum(pr * (1 - pr) * xt * xt)
    return 1 / (1 + np.exp(-beta * x[test].values)), beta


def calibration(y, prob, bins=10):
    """Fold to the favourite's view so every bin is 50-100%."""
    fav = np.where(prob >= 0.5, prob, 1 - prob)
    won = np.where(prob >= 0.5, y, 1 - y)
    edges = np.linspace(0.5, 1.0, bins // 2 + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (fav >= lo) & (fav < hi if hi < 1 else fav <= hi)
        if sel.sum():
            out.append(dict(bin=f"{lo:.0%}-{hi:.0%}", n=int(sel.sum()),
                            predicted=float(fav[sel].mean()), actual=float(won[sel].mean())))
    return out


def tune(df, y, extra=None):
    sel = (df["season"] >= TUNE[0]) & (df["season"] <= TUNE[1])
    if extra is None:
        grid = dict(a=[200, 250, 300, 350], c=[0.3, 0.4, 0.5], w=[0.3, 0.5, 0.7], slam=[1.0, 1.1, 1.2], ret=[0.0, 0.5, 1.0])
    else:
        grid = dict(a=[200, 250, 300], c=[0.3, 0.4, 0.5], w=[0.3, 0.5], mov=[0.0, 0.5, 1.0, 1.5], chall_k=[0.8, 1.0],
                    slam=[1.0], ret=[1.0])
    best = None
    for vals in itertools.product(*grid.values()):
        p = {**DEFAULT, **dict(zip(grid, vals))}
        prob, _ = run_tour(df, None if extra is None else make_stream(df, extra.assign(kmult=p["chall_k"])), p)
        ll = metrics(y[sel], prob[sel])["logloss"]
        if best is None or ll < best[0]:
            best = (ll, p)
    return best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-tune", action="store_true")
    ap.add_argument("--tour-only", action="store_true", help="ignore Challenger/qualifying matches (old behaviour)")
    args = ap.parse_args()

    df = load()
    y = df["p1_won"].values.astype(float)
    print(f"{len(df)} played ATP matches, {df['date'].min().date()} .. {df['date'].max().date()}")
    extra = None
    if not args.tour_only:
        extra, ndup = load_extra(df)
        print(f"+ {len(extra)} Challenger/qualifying matches feed the ratings ({ndup} duplicates of tour rows dropped)")

    p = {**DEFAULT, "mov": 1.0, "chall_k": 1.0} if args.no_tune else tune(df, y, extra)
    p["extra"] = extra is not None
    print("params:", p)
    stream = None if extra is None else make_stream(df, extra.assign(kmult=p.get("chall_k", 1.0)))
    prob, R = run_tour(df, stream, p)

    test = ((df["season"] >= TEST[0]) & (df["season"] <= TEST[1])).values
    train = (df["season"] < TEST[0]).values
    yt = y[test]
    both_ranked = test & df["p1_rank"].notna().values & df["p2_rank"].notna().values

    rk_prob, beta = rank_baseline(df, train, test)
    hi_rank_acc = float(np.mean((df["p1_rank"].fillna(2000) < df["p2_rank"].fillna(2000)).values[test] == yt))
    overall_only, _ = run_tour(df, stream, {**p, "w": 0.0})

    rows = {
        "Higher rank wins": dict(metrics(yt, rk_prob), acc=hi_rank_acc),
        "Ranking model (logistic)": metrics(yt, rk_prob),
        "Elo (overall only)": metrics(yt, overall_only[test]),
        "Elo (surface blend)": metrics(yt, prob[test]),
    }
    print(f"\nTEST {TEST[0]}-{TEST[1]}  ({int(test.sum())} matches)")
    print(f"{'model':28} {'acc':>7} {'logloss':>8} {'brier':>7}")
    for name, r in rows.items():
        ll = "" if name == "Higher rank wins" else f"{r['logloss']:.4f}"
        br = "" if name == "Higher rank wins" else f"{r['brier']:.4f}"
        print(f"{name:28} {r['acc']:7.1%} {ll:>8} {br:>7}")

    by_surface = {s: metrics(yt[(df['surface'].values[test] == s)], prob[test][df['surface'].values[test] == s])
                  for s in SURFACES}
    print("\nElo by surface:", {s: f"{v['acc']:.1%} (n={v['n']})" for s, v in by_surface.items()})
    cal = calibration(yt, prob[test])
    print("\nCalibration (favourite's predicted vs actual win rate):")
    for c in cal:
        print(f"  {c['bin']:>9}  n={c['n']:5}  predicted {c['predicted']:.1%}  actual {c['actual']:.1%}")

    # current ratings for the dashboard (players active in the last 18 months)
    last_seen = {}
    for a, b, d in zip(df["p1"], df["p2"], df["date"]):
        last_seen[a] = d; last_seen[b] = d
    names = dict(zip(df["p1"], df["p1_name"])) | dict(zip(df["p2"], df["p2_name"]))
    cutoff = df["date"].max() - pd.Timedelta(days=548)
    players = {pid: {"name": names[pid], "elo": round(R["elo"][pid], 1),
                     **{s.lower(): round(R["selo"][s][pid], 1) for s in SURFACES},
                     "n": R["n"][pid], **{"n_" + s.lower(): R["ns"][s][pid] for s in SURFACES},
                     "last": str(pd.Timestamp(last_seen[pid]).date())}
               for pid in R["elo"] if pid in last_seen and last_seen[pid] >= cutoff}
    top = sorted(players.values(), key=lambda r: -r["elo"])[:15]
    print("\nTop 15 by overall Elo:")
    for r in top:
        print(f"  {r['name']:26} {r['elo']:7.0f}   hard {r['hard']:5.0f}  clay {r['clay']:5.0f}  grass {r['grass']:5.0f}")

    OUT.mkdir(exist_ok=True)
    (OUT / "elo_ratings.json").write_text(json.dumps(
        {"asof": str(df["date"].max().date()), "params": p, "players": players}, separators=(",", ":")))
    (OUT / "elo_backtest.json").write_text(json.dumps(
        {"test": TEST, "tune": TUNE, "params": p, "rank_beta": beta, "results": rows,
         "by_surface": by_surface, "calibration": cal}, indent=1))
    print(f"\nwrote {OUT / 'elo_ratings.json'} ({len(players)} active players) and elo_backtest.json")


if __name__ == "__main__":
    main()
