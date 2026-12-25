#!/usr/bin/env python3
"""Step 2 of the match predictor: pre-match features + calibrated model on top of the ratings.

    python3 predict_model.py

Pipeline
  1. Walk forward through every played ATP match (same order as predict_elo.py). Before each match,
     snapshot both players' state -> one feature row. Then update the state with the result.
     Ratings come from two places: surface Elo (predict_elo.py) and the opponent-adjusted serve/return
     ratings (predict_rating.py), which carry most of the weight.
  2. Validation: train 2009-2021, score 2022-2023 (previous model, current model, gradient boosting).
  3. Final test: retrain on 2009-2023, score 2024-2026 once.
  4. Production model: retrain on everything, write coefficients + per-player state for the dashboard.
"""
import json
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

import predict_elo as E
import predict_rating as R_
import predict_tml as TML

OUT = E.OUT
WARMUP = 2009                # first season used for training (2007-08 lets ratings settle)
VAL = (2022, 2023)
TEST = E.TEST
SHRINK_PTS = 300             # serve/return %: pseudo-points pulled toward the tour average
STAT_WINDOW = 25             # last N matches that have serve stats
HALF_LIFE = 3                # training weight halves every 3 seasons, so the model follows today's tour
C_FIT = 0.05                 # logistic regularisation (on standardised features)
DAY = np.timedelta64(1, "D")


class Player:
    __slots__ = ("results", "resid", "surf", "stats", "dates", "sets", "games", "last")

    def __init__(self):
        self.results = deque(maxlen=20)          # 1/0
        self.resid = deque(maxlen=10)            # result - Elo expectation
        self.surf = defaultdict(lambda: deque(maxlen=30))  # (date, won) per surface
        self.stats = deque(maxlen=STAT_WINDOW)   # (svpt, svwon, rtpt, rtwon, bpfaced, bpsaved)
        self.dates = deque(maxlen=12)            # recent match dates
        self.sets = deque(maxlen=12)             # sets played in those matches
        self.games = deque(maxlen=12)            # games played in those matches
        self.last = None


def shrunk(w, n, k=5, prior=0.5):
    return (w + k * prior) / (n + k)


def state_vec(pl, date, surface, avg):
    """Numbers describing one player right before a match on `date` (np.datetime64)."""
    res = list(pl.results)
    f10 = shrunk(sum(res[-10:]), len(res[-10:]))
    f20 = shrunk(sum(res), len(res))
    form_resid = sum(pl.resid)
    recent = [(d, w) for d, w in pl.surf[surface] if (date - d) / DAY <= 365]
    surf_wr = shrunk(sum(w for _, w in recent), len(recent), k=8)
    sv = np.array(pl.stats).sum(axis=0) if pl.stats else np.zeros(6)
    srv = (sv[1] + SHRINK_PTS * avg["srv"]) / (sv[0] + SHRINK_PTS)
    ret = (sv[3] + SHRINK_PTS * avg["ret"]) / (sv[2] + SHRINK_PTS)
    bps = (sv[5] + 30 * avg["bps"]) / (sv[4] + 30)
    days = [(date - d) / DAY for d in pl.dates]
    m7 = sum(1 for x in days if 0 < x <= 7)
    s14 = sum(s for x, s in zip(days, pl.sets) if 0 < x <= 14)
    g1 = sum(g for x, g in zip(days, pl.games) if 0 < x <= 1)
    rest = max(0, min((date - pl.last) / DAY, 120)) if pl.last is not None else 120
    return dict(form10=f10, form20=f20, form_resid=form_resid, surf_wr=surf_wr, srv=srv, ret=ret, bps=bps,
                m7=m7, sets14=s14, g1=g1, rest=np.log1p(rest))


def h2h_feat(h2h, a, b):
    w, l = h2h.get((a, b), 0), h2h.get((b, a), 0)
    return (w + 1) / (w + l + 2) - 0.5, w + l


# the original 24 features (kept as the "previous model" benchmark)
BASE_FEATURES = ["elo", "elo_overall", "elo_surface", "elo_x_bo5", "rank", "points", "form10", "form20", "form_resid",
                 "surf_wr", "srv", "ret", "srv_plus_ret", "bps", "h2h", "m7", "sets14", "rest", "age", "age_sq",
                 "height", "lefty", "exp", "exp_surface"]
# added from the serve/return ratings, tournament and schedule
NEW_FEATURES = ["kp", "kp_x_bo5", "kp_unc", "kp_fast", "style_speed", "home", "games1"]
ALL_FEATURES = BASE_FEATURES + NEW_FEATURES
# what the model uses: chosen by backward elimination over 2018-19, 2020-21 and 2022-23
FEATURES = ["elo_overall", "elo_x_bo5", "points", "form20", "form_resid", "surf_wr", "srv", "ret", "bps", "sets14",
            "rest", "age", "age_sq", "height", "home", "games1", "style_speed", "kp", "kp_x_bo5", "kp_unc", "kp_fast"]
SEL = [ALL_FEATURES.index(f) for f in FEATURES]


def row_features(sa, sb, ctx):
    """Antisymmetric features: swapping A and B negates every value, so P(A) = 1 - P(B) for a no-intercept model."""
    ea, eb, esa, esb, w = ctx["ea"], ctx["eb"], ctx["esa"], ctx["esb"], ctx["w"]
    blend = (w * esa + (1 - w) * ea) - (w * esb + (1 - w) * eb)
    ra, rb = ctx["rank_a"], ctx["rank_b"]
    pa, pb = ctx["pts_a"], ctx["pts_b"]
    h, _ = ctx["h2h"]
    age_a, age_b = ctx["age_a"], ctx["age_b"]
    return [
        blend / 100, (ea - eb) / 100, (esa - esb) / 100, blend / 100 * (ctx["bo"] == 5),
        np.log(rb) - np.log(ra), np.log1p(pa) - np.log1p(pb),
        sa["form10"] - sb["form10"], sa["form20"] - sb["form20"], sa["form_resid"] - sb["form_resid"],
        sa["surf_wr"] - sb["surf_wr"],
        (sa["srv"] - sb["srv"]) * 10, (sa["ret"] - sb["ret"]) * 10,
        ((sa["srv"] + sa["ret"]) - (sb["srv"] + sb["ret"])) * 10, sa["bps"] - sb["bps"], h,
        sa["m7"] - sb["m7"], (sa["sets14"] - sb["sets14"]) / 5, sa["rest"] - sb["rest"],
        (age_a - age_b) / 5, ((age_a - 26) ** 2 - (age_b - 26) ** 2) / 25,
        (ctx["ht_a"] - ctx["ht_b"]) / 10, float(ctx["left_a"]) - float(ctx["left_b"]),
        np.log1p(ctx["n_a"]) - np.log1p(ctx["n_b"]), np.log1p(ctx["ns_a"]) - np.log1p(ctx["ns_b"]),
    ]


def new_features(edge, fedge, va, vb, style, speed, home, ga, gb, bo):
    """Rating-based features, also antisymmetric. edge/fedge: rating gap (slow / fast filter), va/vb: rating
    variances, style: how much more serve-heavy A is than B, speed: court speed, home: +1 A at home, -1 B."""
    return [edge, edge * (bo == 5), (np.sqrt(va) - np.sqrt(vb)) * 20, fedge - edge, style * speed * 400, home, (ga - gb) / 20]


def tour_avgs(df):
    sw = (df["p1_1stWon"] + df["p1_2ndWon"]).sum() + (df["p2_1stWon"] + df["p2_2ndWon"]).sum()
    sp = df["p1_svpt"].sum() + df["p2_svpt"].sum()
    bs = df["p1_bpSaved"].sum() + df["p2_bpSaved"].sum()
    bf = df["p1_bpFaced"].sum() + df["p2_bpFaced"].sum()
    return dict(srv=sw / sp, ret=1 - sw / sp, bps=bs / bf)


def update_state(A, B, r, s, d, p, h2h, a, b):
    won = r["p1_won"]
    for P, w_, exp in ((A, won, p), (B, not won, 1 - p)):
        P.results.append(int(w_))
        P.resid.append(float(w_) - exp)
        P.surf[s].append((d, int(w_)))
        P.dates.append(d); P.sets.append(r["sets"]); P.games.append(r["ga"] + r["gb"]); P.last = d
    for P, me, op in ((A, "p1", "p2"), (B, "p2", "p1")):
        svpt, opsv = r[f"{me}_svpt"], r[f"{op}_svpt"]
        row = (svpt, r[f"{me}_1stWon"] + r[f"{me}_2ndWon"], opsv, opsv - r[f"{op}_1stWon"] - r[f"{op}_2ndWon"],
               r[f"{me}_bpFaced"], r[f"{me}_bpSaved"])
        if all(v == v for v in row) and svpt > 0 and opsv > 0:   # complete stats only
            P.stats.append(row)
    h2h[(a, b) if won else (b, a)] += 1


def build(df, params, extra_state=True):
    """Returns X with every column of ALL_FEATURES; X[:, SEL] is what the model uses.
    Walk through tour matches (and, when params['extra'], Challenger/qualifying matches too).
    Feature rows are produced for tour matches only; extra matches just update ratings and, if
    extra_state, form / serve-return / fatigue / head-to-head. Experience counts stay tour-only."""
    stream = None
    if params.get("extra"):
        extra, _ = E.load_extra(df)
        stream = E.make_stream(df, extra.assign(kmult=params.get("chall_k", 1.0)))
    src = df.assign(tidx=np.arange(len(df))) if stream is None else stream
    sprob, SR = E.run_elo(src, params)
    prob = np.empty(len(df)); pre = np.empty((len(df), 4))
    tmask = src["tidx"].values >= 0
    prob[src["tidx"].values[tmask]] = sprob[tmask]; pre[src["tidx"].values[tmask]] = SR["pre"][tmask]
    R = {**SR, "pre": pre}
    avg = tour_avgs(df)
    players = defaultdict(Player)
    h2h = defaultdict(int)
    n, ns = defaultdict(int), defaultdict(int)
    med_age, med_ht = np.nanmedian(df["p1_age"]), np.nanmedian(df["p1_height_cm"])
    X = np.empty((len(df), len(ALL_FEATURES)))
    RT = R_.Ratings(src)
    host, speed = R_.home_countries(df), defaultdict(lambda: [0.0, 0.0])
    LV = np.empty(len(df))                       # expected serve-point win rate of the match (for predict_score.py)
    SV = np.full((len(df), 4), np.nan)   # pre-match serve/return % (A srv, A ret, B srv, B ret) for predict_score.py
    dates = src["date"].values.astype("datetime64[D]")
    rec = src.to_dict("records")
    for j, r in enumerate(rec):
        i = r["tidx"]
        a, b, s, d = r["p1"], r["p2"], r["surface"], dates[j]
        A, B = players[a], players[b]
        if i < 0:  # Challenger / qualifying: state update only
            if extra_state:
                update_state(A, B, r, s, d, sprob[j], h2h, a, b)
            continue
        sa, sb = state_vec(A, d, s, avg), state_vec(B, d, s, avg)
        ctx = dict(ea=pre[i, 0], eb=pre[i, 1], esa=pre[i, 2], esb=pre[i, 3], w=params["w"], bo=r["best_of"],
                   rank_a=r["p1_rank"] if r["p1_rank"] == r["p1_rank"] else 1500,
                   rank_b=r["p2_rank"] if r["p2_rank"] == r["p2_rank"] else 1500,
                   pts_a=r["p1_rank_points"] if r["p1_rank_points"] == r["p1_rank_points"] else 0,
                   pts_b=r["p2_rank_points"] if r["p2_rank_points"] == r["p2_rank_points"] else 0,
                   h2h=h2h_feat(h2h, a, b),
                   age_a=r["p1_age"] if r["p1_age"] == r["p1_age"] else med_age,
                   age_b=r["p2_age"] if r["p2_age"] == r["p2_age"] else med_age,
                   ht_a=r["p1_height_cm"] if r["p1_height_cm"] == r["p1_height_cm"] else med_ht,
                   ht_b=r["p2_height_cm"] if r["p2_height_cm"] == r["p2_height_cm"] else med_ht,
                   left_a=r["p1_left"], left_b=r["p2_left"], n_a=n[a], n_b=n[b], ns_a=ns[(a, s)], ns_b=ns[(b, s)])
        o, sp, h = RT.out[j], speed[r["tid"]], host.get(r["tid"])
        sp_now = sp[0] / (sp[1] + 8)
        home = (h is not None) * (float(r["p1_country"] == h) - float(r["p2_country"] == h))
        X[i] = row_features(sa, sb, ctx) + new_features(RT.edge[j], RT.fedge[j], o[4], o[5], (o[0] - o[1]) - (o[2] - o[3]),
                                                        sp_now, home, sa["g1"], sb["g1"], r["best_of"])
        LV[i] = o[6] + (o[0] + o[2] - o[1] - o[3]) / 2 + sp_now
        if RT.serve_resid[j] == RT.serve_resid[j]:
            sp[0] = sp[0] * .995 + RT.serve_resid[j]; sp[1] = sp[1] * .995 + 1
        SV[i] = (sa["srv"], sa["ret"], sb["srv"], sb["ret"])
        update_state(A, B, r, s, d, prob[i], h2h, a, b)
        n[a] += 1; n[b] += 1; ns[(a, s)] += 1; ns[(b, s)] += 1
    return X, prob, dict(players=players, h2h=h2h, n=n, ns=ns, avg=avg, R=R, med_age=med_age, med_ht=med_ht, sv=SV,
                         level=LV, ratings=RT, host=host, speed={t: v[0] / (v[1] + 8) for t, v in speed.items()})


def caps_from(X):
    """Per-feature cap = 99th percentile of |value|. Extreme gaps (e.g. an unranked wildcard vs a top-5 player)
    otherwise push the logistic past what the data supports."""
    return np.percentile(np.abs(np.vstack([X, -X])), 99, axis=0)


def mirror(X, y):
    return np.vstack([X, -X]), np.concatenate([y, 1 - y])


def fit_logit(X, y, C=1.0):
    Xm, ym = mirror(X, y)
    return LogisticRegression(fit_intercept=False, C=C, max_iter=2000).fit(Xm, ym)


class Logit:
    """Fitted weights in the features' own units, no intercept."""
    def __init__(self, coef):
        self.coef_ = np.atleast_2d(coef)

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-X @ self.coef_[0]))
        return np.c_[1 - p, p]


def fit_model(X, y, season):
    """The production fit: standardised features, light regularisation, recent seasons weighted more."""
    sd = np.sqrt((X ** 2).mean(axis=0)); sd[sd == 0] = 1
    w = 0.5 ** ((season.max() - season) / HALF_LIFE)
    Xm, ym = mirror(X / sd, y)
    m = LogisticRegression(fit_intercept=False, C=C_FIT, max_iter=3000).fit(Xm, ym, sample_weight=np.r_[w, w])
    return Logit(m.coef_[0] / sd)


def fit_gbm(X, y, **kw):
    Xm, ym = mirror(X, y)
    return HistGradientBoostingClassifier(**kw).fit(Xm, ym)


def gbm_prob(m, X):
    # average both orientations so P(A) = 1 - P(B) exactly
    return 0.5 * (m.predict_proba(X)[:, 1] + 1 - m.predict_proba(-X)[:, 1])


GROUPS = {"Serve & return rating": ["kp", "kp_x_bo5", "kp_unc", "srv", "ret", "bps"], "Elo rating": ["elo_overall", "elo_x_bo5"],
          "Ranking points": ["points"], "Form": ["form20", "form_resid", "surf_wr", "kp_fast"],
          "Court speed": ["style_speed"], "Home crowd": ["home"], "Fatigue & rest": ["games1", "sets14", "rest"],
          "Age & height": ["age", "age_sq", "height"]}
assert sorted(sum(GROUPS.values(), [])) == sorted(FEATURES)
ACTIVE_DAYS = 548


def last_known(df):
    """Latest rank / points / age / height / hand / match date per player (from their most recent match)."""
    rows = {}
    for side in ("p1", "p2"):
        x = pd.DataFrame({"pid": df[side], "date": df["date"], "rank": df[f"{side}_rank"],
                          "points": df[f"{side}_rank_points"], "age": df[f"{side}_age"],
                          "height": df[f"{side}_height_cm"], "left": df[f"{side}_left"], "name": df[f"{side}_name"],
                          "country": df[f"{side}_country"]})
        rows[side] = x
    x = pd.concat(rows.values()).sort_values("date", kind="stable")
    return x.groupby("pid").last()


def latest_ranks(K, df):
    """Replace each player's rank and points with the current ones. The newest ESPN list (top 150) comes first; players
    outside it keep the rank from their most recent match at any level, which can be no better than the list's end."""
    core = json.loads((E.ROOT / "espn_data" / "espn_core_atp.json").read_text())
    newest = max(core["rankings"].values(), key=lambda d: d["date"])
    day = pd.Timestamp(newest["date"]).tz_localize(None).normalize() + pd.Timedelta(days=4)   # as in build_dashboard_data.py
    top = {r["athlete"]["$ref"].split("/athletes/")[-1].split("?")[0]: (float(r["current"]), float(r["points"]))
           for r in newest["ranks"]}
    m = pd.read_parquet(E.ROOT / "espn_data" / "atp_mens_singles.parquet", columns=["p1_id", "p1_sack_id", "p2_id", "p2_sack_id"])
    sid = {int(s): p for w in ("p1", "p2") for p, s in m[[f"{w}_id", f"{w}_sack_id"]].dropna().drop_duplicates().itertuples(index=False)}
    x = TML.match_ranks()
    x = x.assign(id=x["id"].map(lambda v: None if isinstance(v, str) else sid.get(int(v))))
    tour = [df[[w, "date", f"{w}_rank", f"{w}_rank_points"]].set_axis(["id", "date", "rank", "points"], axis=1) for w in ("p1", "p2")]
    x = pd.concat([x, *tour]).dropna(subset=["id", "rank"])
    x["date"] = pd.to_datetime(x["date"])
    last = x.sort_values("date", kind="stable").groupby("id")[["rank", "points"]].last()
    end_rank, end_pts = max(r for r, _ in top.values()), min(p for _, p in top.values())
    K = K.copy()
    n = dict(list=0, recent_match=0, dropped_off_list=0)
    for pid in K.index:
        if pid in top:
            K.loc[pid, ["rank", "points"]] = top[pid]; n["list"] += 1
        elif pid in last.index:
            r, p = last.loc[pid, "rank"], last.loc[pid, "points"]
            if r <= end_rank:
                r, p = end_rank + 1, min(p, end_pts) if p == p else end_pts; n["dropped_off_list"] += 1
            else:
                n["recent_match"] += 1
            K.loc[pid, ["rank", "points"]] = r, p
    return K, str(day.date()), n


def pair_features(S, K, a, b, surface, date, bo, w, tid=None):
    """Feature row for a hypothetical match a vs b on `date` (np.datetime64[D]) - Python reference for the JS port."""
    A, B = S["players"][a], S["players"][b]
    sa, sb = state_vec(A, date, surface, S["avg"]), state_vec(B, date, surface, S["avg"])
    ka, kb = K.loc[a], K.loc[b]
    yrs = lambda k: (date - np.datetime64(k["date"], "D")) / DAY / 365.25
    num = lambda v, d: v if v == v and v is not None else d
    R = S["R"]
    ctx = dict(ea=R["elo"][a], eb=R["elo"][b], esa=R["selo"][surface][a], esb=R["selo"][surface][b], w=w, bo=bo,
               rank_a=num(ka["rank"], 1500), rank_b=num(kb["rank"], 1500),
               pts_a=num(ka["points"], 0), pts_b=num(kb["points"], 0), h2h=h2h_feat(S["h2h"], a, b),
               age_a=num(ka["age"], S["med_age"]) + yrs(ka), age_b=num(kb["age"], S["med_age"]) + yrs(kb),
               ht_a=num(ka["height"], S["med_ht"]), ht_b=num(kb["height"], S["med_ht"]),
               left_a=bool(ka["left"]), left_b=bool(kb["left"]), n_a=S["n"][a], n_b=S["n"][b],
               ns_a=S["ns"][(a, surface)], ns_b=S["ns"][(b, surface)])
    k = E.SURFACES.index(surface)
    ea, eb = S["ratings"].export(a), S["ratings"].export(b)
    gap = lambda x, y: (x[0] + x[1] - y[0] - y[1]) / np.sqrt(1 + (x[2] + y[2]) / R_.UNC) * R_.SCALE
    A1, B1 = R_.at_date(ea, k, date), R_.at_date(eb, k, date)
    host = S["host"].get(tid)
    home = (host is not None) * (float(ka["country"] == host) - float(kb["country"] == host))
    new = new_features(gap(A1, B1), gap(R_.at_date(ea, k, date, False), R_.at_date(eb, k, date, False)), A1[2], B1[2],
                       (A1[0] - A1[1]) - (B1[0] - B1[1]), S["speed"].get(tid, 0.0), home, sa["g1"], sb["g1"], bo)
    return np.array(row_features(sa, sb, ctx) + new)[SEL]


def export_dashboard(df, S, model):
    """dashboard/data/predict.json: model + per-player state; the browser rebuilds the same features."""
    asof = np.datetime64(df["date"].max(), "D")
    K, rank_date, n = latest_ranks(last_known(df), df)
    print(f"rankings: list of {rank_date}; {n}")
    active = [pid for pid in K.index if (asof - np.datetime64(K.loc[pid, "date"], "D")) / DAY <= ACTIVE_DAYS]
    iso = lambda d: str(np.datetime64(d, "D"))
    R = S["R"]
    num = lambda v: None if v is None or v != v else float(v)
    players = {}
    for pid in active:
        P, k = S["players"][pid], K.loc[pid]
        sv = np.array(P.stats).sum(axis=0) if P.stats else np.zeros(6)
        players[pid] = {
            "name": k["name"], "elo": round(R["elo"][pid], 2),
            "selo": {s: round(R["selo"][s][pid], 2) for s in E.SURFACES},
            "rank": num(k["rank"]), "points": num(k["points"]), "age": num(k["age"]), "age_date": iso(k["date"]),
            "height": num(k["height"]), "left": bool(k["left"]),
            "n": S["n"][pid], "ns": {s: S["ns"][(pid, s)] for s in E.SURFACES},
            "results": list(P.results), "resid": [round(r, 5) for r in P.resid],
            "surf": {s: [[iso(d), w] for d, w in P.surf[s] if (asof - d) / DAY <= 365] for s in E.SURFACES},
            "stats": [round(float(v), 1) for v in sv], "n_stats": len(P.stats),
            "dates": [iso(d) for d in P.dates], "sets": [int(s) for s in P.sets],
            "games": [int(g) for g in P.games], "last": iso(P.last), "country": k["country"],
            "rt": (lambda e: {**{f: [round(x, 6) for x in e[f]] for f in ("m", "fm")},
                              **{f: [round(x, 9) for x in e[f]] for f in ("v", "fv")}, "d": e["d"]})(S["ratings"].export(pid)),
        }
    aset = set(active)
    h2h = {}
    for (a, b), wins in S["h2h"].items():
        if a in aset and b in aset:
            key = "|".join(sorted((a, b)))
            h2h.setdefault(key, [0, 0])[0 if a == min(a, b) else 1] += wins
    out = {"asof": iso(asof), "rank_date": rank_date, "model": {k: model[k] for k in ("features", "coef", "caps", "tour_avg", "test",
                                                                 "trained_on", "n_train")},
           "w": model["elo_params"]["w"], "shrink_pts": SHRINK_PTS, "med_age": S["med_age"], "med_ht": S["med_ht"],
           "rating": {**R_.export_params(), "mu": S["ratings"].mu.tolist()},
           "events": {t: [S["host"].get(t), round(v, 5)] for t, v in S["speed"].items()},
           "groups": GROUPS, "players": players, "h2h": h2h}
    dest = E.ROOT / "dashboard" / "data" / "predict.json"
    dest.write_text(json.dumps(out, separators=(",", ":")))
    print(f"dashboard export: {len(players)} players, {len(h2h)} head-to-head pairs -> {dest} "
          f"({dest.stat().st_size / 1e6:.1f} MB)")

    # reference cases so the JS port can be checked against Python
    rng = np.random.default_rng(7)
    top = sorted(active, key=lambda p: -R["elo"][p])
    pool = top[:60] + list(rng.choice(active, 40, replace=False))
    coef, caps = np.array(model["coef"]), np.array(model["caps"])
    asof = max(asof, max(np.datetime64(P.last, "D") for P in S["players"].values() if P.last is not None))
    cases, tids = [], sorted(S["host"])
    for i in range(60):
        a, b = rng.choice(pool, 2, replace=False)
        surface = E.SURFACES[i % 3]
        bo = 5 if i % 4 == 0 else 3
        date = asof + int(rng.integers(0, 90)) * DAY
        tid = str(rng.choice(tids)) if i % 2 else None
        x = np.clip(pair_features(S, K, a, b, surface, date, bo, model["elo_params"]["w"], tid), -caps, caps)
        p = 1 / (1 + np.exp(-x @ coef))
        cases.append(dict(a=a, b=b, surface=surface, bo=bo, date=iso(date), tid=tid, x=x.round(8).tolist(), p=float(p)))
    (OUT / "js_test_cases.json").write_text(json.dumps(cases))


def main():
    df = E.load()
    params = json.loads((OUT / "elo_backtest.json").read_text())["params"]
    print(f"{len(df)} matches; Elo params {params}")
    X_all, elo_prob, S = build(df, params)
    np.savez(OUT / "score_inputs.npz", X=X_all, sv=S["sv"], level=S["level"], avg_ret=S["avg"]["ret"])  # for predict_score.py
    y = df["p1_won"].values.astype(float)
    season = df["season"].values
    qual = df["round"].astype(str).str.contains("Qual").values
    nb = len(BASE_FEATURES)
    ix_elo = [BASE_FEATURES.index("elo")]
    GBM = dict(learning_rate=.03, max_iter=300, min_samples_leaf=200, max_depth=4, l2_regularization=10.0, random_state=0)

    def compare(tr, te, label):
        """Fit every candidate on tr, score te. Feature caps come from the training rows only."""
        caps = caps_from(X_all[tr]); X = np.clip(X_all, -caps, caps)
        probs = {"Elo raw (step 1)": elo_prob[te],
                 "Elo calibrated": fit_logit(X[tr][:, ix_elo], y[tr]).predict_proba(X[te][:, ix_elo])[:, 1],
                 "Previous model (24 features)": fit_logit(X[tr][:, :nb], y[tr], 1.0).predict_proba(X[te][:, :nb])[:, 1]}
        model = fit_model(X[tr][:, SEL], y[tr], season[tr])
        probs["Current model"] = model.predict_proba(X[te][:, SEL])[:, 1]
        probs["Gradient boosting"] = gbm_prob(fit_gbm(X[tr][:, SEL], y[tr], **GBM), X[te][:, SEL])
        q, yt = qual[te], y[te]
        print(f"\n=== {label}: {te.sum()} matches, trained on {tr.sum()} ===")
        print(f"  {'model':30} {'acc':>7} {'logloss':>8} {'brier':>7}   main draw: {'acc':>6} {'logloss':>8}")
        res = {}
        for name, p in probs.items():
            res[name] = {**E.metrics(yt, p), "main_draw": E.metrics(yt[~q], p[~q])}
            r, m_ = res[name], res[name]["main_draw"]
            print(f"  {name:30} {r['acc']:7.1%} {r['logloss']:8.4f} {r['brier']:7.4f}              {m_['acc']:6.1%} {m_['logloss']:8.4f}")
        return res, probs, model, X

    val, _, _, _ = compare((season >= WARMUP) & (season < VAL[0]), (season >= VAL[0]) & (season <= VAL[1]), f"validation {VAL[0]}-{VAL[1]}")
    tr2 = (season >= WARMUP) & (season < TEST[0])
    te = (season >= TEST[0]) & (season <= TEST[1])
    results, probs, logit, X = compare(tr2, te, f"TEST {TEST[0]}-{TEST[1]}")
    yt, X = y[te], X[:, SEL]
    rank_hi = (df["p1_rank"].fillna(2000) < df["p2_rank"].fillna(2000)).values[te]
    results["Higher rank wins"] = dict(acc=float(np.mean(rank_hi == yt)))
    print(f"  higher rank wins: {results['Higher rank wins']['acc']:.1%}")
    cur = probs["Current model"]
    cal = E.calibration(yt, cur)
    print("\nCalibration (favourite's predicted vs actual):")
    for c in cal:
        print(f"  {c['bin']:>9}  n={c['n']:5}  predicted {c['predicted']:.1%}  actual {c['actual']:.1%}")
    surf, lvl = df["surface"].values[te], df["level"].values[te]
    print("\nBy surface:", {s: f"{np.mean((cur[surf == s] > .5) == yt[surf == s]):.1%}" for s in E.SURFACES})
    print("Slams vs rest:", {k: f"{np.mean((cur[m_] > .5) == yt[m_]):.1%}" for k, m_ in (("Slam", lvl == "G"), ("non-Slam", lvl != "G"))})

    # ---------- what drives the logistic model ----------
    sd = np.vstack([X[tr2], -X[tr2]]).std(axis=0)
    imp = sorted(zip(FEATURES, logit.coef_[0], logit.coef_[0] * sd), key=lambda t: -abs(t[2]))
    print("\nLogistic weights (coef x std = push in log-odds per typical gap):")
    for f, c, e in imp:
        print(f"  {f:14} coef {c:+.3f}   effect {e:+.3f}")

    # ---------- production model: all seasons ----------
    allm = season >= WARMUP
    caps_all = caps_from(X_all[allm][:, SEL])
    prod = fit_model(np.clip(X_all[allm][:, SEL], -caps_all, caps_all), y[allm], season[allm])
    model = {"asof": str(df["date"].max().date()), "features": FEATURES, "coef": prod.coef_[0].round(6).tolist(),
             "caps": caps_all.round(6).tolist(), "elo_params": params, "tour_avg": S["avg"],
             "shrink_pts": SHRINK_PTS, "stat_window": STAT_WINDOW,
             "test": {**results["Current model"], "previous": results["Previous model (24 features)"], "rank_acc": results["Higher rank wins"]["acc"]}, "trained_on": f"{WARMUP}-{df['season'].max()}",
             "n_train": int(allm.sum())}
    (OUT / "model.json").write_text(json.dumps(model, indent=1))
    print(f"production model (trained {WARMUP}-{df['season'].max()}, {allm.sum()} matches) -> {OUT / 'model.json'}")
    export_dashboard(df, S, model)

    json.dump({"val": val, "test": results, "calibration": cal,
               "weights": {f: dict(coef=float(c), effect=float(e)) for f, c, e in imp}},
              open(OUT / "model_backtest.json", "w"), indent=1)
    np.save(OUT / "features.npy", X_all)
    print(f"\nwrote {OUT / 'model_backtest.json'}")


if __name__ == "__main__":
    main()
