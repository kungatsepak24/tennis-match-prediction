#!/usr/bin/env python3
"""Step 3 of the match predictor: a point-based score model on top of the win model.

    python3 predict_score.py            -> rebuild features (a few minutes), fit, backtest, export
    python3 predict_score.py --cached   -> reuse the features saved by the last run

Each match comes down to two numbers: pA and pB, the chance A (or B) wins a point on their own serve.
  level L = (pA + pB) / 2  how serve-dominated the match is. From both players' opponent-adjusted serve and
                           return ratings on the surface plus the tournament's court speed (predict_rating.py),
                           recalibrated per surface on past seasons.
  gap   d = (pA - pB) / 2  who is better. Solved so the score model's win chance equals the win model's
                           (predict_model.py), so the score never disagrees with the headline probability.
Points are treated as independent and the scoring rules are applied exactly:
point -> game -> tiebreak -> set -> match (10-point tiebreak in a Grand Slam deciding set).
Real matches are less even than a fixed-probability model predicts, so the gap varies at two levels:
  sigma      form on the day: one draw for the whole match (more straight-sets wins, both ways)
  set_sigma  swings within a match: a fresh draw for every set (more lopsided sets, fewer games)
Both are fitted per format (best of 3 / best of 5) on 2022-23 by the joint likelihood of set score and games.

Backtest on 2024-26 against the current set-score method (each set an equal coin flip) and base rates.
"""
import argparse
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from numpy.polynomial.hermite_e import hermegauss

import predict_elo as E
import predict_model as M

OUT = E.OUT
GMAX = 66                     # total games 0..65 (five sets of 7-6)
SETS = {3: [(2, 0), (2, 1), (1, 2), (0, 2)], 5: [(3, 0), (3, 1), (3, 2), (2, 3), (1, 3), (0, 3)]}
CLIP = (0.25, 0.95)
ND, NS = 7, 5                 # quadrature nodes for match-level / set-level variation
SIGMAS = (0.02, 0.025, 0.03, 0.035, 0.04, 0.045)
SET_SIGMAS = (0.0, 0.02, 0.04, 0.055)
SET_Z, SET_W = hermegauss(NS)
SET_W = SET_W / SET_W.sum()


# ---------------------------------------------------------------- scoring engine (vectorised over matches)
def hold(p):
    """P(server wins a game) when they win each point with probability p."""
    q = 1 - p
    return p ** 4 * (1 + 4 * q + 10 * q * q) + 20 * (p * q) ** 3 * p * p / (1 - 2 * p * q)


def tiebreak(a, b, T):
    """P(X wins a first-to-T tiebreak, win by two). X serves point 1, then serve alternates every two points.
    a = P(X wins a point on X's serve), b = P(X wins a point on Y's serve)."""
    pr, win = {(0, 0): 1.0}, 0.0
    for k in range(2 * T - 2):
        pw = a if ((k + 1) // 2) % 2 == 0 else b
        for i in range(k + 1):
            s = pr.pop((i, k - i), None)
            if s is None:
                continue
            j = k - i
            if i + 1 == T:
                win = win + s * pw
            else:
                pr[(i + 1, j)] = pr.get((i + 1, j), 0) + s * pw
            if j + 1 < T:
                pr[(i, j + 1)] = pr.get((i, j + 1), 0) + s * (1 - pw)
    s = pr.pop((T - 1, T - 1))
    return win + s * a * b / (a * b + (1 - a) * (1 - b))


def set_dist(px, py, T):
    """Final game score of a set {(x, y): prob}; X serves the first game. px/py = each player's point-on-serve
    win chance. 6-6 goes to a first-to-T tiebreak (X serves first), recorded as 7-6."""
    h, r = hold(px), 1 - hold(py)
    pr, out = {(0, 0): 1.0}, {}
    for k in range(12):
        g = h if k % 2 == 0 else r
        for i in range(k + 1):
            s = pr.pop((i, k - i), None)
            if s is None:
                continue
            j = k - i
            for ni, nj, pp in ((i + 1, j, g), (i, j + 1, 1 - g)):
                dst = out if max(ni, nj) >= 6 and abs(ni - nj) >= 2 else pr
                dst[(ni, nj)] = dst.get((ni, nj), 0) + s * pp
    s = pr.pop((6, 6))
    t = tiebreak(px, 1 - py, T)
    out[(7, 6)], out[(6, 7)] = s * t, s * (1 - t)
    return out


def set_dist_mix(px, py, T, set_sd=0.0):
    """set_dist averaged over a set-level swing in the gap (independent for every set)."""
    if set_sd == 0:
        return set_dist(px, py, T)
    acc = {}
    for z, w in zip(SET_Z, SET_W):
        for k, v in set_dist(np.clip(px + set_sd * z, *CLIP), np.clip(py - set_sd * z, *CLIP), T).items():
            acc[k] = acc.get(k, 0) + w * v
    return acc


def match_dist(pA, pB, bo, final_T, games=True, set_sd=0.0):
    """Distribution of the final score. Returns {(sets A, sets B): array}; with games=True each array has
    shape (..., 2, GMAX) = [no tiebreak / at least one tiebreak, total games]. First server is a coin toss;
    after each set the first server switches if the set had an odd number of games (tiebreak = one game)."""
    pA, pB = np.asarray(pA, float), np.asarray(pB, float)
    need = bo // 2 + 1
    sd = {}
    for fin in (False, True):
        T = final_T if fin else 7
        sd[(0, fin)] = set_dist_mix(pA, pB, T, set_sd)
        sd[(1, fin)] = {(y, x): v for (x, y), v in set_dist_mix(pB, pA, T, -set_sd).items()}
    init = np.zeros(pA.shape + ((2, GMAX) if games else ()))
    if games:
        init[..., 0, 0] = 0.5
    else:
        init[...] = 0.5
    st, out = {(0, 0, 0): init, (0, 0, 1): init.copy()}, {}
    for n in range(2 * need - 1):
        for sa in range(n + 1):
            sb = n - sa
            for srv in (0, 1):
                cur = st.pop((sa, sb, srv), None)
                if cur is None:
                    continue
                decider = sa == need - 1 and sb == need - 1
                for (x, y), v in sd[(srv, decider)].items():
                    g = x + y
                    if games:
                        add = np.zeros_like(cur)
                        if g == 13:
                            add[..., 1, g:] = (cur[..., 0, :-g] + cur[..., 1, :-g]) * v[..., None]
                        else:
                            add[..., :, g:] = cur[..., :, :-g] * v[..., None, None]
                    else:
                        add = cur * v
                    nsa, nsb = sa + (x > y), sb + (y > x)
                    if nsa == need or nsb == need:
                        out[(nsa, nsb)] = out.get((nsa, nsb), 0) + add
                    else:
                        k = (nsa, nsb, srv ^ (g % 2))
                        st[k] = st.get(k, 0) + add
    return out


# ---------------------------------------------------------------- day-to-day variation + calibration
def nodes(sigma):
    """[(gap offset, level offset, weight)] - Gauss-Hermite points for the match-level swing in the gap.
    (The level offset is kept in the format for the dashboard; it is always 0.)"""
    zd, wd = hermegauss(ND) if sigma > 0 else (np.zeros(1), np.ones(1))
    return [(sigma * a, 0.0, w) for a, w in zip(zd, wd / wd.sum())]


def probs_at(L, d, nd_):
    off_d, off_l, _ = nd_
    return np.clip(L + off_l + d + off_d, *CLIP), np.clip(L + off_l - d - off_d, *CLIP)


def win_prob(L, d, bo, T, var):
    need = bo // 2 + 1
    tot = 0.0
    for nd_ in nodes(var[0]):
        out = match_dist(*probs_at(L, d, nd_), bo, T, games=False, set_sd=var[1])
        tot = tot + nd_[2] * sum(v for (a, _), v in out.items() if a == need)
    return tot


def solve_gap(p, L, bo, T, var, iters=32):
    """Gap d so that the score model's P(A wins) equals the win model's p (bisection, vectorised).
    var = (sigma, set_sigma)."""
    lo, hi = np.full_like(p, -0.35), np.full_like(p, 0.35)
    for _ in range(iters):
        mid = (lo + hi) / 2
        up = win_prob(L, mid, bo, T, var) < p
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    return (lo + hi) / 2


def full_dist(p, L, bo, T, var):
    d = solve_gap(p, L, bo, T, var)
    acc = {}
    for nd_ in nodes(var[0]):
        for k, v in match_dist(*probs_at(L, d, nd_), bo, T, set_sd=var[1]).items():
            acc[k] = acc.get(k, 0) + nd_[2] * v
    return acc, d


# ---------------------------------------------------------------- data
def actual_scores(df):
    """Per match (A = p1): sets won, total games, any tiebreak, first-set score, and whether the score is a
    standard completed one (no retirement, every set 6-x / 7-5 / 7-6)."""
    m = E.tour_matches()
    assert (m["p1_id"].astype(str).values == df["p1"].values).all()
    a = np.stack([pd.to_numeric(m[f"p1_set{i}"], errors="coerce").values.astype(float) for i in range(1, 6)], 1)
    b = np.stack([pd.to_numeric(m[f"p2_set{i}"], errors="coerce").values.astype(float) for i in range(1, 6)], 1)
    played = ~np.isnan(a) & ~np.isnan(b)
    hi, lo = np.fmax(a, b), np.fmin(a, b)
    okset = ((hi == 6) & (lo <= 4)) | ((hi == 7) & ((lo == 5) | (lo == 6)))
    sa = ((a > b) & played).sum(1)
    sb = ((b > a) & played).sum(1)
    bo = df["best_of"].values.astype(int)
    need = bo // 2 + 1
    contiguous = (played.cumsum(1) == np.arange(1, 6)) | ~played
    valid = (~df["retired"].values & (np.where(played, okset, True)).all(1) & contiguous.all(1)
             & (np.maximum(sa, sb) == need) & (np.minimum(sa, sb) < need) & np.isin(bo, (3, 5)))
    games = np.where(played, a + b, 0).sum(1).astype(int)
    tb = (played & (hi == 7) & (lo == 6)).any(1)
    return dict(valid=valid, sa=sa, sb=sb, games=games, tb=tb, first=(a[:, 0], b[:, 0]),
                won=df["p1_won"].values)


def final_tb(df):
    """Deciding-set tiebreak length: 10 at Grand Slams (main draw and qualifying, since 2022), else 7."""
    return np.where(df["level"].values == "G", 10, 7)


# ---------------------------------------------------------------- level calibration
def raw_level(sv, avg_ret):
    """Barnett-Clarke: pA = srvA - (retB - avg_ret), pB likewise; level = their mean."""
    return (sv[:, 0] + sv[:, 2] - sv[:, 1] - sv[:, 3]) / 2 + avg_ret


def fit_level(df, Lraw, mask):
    """Per surface, actual serve-point win rate of the match ~ a + b * Barnett-Clarke level (weighted by points)."""
    won = df[["p1_1stWon", "p1_2ndWon", "p2_1stWon", "p2_2ndWon"]].sum(1, min_count=4).values
    pts = (df["p1_svpt"] + df["p2_svpt"]).values
    ok = mask & np.isfinite(won) & np.isfinite(pts) & (pts > 40) & np.isfinite(Lraw)
    coef = {}
    for s in E.SURFACES:
        k = ok & (df["surface"].values == s)
        w = pts[k]
        X = np.c_[np.ones(k.sum()), Lraw[k]]
        coef[s] = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (w * won[k] / pts[k])).tolist()
    return coef


def apply_level(df, Lraw, coef):
    s = df["surface"].values
    a = np.array([coef[x][0] for x in s]); b = np.array([coef[x][1] for x in s])
    return a + b * Lraw


# ---------------------------------------------------------------- evaluation
EPS = 1e-9


def run(p, L, bo, T, idx, par):
    """Score distributions for the matches in idx, grouped by (best of, final tiebreak).
    par = {best of: (sigma, set_sigma)}; formats missing from par are skipped."""
    res = {}
    for b in par:
        for t in (7, 10):
            k = idx[(bo[idx] == b) & (T[idx] == t)]
            if len(k):
                res[(b, t)] = (k, *full_dist(p[k], L[k], b, t, par[b]))
    return res


def evaluate(res, act, base=None):
    """Joint log-lik of (set score, total games) plus per-part metrics. base: dict of baseline tables."""
    ll_joint, ll_sets, ll_games, ll_cf, n = 0.0, 0.0, 0.0, 0.0, 0
    hit, abs_err, tb_brier, ou_brier = 0, 0.0, 0.0, 0.0
    rows = []
    for (b, t), (k, dist, d) in res.items():
        keys = SETS[b]
        J = np.stack([dist[s] for s in keys], 1)            # (n, nsets, 2, G)
        si = np.array([keys.index((x, y)) for x, y in zip(act["sa"][k], act["sb"][k])])
        g = act["games"][k]
        r = np.arange(len(k))
        joint = J[r, si].sum(1)[r, g]
        pset = J.sum((2, 3))
        pg = J.sum((1, 2))
        ptb = J[:, :, 1].sum((1, 2))
        mean_g = (pg * np.arange(GMAX)).sum(1)
        line = 22.5 if b == 3 else 38.5
        pover = pg[:, int(line) + 1:].sum(1)
        ll_joint += np.log(joint + EPS).sum()
        ll_sets += np.log(pset[r, si] + EPS).sum()
        ll_games += np.log(pg[r, g] + EPS).sum()
        hit += (pset.argmax(1) == si).sum()
        abs_err += np.abs(mean_g - g).sum()
        tb_brier += ((ptb - act["tb"][k]) ** 2).sum()
        ou_brier += ((pover - (g > line)) ** 2).sum()
        n += len(k)
        rows.append(pd.DataFrame({"bo": b, "mean_g": mean_g, "g": g, "ptb": ptb, "tb": act["tb"][k],
                                  "pover": pover, "over": g > line, "p_straight": pset[:, [0, -1]].sum(1),
                                  "straight": np.isin(si, [0, len(keys) - 1])}))
    return dict(n=n, joint_ll=ll_joint / n, set_logloss=-ll_sets / n, set_acc=hit / n,
                games_logloss=-ll_games / n, games_mae=abs_err / n, tb_brier=tb_brier / n,
                ou_brier=ou_brier / n), pd.concat(rows, ignore_index=True)


def fit_one(p, L, bo, T, idx, par, act):
    return evaluate(run(p, L, bo, T, idx, par), act)


def coinflip_sets(p, bo):
    """The current dashboard method: per-set chance q solved from p, sets independent."""
    def m_from_q(q):
        return np.where(bo == 5, q ** 3 * (10 - 15 * q + 6 * q * q), q * q * (3 - 2 * q))
    lo, hi = np.zeros_like(p), np.ones_like(p)
    for _ in range(60):
        mid = (lo + hi) / 2
        up = m_from_q(mid) < p
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    q = (lo + hi) / 2; r = 1 - q
    three = np.stack([q * q, 2 * q * q * r, 2 * r * r * q, r * r], 1)
    five = np.stack([q ** 3, 3 * q ** 3 * r, 6 * q ** 3 * r * r, 6 * r ** 3 * q * q, 3 * r ** 3 * q, r ** 3], 1)
    return three, five


def baselines(act, bo, surface, p, train, test):
    """Base rates from training seasons: total games by format, tiebreak rate by format x surface,
    plus the coin-flip set method on the test matches."""
    out = {}
    g_tab = {b: np.bincount(act["games"][train & (bo == b)], minlength=GMAX)[:GMAX] + 0.5 for b in (3, 5)}
    g_tab = {b: v / v.sum() for b, v in g_tab.items()}
    tb_tab = {(b, s): act["tb"][train & (bo == b) & (surface == s)].mean() for b in (3, 5) for s in E.SURFACES}
    k = np.where(test)[0]
    ll_g = np.mean([np.log(g_tab[b][g]) for b, g in zip(bo[k], act["games"][k])])
    mae = np.mean([abs((g_tab[b] * np.arange(GMAX)).sum() - g) for b, g in zip(bo[k], act["games"][k])])
    ptb = np.array([tb_tab[(b, s)] for b, s in zip(bo[k], surface[k])])
    tb_b = np.mean((ptb - act["tb"][k]) ** 2)
    ou = np.mean([(g_tab[b][int(22.5 if b == 3 else 38.5) + 1:].sum() - (g > (22.5 if b == 3 else 38.5))) ** 2
                  for b, g in zip(bo[k], act["games"][k])])
    three, five = coinflip_sets(p[k], bo[k])
    ll_s, hit = [], 0
    for i, j in enumerate(k):
        keys = SETS[bo[j]]
        dist = three[i] if bo[j] == 3 else five[i]
        si = keys.index((act["sa"][j], act["sb"][j]))
        ll_s.append(np.log(dist[si] + EPS)); hit += dist.argmax() == si
    joint = np.mean([np.log(((three[i] if bo[j] == 3 else five[i])[SETS[bo[j]].index((act["sa"][j], act["sb"][j]))])
                            * g_tab[bo[j]][act["games"][j]] + EPS) for i, j in enumerate(k)])
    out = dict(n=len(k), joint_ll=joint, set_logloss=-np.mean(ll_s), set_acc=hit / len(k),
               games_logloss=-ll_g, games_mae=mae, tb_brier=tb_b, ou_brier=ou)
    return out


def show(name, r):
    print(f"  {name:34} joint {r['joint_ll']:7.4f}  sets: logloss {r['set_logloss']:.4f} acc {r['set_acc']:.1%}"
          f"  games: logloss {r['games_logloss']:.4f} MAE {r['games_mae']:.2f}  TB brier {r['tb_brier']:.4f}"
          f"  O/U brier {r['ou_brier']:.4f}")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cached", action="store_true")
    ap.add_argument("--old-level", action="store_true", help="benchmark: serve level from raw serve/return %%, nothing exported")
    args = ap.parse_args()
    cache = OUT / "score_inputs.npz"
    df = E.load()
    params = json.loads((OUT / "elo_backtest.json").read_text())["params"]
    if args.cached and cache.exists():
        z = np.load(cache)                       # also written by predict_model.py
        X_raw, SV, Lnew, avg_ret = z["X"], z["sv"], z["level"], float(z["avg_ret"])
        assert len(X_raw) == len(df), "cache is out of date: run without --cached"
    else:
        X_raw, _, S = M.build(df, params)
        SV, Lnew, avg_ret = S["sv"], S["level"], S["avg"]["ret"]
        np.savez(cache, X=X_raw, sv=SV, level=Lnew, avg_ret=avg_ret)
    X_raw = X_raw[:, M.SEL]
    y = df["p1_won"].values.astype(float)
    season = df["season"].values
    bo = df["best_of"].values.astype(int)
    T = final_tb(df)
    surface = df["surface"].values
    act = actual_scores(df)
    print(f"{len(df)} matches, {act['valid'].sum()} with a standard completed score")

    caps = M.caps_from(X_raw[(season >= M.WARMUP) & (season < M.VAL[0])])
    X = np.clip(X_raw, -caps, caps)
    Lraw = Lnew if not args.old_level else raw_level(SV, avg_ret)
    phases = {
        "val": ((season >= M.WARMUP) & (season < M.VAL[0]), (season >= M.VAL[0]) & (season <= M.VAL[1])),
        "test": ((season >= M.WARMUP) & (season < E.TEST[0]), (season >= E.TEST[0]) & (season <= E.TEST[1])),
    }
    P, LV = {}, {}
    for ph, (tr, te) in phases.items():
        logit = M.fit_model(X[tr], y[tr], season[tr])
        P[ph] = logit.predict_proba(X)[:, 1]
        coef = fit_level(df, Lraw, tr)
        LV[ph] = apply_level(df, Lraw, coef)
        print(f"{ph}: level calibration {({s: [round(c, 3) for c in v] for s, v in coef.items()})}")

    # ---- fit the two kinds of variation on 2022-23, separately for each format ----
    tr, va = phases["val"]
    iv = np.where(va & act["valid"])[0]
    print(f"\n--- fit variation on {M.VAL[0]}-{M.VAL[1]}: joint log-lik of (set score, total games) ---")
    chosen = {}
    for b in (3, 5):
        ib = iv[bo[iv] == b]
        grid = {}
        print(f"best of {b} ({len(ib)} matches)")
        combos = [(sg, ss) for sg in SIGMAS for ss in SET_SIGMAS]
        for (sg, ss), (r, rows) in zip(combos, Parallel(n_jobs=4)(
                delayed(fit_one)(P["val"], LV["val"], bo, T, ib, {b: c}, act) for c in combos)):
                grid[(sg, ss)] = r
                print(f"  sigma {sg:.3f} set_sigma {ss:.3f}: joint {r['joint_ll']:.4f}  sets {r['set_logloss']:.4f}  "
                      f"games {r['games_logloss']:.4f}  straight sets {rows['p_straight'].mean():.1%} vs "
                      f"{rows['straight'].mean():.1%}  games {rows['mean_g'].mean():.2f} vs {rows['g'].mean():.2f}")
        chosen[b] = max(grid, key=lambda k: grid[k]["joint_ll"])
        print(f"  chosen for best of {b}: sigma {chosen[b][0]}, set_sigma {chosen[b][1]}")

    # ---- test 2024-26 ----
    tr, te = phases["test"]
    it = np.where(te & act["valid"])[0]
    print(f"\n=== TEST {E.TEST[0]}-{E.TEST[1]} ({len(it)} completed matches; trained {M.WARMUP}-{E.TEST[0] - 1}) ===")
    base = baselines(act, bo, surface, P["test"], tr & act["valid"], te & act["valid"])
    show("Coin-flip sets + base rates", base)
    configs = {"Point model, fixed probabilities": {3: (0.0, 0.0), 5: (0.0, 0.0)},
               "One setting for both formats": {3: (0.035, 0.0), 5: (0.035, 0.0)},
               "Fitted per format": chosen}
    results, by_format, rows_by = {}, {}, {}
    for name, par in configs.items():
        res = run(P["test"], LV["test"], bo, T, it, par)
        results[name], rows_by[name] = evaluate(res, act)
        by_format[name] = {b: evaluate({k: v for k, v in res.items() if k[0] == b}, act) for b in (3, 5)}
        show(name, results[name])
    for b in (3, 5):
        print(f"\n  best of {b} only:")
        for name in configs:
            r, rows = by_format[name][b]
            show(name, r)
            print(f"  {'':34} straight sets {rows['p_straight'].mean():.1%} vs {rows['straight'].mean():.1%}   "
                  f"games {rows['mean_g'].mean():.2f} vs {rows['g'].mean():.2f}   "
                  f"P(tiebreak) {rows['ptb'].mean():.1%} vs {rows['tb'].mean():.1%}")
    final, rows = results["Fitted per format"], rows_by["Fitted per format"]

    print("\nFitted model, predicted vs actual by predicted total-games quintile:")
    for b in (3, 5):
        rb = rows[rows["bo"] == b].copy()
        rb["q"] = pd.qcut(rb["mean_g"], 5, labels=False)
        print(f"  best of {b}:")
        for q, g in rb.groupby("q"):
            print(f"    n={len(g):5}  games {g['mean_g'].mean():5.2f} vs {g['g'].mean():5.2f}   "
                  f"P(tiebreak) {g['ptb'].mean():.1%} vs {g['tb'].mean():.1%}   "
                  f"P(straight sets) {g['p_straight'].mean():.1%} vs {g['straight'].mean():.1%}")

    if args.old_level:
        return
    # ---- production: level calibration on all seasons ----
    allm = season >= M.WARMUP
    coef_all = fit_level(df, Lraw, allm)
    fmt = {str(b): {"sigma": chosen[b][0], "set_sigma": chosen[b][1],
                    "nodes": [[round(a, 8), round(l, 8), round(w, 10)] for a, l, w in nodes(chosen[b][0])],
                    "set_nodes": ([[round(chosen[b][1] * z, 8), round(w, 10)] for z, w in zip(SET_Z, SET_W)]
                                  if chosen[b][1] > 0 else [[0.0, 1.0]])} for b in (3, 5)}
    export = {"level": coef_all, "avg_ret": avg_ret, "formats": fmt, "clip": CLIP, "final_tb": {"3": 7, "5": 10},
              "test": {"point_model": final, "baseline": base, "fixed": results["Point model, fixed probabilities"],
                       "by_format": {str(b): by_format["Fitted per format"][b][0] for b in (3, 5)}},
              "n_test": len(it), "test_seasons": list(E.TEST)}
    (OUT / "score_model.json").write_text(json.dumps(export, indent=1, default=float))
    dest = E.ROOT / "dashboard" / "data" / "score.json"
    dest.write_text(json.dumps(export, separators=(",", ":"), default=float))
    print(f"\nwrote {OUT / 'score_model.json'} and {dest}")

    # reference cases for the JS port
    rng = np.random.default_rng(3)
    cases = []
    for i in range(24):
        b = 5 if i % 3 == 0 else 3
        t = 10 if b == 5 else 7
        p = float(rng.uniform(0.05, 0.95)); L = float(rng.uniform(0.56, 0.70))
        dist, d = full_dist(np.array([p]), np.array([L]), b, t, chosen[b])
        sets = {f"{x}-{y}": float(dist[(x, y)].sum()) for x, y in SETS[b]}
        pg = sum(v[0].sum(0) for v in dist.values())
        ptb = float(sum(v[0, 1].sum() for v in dist.values()))
        cases.append(dict(p=p, L=L, bo=b, T=t, d=float(d[0]), sets=sets, mean_games=float((pg * np.arange(GMAX)).sum()),
                          p_tb=ptb))
    (OUT / "score_js_cases.json").write_text(json.dumps(cases))

if __name__ == "__main__":
    main()
