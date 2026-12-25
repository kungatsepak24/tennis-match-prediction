"""Serve/return ratings for the match predictor (used by predict_model.py).

Every player carries six numbers: serve and return strength on hard, clay and grass, in share of points won
versus the tour average. After each match they are updated with a Kalman filter, which gives four things the
Elo ratings don't have:
  - it learns from how many points were won on serve and return, not only from who won
  - it adjusts for the opponent (68% of serve points against a top returner counts for more)
  - the surfaces are linked, so a clay result also moves the hard-court rating, by a fitted amount
  - it knows how sure it is: few or old matches -> wide uncertainty -> prediction pulled toward 50/50
Matches without serve stats update the rating from the share of games won instead.

PARAMS were tuned on 2011-2021 only (one-variable log-loss); see research/match_prediction_upgrade.md.
"""
import numpy as np
import pandas as pd

try:
    from numba import njit
except ImportError:                      # works without numba, just slower (minutes instead of seconds)
    def njit(*a, **k):
        return a[0] if a and callable(a[0]) else (lambda f: f)

SURFACES = ("Hard", "Clay", "Grass")
NAMES = ("vs", "vr", "rho_s", "rho_r", "qs", "qr", "tau", "newcomer", "k_games", "v_games", "cross", "win")
#  vs, vr      starting variance of serve / return strength      qs, qr   how fast they drift per day
#  rho_s/r     how alike the surfaces are                        cross    link between serve and return
#  tau         match-to-match noise beyond the point count       newcomer how much lower Challenger debutants start
#  k_games, v_games   points gap per share-of-games gap, and its noise       win   weight on the result itself
PARAMS = np.array([.00155, .0025, .984, .933, 1.25e-6, 2.2e-7, .001, .003, .51, .007, .15, 1.03])
FAST = PARAMS.copy(); FAST[4:6] *= 12    # same filter with a short memory: current form
SCALE, UNC = 18.0, .006                  # points gap -> log-odds scale, and uncertainty shrink constant


def noise_matrices(p):
    vs, vr, rs, rr, qs, qr, cr = p[0], p[1], p[2], p[3], p[4], p[5], p[10]
    P0, Q = np.zeros((6, 6)), np.zeros((6, 6))
    for i in range(3):
        for j in range(3):
            c, d = (1.0, 1.0) if i == j else (rs, rr)
            e = cr * (1.0 if i == j else min(rs, rr))
            P0[i, j], Q[i, j] = vs * c, qs * c
            P0[3 + i, 3 + j], Q[3 + i, 3 + j] = vr * d, qr * d
            P0[i, 3 + j] = P0[3 + j, i] = e * np.sqrt(vs * vr)
            Q[i, 3 + j] = Q[3 + j, i] = e * np.sqrt(qs * qr)
    return P0, Q


@njit(cache=True)
def _filter(a, b, s, day, na, nb, ya, yb, gd, gt, won, tour, n, p, P0, Q):
    """out per match, before it is played: serve A, return A, serve B, return B, var A, var B, surface serve average."""
    tau, newcomer, kg, vg, vw = p[6], p[7], p[8], p[9], p[11]
    m = np.zeros((n, 6)); P = np.zeros((n, 6, 6)); last = np.full(n, -1)
    for i in range(n):
        P[i] = P0
    mu = np.array([.625, .60, .65]); N = len(a); out = np.zeros((N, 7))
    for t in range(N):
        A, B, k = a[t], b[t], s[t]
        for X in (A, B):
            if last[X] < 0:
                m[X, :] = 0. if tour[t] else -newcomer / 2
            else:                                  # uncertainty grows with time away, up to a newcomer's
                P[X] += Q * (day[t] - last[X])
                f = max(P[X, 0, 0] / P0[0, 0], P[X, 3, 3] / P0[3, 3])
                if f > 1:
                    P[X] /= f
            last[X] = day[t]
        out[t, 0] = m[A, k]; out[t, 1] = m[A, 3 + k]; out[t, 2] = m[B, k]; out[t, 3] = m[B, 3 + k]
        out[t, 4] = P[A, k, k] + P[A, 3 + k, 3 + k] + 2 * P[A, k, 3 + k]
        out[t, 5] = P[B, k, k] + P[B, 3 + k, 3 + k] + 2 * P[B, k, 3 + k]
        out[t, 6] = mu[k]
        if ya[t] == ya[t]:                         # serve stats: one update per player's service points
            for side in range(2):
                X, Y = (A, B) if side == 0 else (B, A)
                y, pts = (ya[t], na[t]) if side == 0 else (yb[t], nb[t])
                r = y - (mu[k] + m[X, k] - m[Y, 3 + k])
                hx = P[X][:, k].copy(); hy = -P[Y][:, 3 + k].copy()
                V = P[X, k, k] + P[Y, 3 + k, 3 + k] + .23 / pts + tau
                m[X] += hx * r / V; m[Y] += hy * r / V
                for i in range(6):
                    for j in range(6):
                        P[X, i, j] -= hx[i] * hx[j] / V; P[Y, i, j] -= hy[i] * hy[j] / V
                if tour[t]:
                    mu[k] += .002 * r
        elif gd[t] == gd[t]:                       # no stats: share of games won
            r = kg * gd[t] - (m[A, k] + m[A, 3 + k] - m[B, k] - m[B, 3 + k])
            ha = P[A][:, k] + P[A][:, 3 + k]; hb = -(P[B][:, k] + P[B][:, 3 + k])
            V = ha[k] + ha[3 + k] - hb[k] - hb[3 + k] + vg * 20 / max(gt[t], 6)
            m[A] += ha * r / V; m[B] += hb * r / V
            for i in range(6):
                for j in range(6):
                    P[A, i, j] -= ha[i] * ha[j] / V; P[B, i, j] -= hb[i] * hb[j] / V
        # the result itself
        d = m[A, k] + m[A, 3 + k] - m[B, k] - m[B, 3 + k]; z = 1 / (1 + np.exp(-18 * d))
        ha = P[A][:, k] + P[A][:, 3 + k]; hb = -(P[B][:, k] + P[B][:, 3 + k])
        V = ha[k] + ha[3 + k] - hb[k] - hb[3 + k]; info = 18 * 18 * z * (1 - z) * vw
        f = 1 / (1 + info * V)
        m[A] += ha * 18 * vw * (won[t] - z) * f; m[B] += hb * 18 * vw * (won[t] - z) * f
        for i in range(6):
            for j in range(6):
                P[A, i, j] -= ha[i] * ha[j] * info * f; P[B, i, j] -= hb[i] * hb[j] * info * f
    return out, m, P, last, mu


def edge(o):
    """Rating gap in log-odds units, shrunk toward 0 when either rating is uncertain."""
    return (o[:, 0] + o[:, 1] - o[:, 2] - o[:, 3]) / np.sqrt(1 + (o[:, 4] + o[:, 5]) / UNC) * SCALE


class Ratings:
    """Runs the slow (main) and fast (form) filters over a match stream in chronological order."""

    def __init__(self, st):
        ids = pd.unique(np.concatenate([st["p1"].values.astype(object), st["p2"].values.astype(object)]))
        self.ix = {k: i for i, k in enumerate(ids)}
        num = lambda c: st[c].values.astype(float)
        a, b = st["p1"].map(self.ix).values.astype(np.int64), st["p2"].map(self.ix).values.astype(np.int64)
        s = st["surface"].map({x: i for i, x in enumerate(SURFACES)}).values.astype(np.int64)
        day = st["date"].values.astype("datetime64[D]").astype(np.int64)
        na, nb = num("p1_svpt"), num("p2_svpt")
        wa, wb = num("p1_1stWon") + num("p1_2ndWon"), num("p2_1stWon") + num("p2_2ndWon")
        ok = (na >= 20) & (nb >= 20) & np.isfinite(wa) & np.isfinite(wb)
        ya = np.where(ok, wa / np.where(ok, na, 1), np.nan); yb = np.where(ok, wb / np.where(ok, nb, 1), np.nan)
        ga, gb = num("ga"), num("gb"); gt = ga + gb
        gd = np.where(gt >= 6, (ga - gb) / np.where(gt > 0, gt, 1), np.nan)
        args = (a, b, s, day, np.nan_to_num(na), np.nan_to_num(nb), ya, yb, gd, gt,
                st["p1_won"].values.astype(float), (st["tidx"].values >= 0).astype(np.int64), len(ids))
        self.out, self.m, self.P, self.last, self.mu = _filter(*args, PARAMS, *noise_matrices(PARAMS))
        self.fout, self.fm, self.fP, _, _ = _filter(*args, FAST, *noise_matrices(FAST))
        self.edge, self.fedge = edge(self.out), edge(self.fout)
        # how much the match's serve level beat what the two ratings implied (feeds court speed)
        self.serve_resid = (ya + yb) / 2 - self.level(self.out)

    @staticmethod
    def level(o):
        return o[:, 6] + (o[:, 0] + o[:, 2] - o[:, 1] - o[:, 3]) / 2

    def export(self, pid):
        """Final state of one player: strengths, combined serve+return variance per surface, and the two
        variances that decide when the uncertainty cap is reached."""
        i = self.ix[pid]
        comb = lambda P: [float(P[k, k] + P[3 + k, 3 + k] + 2 * P[k, 3 + k]) for k in range(3)] + [float(P[0, 0]), float(P[3, 3])]
        return dict(m=self.m[i].tolist(), v=comb(self.P[i]), fm=self.fm[i].tolist(), fv=comb(self.fP[i]),
                    d=str(np.datetime64(int(self.last[i]), "D")))


def export_params():
    """What the browser needs to grow the uncertainty between a player's last match and the match date."""
    out = {}
    for name, p in (("slow", PARAMS), ("fast", FAST)):
        P0, Q = noise_matrices(p)
        out[name] = dict(p0=[P0[0, 0], P0[3, 3]], q=[Q[0, 0], Q[3, 3]], qc=Q[0, 0] + Q[3, 3] + 2 * Q[0, 3])
    return {**out, "scale": SCALE, "unc": UNC}


def at_date(e, k, date, slow=True):
    """(serve, return, variance) of an exported player state on surface index k at `date`."""
    par = export_params()["slow" if slow else "fast"]
    m, v = (e["m"], e["v"]) if slow else (e["fm"], e["fv"])
    dt = max(0, int((np.datetime64(date, "D") - np.datetime64(e["d"], "D")) / np.timedelta64(1, "D")))
    f = max((v[3] + par["q"][0] * dt) / par["p0"][0], (v[4] + par["q"][1] * dt) / par["p0"][1], 1.0)
    return m[k], m[3 + k], (v[k] + par["qc"] * dt) / f


def home_countries(df):
    """Tournament number -> host country, inferred from who gets the wildcards (never from results)."""
    w = pd.concat([df.loc[df[f"{p}_entry"] == "WC", ["tid", f"{p}_country"]].set_axis(["t", "c"], axis=1) for p in ("p1", "p2")])
    g = w.groupby(["t", "c"]).size().reset_index(name="k").sort_values("k", kind="stable")
    tot = g.groupby("t")["k"].sum()
    top = g.groupby("t").last()
    return {t: r["c"] for t, r in top.iterrows() if r["k"] >= 3 and r["k"] / tot[t] >= .4}
