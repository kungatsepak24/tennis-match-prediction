"""Corrected match results, shared by the site (build_dashboard_data.py) and the prediction models (predict_*.py)."""
import pandas as pd

PLAYED = {"STATUS_FINAL", "STATUS_RETIRED", "STATUS_DEFAULTED"}


def fix_results(m):
    """ESPN names the wrong winner for some matches, mostly retirements. Swap the winner where Sackmann's records disagree with ESPN
    AND the match data proves it: the "loser" played a later round and the "winner" did not or, when rounds cannot tell, the "loser"
    won more sets. Matches where ESPN marks neither player as the winner are settled the same way. Also move a match back one round when
    its winner is listed twice in the same round (not 2007, when some events had groups). Returns (m, corrected, moved)."""
    order = {"Round 1": 1, "Round 2": 2, "Round 3": 3, "Round 4": 4, "Quarterfinal": 5, "Semifinal": 6, "Final": 7}
    m = m.copy()
    d = m[m["status"].isin(PLAYED | {"STATUS_WALKOVER"})]
    o = d["round"].map(order)
    seen = pd.concat([pd.DataFrame({"e": d["event_id"], "s": d["season"], "p": d[p], "o": o}) for p in ("p1_id", "p2_id")]).dropna()
    last = seen.groupby(["e", "s", "p"])["o"].max().to_dict()
    swap = {}
    nobody = m["status"].isin(PLAYED) & m["p1_winner"].notna() & (m["p1_winner"].astype("boolean") == m["p2_winner"].astype("boolean")).fillna(True)
    for r in m[(m["result_conflict"].astype("boolean").fillna(False).astype(bool) & m["p1_winner"].notna()) | nobody].itertuples():
        k, p1w = order.get(r.round), None if nobody[r.Index] else bool(r.p1_winner)
        a, b = (last.get((r.event_id, r.season, p), 0) for p in (r.p1_id, r.p2_id))
        if k and (a > k) != (b > k):
            truth = a > k
        else:
            sets = 0
            for i in range(1, 6):
                x, y = getattr(r, f"p1_set{i}"), getattr(r, f"p2_set{i}")
                if pd.notna(x) and pd.notna(y) and max(x, y) >= 6 and (abs(x - y) >= 2 or max(x, y) == 7):
                    sets += 1 if x > y else -1
            truth = p1w if sets == 0 else sets > 0
        if truth is not None and truth != p1w:
            swap[r.Index] = truth
    m.loc[list(swap), "p1_winner"] = list(swap.values())
    m.loc[list(swap), "p2_winner"] = [not v for v in swap.values()]
    d = m[m["status"].isin(PLAYED) & m["round"].isin(["Round 2", "Round 3", "Round 4"]) & m["p1_winner"].notna() & (m["season"] > 2007)].sort_values("match_order")
    w = d["p1_id"].where(d["p1_winner"].astype(bool), d["p2_id"])
    twice = d.index[pd.DataFrame({"e": d["event_id"], "s": d["season"], "r": d["round"], "w": w}).duplicated(keep="last")]
    m.loc[twice, "round"] = m.loc[twice, "round"].map({"Round 2": "Round 1", "Round 3": "Round 2", "Round 4": "Round 3"})
    return m, list(swap), list(twice)
