#!/usr/bin/env python3
"""ATP men's singles: ESPN results + everything we can fill (surface, pre-match ranking, match stats, bio).

Sources
  espn_data/matches_final.parquet           ESPN results (deduplicated, sorted)        - build_clean_dataset.py
  external/sackmann/atp/*                   Jeff Sackmann ATP data (CC BY-NC-SA 4.0)   - surface, stats, ranks, bio
  espn_data/espn_core_atp.json              ESPN weekly rankings + player cards        - pack_espn_cache.py

Matching ESPN -> Sackmann, iterated until nothing new links:
  pass A  both players' Sackmann ids known  -> same pair, same tournament week
  pass B  one player's id known             -> that player + identical set score, same week
  after each pass, learn ESPN player id -> Sackmann id from the linked matches (majority vote)
  (this fixes ESPN name variants like "Albert Ramos-Vinolas" and ESPN ids showing the wrong name)

Output: espn_data/atp_mens_singles.parquet (+ .csv)
"""
import glob
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
D, S = ROOT / "espn_data", ROOT / "external" / "sackmann" / "atp"
STATS = ["ace", "df", "svpt", "1stIn", "1stWon", "2ndWon", "SvGms", "bpSaved", "bpFaced"]
WIN_LO, WIN_HI = -10, 21  # ESPN match date minus Sackmann tourney_date (Monday of main draw), in days
GRASS = r"wimbledon|queen|halle|eastbourne|hertogenbosch|libema|rosmalen|mallorca|nottingham|newport|hall of fame|stuttgart.*(mercedes|boss)|grass"
CLAY = (r"roland garros|french open|monte|madrid|rome|internazionali|barcelona|hamburg|kitzb|gstaad|umag|bastad|"
        r"nordea|swedish|estoril|munich|bmw|geneva|lyon|marrakech|hassan|buenos aires|argentina|rio |brasil|"
        r"sao paulo|santiago|chile|bogota|houston|clay|cordoba|bucharest|bcr|budapest|parma|cagliari|belgrade|"
        r"serbia|istanbul|sardegna|bastad|stuttgart.*(mercedes|porsche)(?!.*grass)")


def norm(s):
    if s is None or pd.isna(s):
        return None
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().replace("'", "")
    t = re.sub(r"[^a-z ]", " ", s.replace("-", " ")).split()
    return " ".join(sorted(t)) if t else None


def games(seq):
    """[(a,b),...] -> '6-4 7-6' (winner first)."""
    return " ".join(f"{a}-{b}" for a, b in seq) if seq else None


def sack_score(s):
    return games([(int(a), int(b)) for a, b in re.findall(r"(\d+)-(\d+)", str(s))])


def pick(cand, used_e, used_s):
    """Choose one Sackmann row per ESPN row (closest to mid-tournament), each Sackmann row used once."""
    cand = cand[~cand["eidx"].isin(used_e) & ~cand["sidx"].isin(used_s)]
    cand = cand.assign(dist=(cand["off"] - 4).abs()).sort_values(["dist", "eidx"])
    return cand.drop_duplicates("eidx").drop_duplicates("sidx")


def main():
    m = pd.read_parquet(D / "matches_final.parquet")
    e = m[m["draw"] == "Men's Singles"].drop(columns=["is_doubles"]).reset_index(drop=True)
    e["eidx"] = e.index
    print(f"ESPN men's singles: {len(e)} rows ({int(e['completed'].sum())} completed)")

    # ---------- Sackmann ----------
    files = sorted(glob.glob(str(S / "atp_matches_20*.csv")) + glob.glob(str(S / "atp_matches_qual_chall_20*.csv")))
    s = pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True)
    s = s[s["tourney_date"] >= 20061201].reset_index(drop=True)
    s["sidx"] = s.index
    s["td"] = pd.to_datetime(s["tourney_date"].astype(str), format="%Y%m%d")
    s["score_w"] = s["score"].map(sack_score)
    pl = pd.read_csv(S / "atp_players.csv", low_memory=False)
    pl["key"] = (pl["name_first"].fillna("") + " " + pl["name_last"].fillna("")).map(norm)
    print(f"Sackmann ATP: {len(s)} matches (main + qualifying/challenger), {len(pl)} players")

    # ESPN score from the winner's side
    w_is_p1 = e["p1_winner"].fillna(False).astype(bool)
    p1g = e[[f"p1_set{i}" for i in range(1, 6)]].to_numpy(dtype="float")
    p2g = e[[f"p2_set{i}" for i in range(1, 6)]].to_numpy(dtype="float")
    sc = []
    for i in range(len(e)):
        a, b = (p1g[i], p2g[i]) if w_is_p1.iat[i] else (p2g[i], p1g[i])
        seq = [(int(x), int(y)) for x, y in zip(a, b) if not (np.isnan(x) or np.isnan(y))]
        sc.append(games(seq) if e["p1_winner"].notna().iat[i] else None)
    e["score_w"] = sc
    e["w_espn"] = np.where(w_is_p1, e["p1_id"], e["p2_id"])

    # ---------- initial ESPN id -> Sackmann id from names (unique names only) ----------
    pl_unique = pl.groupby("key")["player_id"].transform("nunique") == 1
    name2sid = pl[pl_unique].drop_duplicates("key").set_index("key")["player_id"].to_dict()
    # also names as written in the match files (covers players missing from atp_players.csv)
    for col, idc in (("winner_name", "winner_id"), ("loser_name", "loser_id")):
        x = s[[col, idc]].dropna().assign(k=lambda d: d[col].map(norm))
        amb = x.groupby("k")[idc].nunique()
        for k, sid in x.drop_duplicates("k").set_index("k")[idc].items():
            if amb[k] == 1:
                name2sid.setdefault(k, int(sid))
    names = pd.concat([e[["p1_id", "p1_name"]].set_axis(["pid", "name"], axis=1),
                       e[["p2_id", "p2_name"]].set_axis(["pid", "name"], axis=1)]).dropna()
    main_name = names.groupby("pid")["name"].agg(lambda x: x.mode().iat[0])
    idmap = {pid: name2sid[k] for pid, k in main_name.map(norm).items() if k in name2sid}
    print(f"ESPN players: {len(main_name)}; mapped by name: {len(idmap)}")

    # round class: qualifying / early main-draw / QF / SF / F / RR must agree between sources
    E_RC = {"Quarterfinal": "QF", "Semifinal": "SF", "Final": "F", "Gold Medal Match": "F",
            "Bronze Medal Match": "BR", "Group Stage": "RR"}
    e["rclass"] = e["round"].map(lambda r: None if pd.isna(r) else "Q" if str(r).startswith("Qualifying")
                                 else E_RC.get(r, "M"))
    s["s_rclass"] = s["round"].map(lambda r: None if pd.isna(r) else "Q" if str(r).startswith("Q") and r != "QF"
                                   else r if r in ("QF", "SF", "F", "RR", "BR") else "M")
    e_info = e[["eidx", "rclass", "edition_id"]]
    s_info = s[["sidx", "s_rclass", "tourney_id"]]

    def compatible(c, allowed):
        c = c.merge(e_info, on="eidx").merge(s_info, on="sidx")
        ok = c["rclass"].isna() | c["s_rclass"].isna() | (c["rclass"] == c["s_rclass"])
        if allowed:
            al = c["edition_id"].map(allowed)
            ok &= al.isna() | (al == c["tourney_id"])
        return c[ok]

    # Sackmann rows exploded per player (for pass B)
    s_long = pd.concat([s[["sidx", "td", "score_w"]].assign(sid=s["winner_id"], won=True),
                        s[["sidx", "td", "score_w"]].assign(sid=s["loser_id"], won=False)])
    sk = s.assign(lo=s[["winner_id", "loser_id"]].min(axis=1), hi=s[["winner_id", "loser_id"]].max(axis=1))

    def run_passes(link, allowed, label):
        for it in range(1, 6):
            used_e, used_s = set(link["eidx"]), set(link["sidx"])
            e["s1"], e["s2"] = e["p1_id"].map(idmap), e["p2_id"].map(idmap)
            # pass A: both ids known
            a = e[e["s1"].notna() & e["s2"].notna() & ~e["eidx"].isin(used_e)]
            a = a.assign(lo=a[["s1", "s2"]].min(axis=1).astype("int64"), hi=a[["s1", "s2"]].max(axis=1).astype("int64"))
            ca = a[["eidx", "match_date", "lo", "hi"]].merge(sk[["sidx", "td", "lo", "hi"]], on=["lo", "hi"])
            ca["off"] = (ca["match_date"] - ca["td"]).dt.days
            ca = compatible(ca[ca["off"].between(WIN_LO, WIN_HI)], allowed)
            ca = pick(ca, used_e, used_s).assign(how="both players")
            link = pd.concat([link, ca[["eidx", "sidx", "how"]]])
            used_e, used_s = set(link["eidx"]), set(link["sidx"])
            # pass B: one id known + identical score, the known player on the same (winning/losing) side
            b = e[~e["eidx"].isin(used_e) & e["score_w"].notna() & (e["s1"].notna() | e["s2"].notna())]
            parts = []
            for side, sid_col in (("p1", "s1"), ("p2", "s2")):
                x = b[b[sid_col].notna()]
                parts.append(x[["eidx", "match_date", "score_w"]].assign(
                    sid=x[sid_col].astype("int64"), won=(x["w_espn"] == x[f"{side}_id"]).to_numpy()))
            cb = pd.concat(parts).merge(s_long, on=["sid", "won", "score_w"])
            cb["off"] = (cb["match_date"] - cb["td"]).dt.days
            cb = compatible(cb[cb["off"].between(WIN_LO, WIN_HI)], allowed)
            # need a unique candidate per ESPN row (a common score like 6-4 6-4 could fit two matches)
            cb = cb[cb.groupby("eidx")["sidx"].transform("nunique") == 1]
            cb = pick(cb, used_e, used_s).assign(how="one player + score")
            link = pd.concat([link, cb[["eidx", "sidx", "how"]]])
            # learn ids from all links (majority vote, >=80% agreement)
            L = link.merge(e[["eidx", "p1_id", "p2_id", "w_espn"]], on="eidx").merge(
                s[["sidx", "winner_id", "loser_id"]], on="sidx")
            L["espn_loser"] = np.where(L["w_espn"] == L["p1_id"], L["p2_id"], L["p1_id"])
            votes = pd.concat([L[["w_espn", "winner_id"]].set_axis(["pid", "sid"], axis=1),
                               L[["espn_loser", "loser_id"]].set_axis(["pid", "sid"], axis=1)])
            vc = votes.value_counts().reset_index(name="n")
            vc["share"] = vc["n"] / vc.groupby("pid")["n"].transform("sum")
            top = vc.sort_values("n", ascending=False).drop_duplicates("pid")
            learned = top[top["share"] >= 0.8].set_index("pid")["sid"].astype("int64").to_dict()
            new = {k: v for k, v in learned.items() if idmap.get(k) != v}
            idmap.update(learned)
            print(f"  {label} round {it}: +{len(ca)} by both players, +{len(cb)} by one player+score; "
                  f"linked {len(link)}; ids learned/changed {len(new)}")
            if len(ca) + len(cb) == 0 and not new:
                break
        return link

    link = run_passes(pd.DataFrame(columns=["eidx", "sidx", "how"]), None, "stage 1")
    # each ESPN edition should map to ONE Sackmann tournament; drop links that disagree with the majority
    # (e.g. the same two players met at back-to-back events) and re-link inside the right tournament
    lt = link.merge(e_info, on="eidx").merge(s_info, on="sidx")
    cnt = lt.groupby(["edition_id", "tourney_id"]).size().rename("n").reset_index()
    cnt["share"] = cnt["n"] / cnt.groupby("edition_id")["n"].transform("sum")
    top = cnt.sort_values("n", ascending=False).drop_duplicates("edition_id")
    allowed = top[(top["n"] >= 3) & (top["share"] >= 0.6)].set_index("edition_id")["tourney_id"].to_dict()
    al = lt["edition_id"].map(allowed)
    bad = al.notna() & (al != lt["tourney_id"])
    # an edition with too few links to vote on: keep only links to a single tournament level that fits
    print(f"  consistency: {len(allowed)} editions pinned to one Sackmann tournament; dropping {int(bad.sum())} stray links")
    link = lt.loc[~bad, ["eidx", "sidx", "how"]]
    link = run_passes(link, allowed, "stage 2")
    e = e.drop(columns=["s1", "s2"])

    # ---------- pull Sackmann fields ----------
    e = e.merge(link, on="eidx", how="left")
    hit = e["sidx"].notna()
    sr = s.reindex(e["sidx"].astype("float")).reset_index(drop=True)
    e["sack_link"] = e["how"].astype("string")
    p1_sid = e["p1_id"].map(idmap)
    # which Sackmann side is p1? by id; fall back to winner agreement
    p1_is_w = np.where(p1_sid.notna(), p1_sid == sr["winner_id"],
                       np.where(e["p2_id"].map(idmap).notna(), e["p2_id"].map(idmap) == sr["loser_id"], w_is_p1))
    p1_is_w = pd.Series(p1_is_w, index=e.index).astype(bool)
    e["result_conflict"] = hit & e["p1_winner"].notna() & (p1_is_w != e["p1_winner"].fillna(False).astype(bool))
    e["tourney_level"] = sr["tourney_level"].astype("string")
    e["sack_tourney"] = sr["tourney_name"].astype("string")
    e["draw_size"] = pd.to_numeric(sr["draw_size"], errors="coerce").astype("Int16")
    e["best_of"] = pd.to_numeric(sr["best_of"], errors="coerce").astype("Int8")
    e["minutes"] = pd.to_numeric(sr["minutes"], errors="coerce").astype("Int16")
    for side, won in (("p1", p1_is_w), ("p2", ~p1_is_w)):
        pick_ = lambda w, l: pd.Series(np.where(won, sr[w], sr[l]), index=e.index).where(hit)
        e[f"{side}_sack_id"] = pd.array(pick_("winner_id", "loser_id"), dtype="Int64")
        e[f"{side}_entry"] = pick_("winner_entry", "loser_entry").astype("string")
        for st in STATS:
            e[f"{side}_{st}"] = pd.array(pd.to_numeric(pick_(f"w_{st}", f"l_{st}"), errors="coerce"), dtype="Int16")
        # player id even for unlinked matches
        e[f"{side}_sack_id"] = e[f"{side}_sack_id"].fillna(pd.Series(pd.array(e[f"{side}_id"].map(idmap), dtype="Int64"), index=e.index))

    # ---------- surface ----------
    e["surface"] = sr["surface"].where(hit).astype("string")
    e["surface_source"] = pd.Series(np.where(hit & e["surface"].notna(), "linked match", None), dtype="string")
    ed = e.dropna(subset=["surface"]).groupby("edition_id")["surface"].agg(lambda x: x.mode().iat[0])
    f = e["surface"].isna() & e["edition_id"].isin(ed.index)
    e.loc[f, "surface"] = e.loc[f, "edition_id"].map(ed)
    e.loc[f, "surface_source"] = "same edition"
    # any ESPN event (incl. women's / doubles draws) with a known surface, from the all-draws file
    allm = pd.read_parquet(D / "matches_enriched.parquet", columns=["edition_id", "event_id", "season", "surface", "surface_source"])
    allm = allm[allm["surface_source"].isin(["matched", "same edition"])]
    ed2 = allm.groupby("edition_id")["surface"].agg(lambda x: x.mode().iat[0])
    f = e["surface"].isna() & e["edition_id"].isin(ed2.index)
    e.loc[f, "surface"] = e.loc[f, "edition_id"].map(ed2)
    e.loc[f, "surface_source"] = "same edition (other draws)"
    allm["event_no"] = allm["event_id"].str.split("-").str[0]
    ev = allm.groupby(["event_no", "season"])["surface"].agg(lambda x: x.mode().iat[0]).reset_index()
    e["event_no"] = e["event_id"].str.split("-").str[0]
    need = e["surface"].isna()
    if need.any():
        q = e.loc[need, ["event_no", "season"]].reset_index().merge(ev, on="event_no", suffixes=("", "_e"))
        q["gap"] = (q["season"].astype(int) - q["season_e"].astype(int)).abs()
        q = q.sort_values(["gap", "season_e"], ascending=[True, False]).drop_duplicates("index").set_index("index")
        e.loc[q.index, "surface"] = q["surface"]
        e.loc[q.index, "surface_source"] = "same tournament, other year"
    nm = e["tournament"].str.lower()
    for pat, surf in ((GRASS, "Grass"), (CLAY, "Clay")):
        f = e["surface"].isna() & nm.str.contains(pat, regex=True, na=False)
        e.loc[f, ["surface", "surface_source"]] = [surf, "name rule"]
    e.loc[e["surface"].isna(), "surface_source"] = "unknown"

    # ---------- pre-match ranking ----------
    rk = pd.concat([pd.read_csv(f) for f in glob.glob(str(S / "atp_rankings_*.csv"))]).drop_duplicates(["ranking_date", "player"])
    rk = rk[rk["ranking_date"] >= 20060101]
    rk["rdate"] = pd.to_datetime(rk["ranking_date"].astype(str), format="%Y%m%d")
    sack_last = rk["rdate"].max()
    # ESPN weekly lists (top 100/150) - dates are published dates; align to Sackmann's Monday lists
    core = json.loads((D / "espn_core_atp.json").read_text())  # built by pack_espn_cache.py
    rows = []
    for d in core["rankings"].values():
        if not d or not d.get("ranks"):
            continue
        dt = pd.Timestamp(d.get("date") or d.get("lastUpdated")).tz_localize(None).normalize()
        for r in d["ranks"]:
            mm = re.search(r"athletes/(\d+)", (r.get("athlete") or {}).get("$ref", ""))
            if mm:
                rows.append((dt, mm.group(1), r.get("current"), r.get("points")))
    er = pd.DataFrame(rows, columns=["edate", "pid", "rank", "points"]).drop_duplicates(["edate", "pid"])
    er["sid"] = er["pid"].map(idmap)
    # check ESPN vs Sackmann rank for several date alignments, keep the best
    rk_idx = rk.set_index(["rdate", "player"])["rank"]
    best = None
    for shift in range(-10, 11):
        x = er.dropna(subset=["sid"]).assign(rdate=lambda d: d["edate"] + pd.Timedelta(days=shift))
        x = x[x["rdate"] <= sack_last]
        got = rk_idx.reindex(list(zip(x["rdate"], x["sid"].astype("int64")))).to_numpy()
        ok = ~np.isnan(got)
        if ok.sum() > 1000:
            agree = (got[ok] == x["rank"].to_numpy()[ok]).mean()
            if best is None or agree > best[1]:
                best = (shift, agree, int(ok.sum()))
    print(f"ESPN vs Sackmann ranking lists: best alignment ESPN date {best[0]:+d} days -> "
          f"{best[1]:.1%} identical ranks over {best[2]} player-weeks")
    er["rdate"] = er["edate"] + pd.Timedelta(days=best[0])

    for side in ("p1", "p2"):
        left = e[["eidx", "match_date", f"{side}_sack_id", f"{side}_id"]].copy()
        # Sackmann ranks (by Sackmann id)
        l1 = left.dropna(subset=[f"{side}_sack_id"]).astype({f"{side}_sack_id": "int64"}).sort_values("match_date")
        j = pd.merge_asof(l1, rk[["rdate", "player", "rank", "points"]].sort_values("rdate"), left_on="match_date",
                          right_on="rdate", left_by=f"{side}_sack_id", right_by="player", direction="backward",
                          tolerance=pd.Timedelta(days=60), allow_exact_matches=True).set_index("eidx")
        # list must be published on/before the match day; beyond the last Sackmann list we don't know
        j.loc[j["match_date"] > sack_last + pd.Timedelta(days=13), ["rank", "points", "rdate"]] = np.nan
        e[f"{side}_rank"] = e["eidx"].map(j["rank"]).astype("Int16")
        e[f"{side}_rank_points"] = e["eidx"].map(j["points"]).astype("Int32")
        e[f"{side}_rank_date"] = e["eidx"].map(j["rdate"])
        e[f"{side}_rank_source"] = pd.Series(np.where(e[f"{side}_rank"].notna(), "sackmann", None), dtype="string")
        # ESPN ranks where still blank (by ESPN id; top 100/150 only)
        l2 = left[e[f"{side}_rank"].isna()].astype({f"{side}_id": object}).dropna(subset=[f"{side}_id"]).sort_values("match_date")
        er2 = er[["rdate", "pid", "rank", "points"]].astype({"pid": object}).sort_values("rdate")
        j2 = pd.merge_asof(l2, er2, left_on="match_date", right_on="rdate", left_by=f"{side}_id", right_by="pid",
                           direction="backward", tolerance=pd.Timedelta(days=14)).set_index("eidx").dropna(subset=["rank"])
        f = e["eidx"].isin(j2.index)
        e.loc[f, f"{side}_rank"] = e.loc[f, "eidx"].map(j2["rank"]).astype("int64")
        e.loc[f, f"{side}_rank_points"] = e.loc[f, "eidx"].map(j2["points"]).round().astype("int64")
        e.loc[f, f"{side}_rank_date"] = e.loc[f, "eidx"].map(j2["rdate"])
        e.loc[f, f"{side}_rank_source"] = "espn"

    # ---------- bio: Sackmann player file, then ESPN player card ----------
    bio = pl.drop_duplicates("player_id").set_index("player_id")
    for side in ("p1", "p2"):
        b = bio.reindex(e[f"{side}_sack_id"].astype("float")).reset_index(drop=True)
        hand = b["hand"].where(b["hand"].isin(["R", "L"]))
        height = pd.to_numeric(b["height"], errors="coerce")
        dob = pd.to_datetime(b["dob"].astype("Int64").astype("string"), format="%Y%m%d", errors="coerce")
        card = {}
        for pid in e[f"{side}_id"].dropna().unique():
            a = core["athletes"].get(pid)
            if a:
                card[pid] = ((a.get("hand") or {}).get("abbreviation"), a.get("height"), a.get("dateOfBirth"))
        c = e[f"{side}_id"].map(card)
        c_hand = c.map(lambda t: t[0] if isinstance(t, tuple) and t[0] in ("R", "L") else None)
        c_h = c.map(lambda t: round(t[1] * 2.54) if isinstance(t, tuple) and t[1] else None)
        c_dob = pd.to_datetime(c.map(lambda t: t[2][:10] if isinstance(t, tuple) and t[2] else None), errors="coerce")
        e[f"{side}_hand"] = hand.fillna(c_hand).astype("string")
        e[f"{side}_height_cm"] = pd.array(height.fillna(pd.to_numeric(c_h)), dtype="Int16")
        e[f"{side}_age"] = ((e["match_date"] - dob.fillna(c_dob)).dt.days / 365.25).round(2)

    # ---------- finish ----------
    e = e.sort_values("match_order").reset_index(drop=True)
    drop = ["eidx", "sidx", "how", "w_espn", "score_w", "event_no", "tour"]
    e = e.drop(columns=[c for c in drop if c in e.columns])

    print("\n== Checks")
    print(f"  rows {len(e)}, match_id unique: {e['match_id'].is_unique}, sorted: {e['match_order'].is_monotonic_increasing}")
    L = e[e["sack_link"].notna()]
    print(f"  links: {L['sack_link'].value_counts().to_dict()}")
    # does the ESPN score agree with the linked Sackmann score?
    agree = (e.loc[hit.values, "result_conflict"] == False).mean()  # noqa: E712
    print(f"  ESPN winner == Sackmann winner on linked matches: {agree:.2%} (conflicts {int(e['result_conflict'].sum())})")
    sid_per_pid = pd.Series(idmap).reset_index().groupby(0)["index"].nunique()
    print(f"  Sackmann ids reached from >1 ESPN id: {int((sid_per_pid > 1).sum())} (ESPN duplicate player records)")

    c = e[e["completed"]]
    cols = {"linked": c["sack_link"].notna(), "surface": c["surface"].notna(), "both ranks": c["p1_rank"].notna() & c["p2_rank"].notna(),
            "stats": c["p1_svpt"].notna(), "hand": c["p1_hand"].notna() & c["p2_hand"].notna(),
            "height": c["p1_height_cm"].notna() & c["p2_height_cm"].notna(), "age": c["p1_age"].notna() & c["p2_age"].notna()}
    rep = pd.DataFrame(cols).groupby(c["season"]).mean()
    rep.insert(0, "matches", c.groupby("season").size())
    print("\nFilled share, completed ATP men's singles:")
    print(rep.to_string(float_format=lambda v: f"{v:.1%}"))
    print("\nSurface source:", e["surface_source"].value_counts().to_dict())
    e.to_parquet(D / "atp_mens_singles.parquet", index=False)
    e.to_csv(D / "atp_mens_singles.csv", index=False)
    print(f"\nWrote {len(e)} rows x {e.shape[1]} cols -> atp_mens_singles.parquet / .csv")


if __name__ == "__main__":
    main()
