#!/usr/bin/env python3
"""Fill what ESPN lacks - surface, pre-match rankings, match stats, player bio - from Jeff Sackmann's
tennis_atp / tennis_wta data (CC BY-NC-SA 4.0, non-commercial), mirrored at
https://huggingface.co/datasets/Aneeshers/tennis-sackmann-archive and downloaded to external/sackmann/.

Input : espn_data/matches_final.parquet
Output: espn_data/matches_enriched.parquet (+ .csv)
"""
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
D, S = ROOT / "espn_data", ROOT / "external" / "sackmann"
STATS = ["ace", "df", "svpt", "1stIn", "1stWon", "2ndWon", "SvGms", "bpSaved", "bpFaced"]
# last-resort surface rules for tournaments never matched in any year
NAME_RULES = [(r"wimbledon|queen|halle|eastbourne|'s-hertogenbosch|hertogenbosch|libema|rosmalen|mallorca|"
               r"nottingham|birmingham|bad homburg|berlin|newport|hall of fame|grass", "Grass"),
              (r"roland garros|french open|monte|madrid|rome|internazionali|italia|barcelona|hamburg|kitzb|gstaad|"
               r"umag|bastad|nordea|swedish|estoril|portugal|munich|bmw|geneva|lyon|marrakech|hassan|casablanca|"
               r"rabat|lalla|buenos aires|argentina|rio|brasil|sao paulo|santiago|chile|bogota|colsanitas|"
               r"charleston|volvo car|strasbourg|prague|palermo|bucharest|budapest|bol |clay|nurnberg|"
               r"istanbul|stuttgart.*porsche|porsche|parma|iasi|cluj|houston|u.s. men's clay", "Clay")]
SURF_FIX = {"Carpet": "Carpet"}


def norm_name(s):
    if pd.isna(s):
        return None
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    toks = re.sub(r"[^a-z ]", " ", s.replace("-", " ")).split()
    return " ".join(sorted(toks)) if toks else None


def load(kind, tour, years=None):
    if kind == "matches":
        extra = "qual_chall" if tour == "atp" else "qual_itf"  # qualifying, Challengers / WTA 125 + ITF
        fs = [S / tour / f"{tour}_matches_{y}.csv" for y in years] + \
             [S / tour / f"{tour}_matches_{extra}_{y}.csv" for y in years]
    elif kind == "rankings":
        fs = sorted((S / tour).glob(f"{tour}_rankings_*.csv"))
    else:
        fs = [S / tour / f"{tour}_players.csv"]
    out = []
    for f in fs:
        if f.exists():
            df = pd.read_csv(f, low_memory=False)
            df["tour"] = tour
            out.append(df)
    return pd.concat(out, ignore_index=True)


def main():
    m = pd.read_parquet(D / "matches_final.parquet")
    years = range(int(m["season"].min()), int(m["season"].max()) + 1)
    sm = pd.concat([load("matches", t, years) for t in ("atp", "wta")], ignore_index=True)
    rk = pd.concat([load("rankings", t) for t in ("atp", "wta")], ignore_index=True)
    pl = pd.concat([load("players", t) for t in ("atp", "wta")], ignore_index=True)
    rk = rk.drop_duplicates(["tour", "ranking_date", "player"])
    print(f"Sackmann: {len(sm)} matches, {len(rk)} ranking rows "
          f"({rk.ranking_date.min()}-{rk.ranking_date.max()}), {len(pl)} players")

    # ---------- 1. match ESPN singles to Sackmann matches ----------
    sm["tdate"] = pd.to_datetime(sm["tourney_date"].astype(str), format="%Y%m%d")
    sm["wk"], sm["lk"] = sm["winner_name"].map(norm_name), sm["loser_name"].map(norm_name)
    sm["pair"] = [frozenset((a, b)) for a, b in zip(sm["wk"], sm["lk"])]
    sm["sidx"] = np.arange(len(sm))
    # ESPN puts slams in both feeds and some events under the other tour; match on gender via draw instead
    m["gender"] = np.where(m["draw"].str.contains("Women|Girls", na=False), "wta",
                           np.where(m["draw"].str.contains("Men|Boys", na=False), "atp", None))
    m["k1"], m["k2"] = m["p1_name"].map(norm_name), m["p2_name"].map(norm_name)
    single = ~m["is_doubles"].fillna(False) & m["gender"].notna() & ~m["draw"].str.contains("Boys|Girls", na=False)
    es = m.loc[single, ["match_order", "gender", "match_date", "k1", "k2"]].copy()
    es["pair"] = [frozenset((a, b)) for a, b in zip(es["k1"], es["k2"])]
    cand = es.merge(sm[["sidx", "tour", "pair", "tdate"]], left_on=["gender", "pair"], right_on=["tour", "pair"])
    off = (cand["match_date"] - cand["tdate"]).dt.days
    cand = cand[(off >= -10) & (off <= 21)].assign(dist=(off - 4).abs())  # tourney_date = Monday of main draw
    cand = cand.sort_values("dist").drop_duplicates("match_order").drop_duplicates("sidx")
    link = cand.set_index("match_order")["sidx"]
    m["sack_idx"] = m["match_order"].map(link).astype("Int64")
    hit = m["sack_idx"].notna()
    print(f"Matched {hit.sum()} of {single.sum()} ESPN singles matches ({hit.sum() / single.sum():.1%}); "
          f"Sackmann rows used {link.nunique()} of {len(sm)}")

    s = sm.set_index("sidx")
    sr = s.reindex(m["sack_idx"].astype("float").values)  # aligned to m (NaN where unmatched)
    sr.index = m.index
    p1_won_s = (sr["wk"] == m["k1"])
    m["result_conflict"] = hit & (p1_won_s != m["p1_winner"].fillna(p1_won_s)).fillna(False)

    # ---------- 2. per-match info + stats ----------
    m["tourney_level"] = sr["tourney_level"].astype("string")
    m["best_of"] = pd.to_numeric(sr["best_of"]).astype("Int8")
    m["minutes"] = pd.to_numeric(sr["minutes"]).astype("Int16")
    for side, won in (("p1", p1_won_s), ("p2", ~p1_won_s)):
        for st in STATS:
            v = np.where(won, sr[f"w_{st}"], sr[f"l_{st}"])
            m[f"{side}_{st}"] = pd.array(pd.to_numeric(pd.Series(v, index=m.index), errors="coerce").where(hit),
                                         dtype="Int16")
        m[f"{side}_sack_id"] = pd.array(pd.Series(np.where(won, sr["winner_id"], sr["loser_id"]),
                                                  index=m.index).where(hit), dtype="Int64")
        m[f"{side}_entry"] = pd.Series(np.where(won, sr["winner_entry"], sr["loser_entry"]),
                                       index=m.index).where(hit).astype("string")

    # ---------- 3. surface ----------
    m["surface"] = sr["surface"].where(hit).astype("string")
    m["surface_source"] = pd.Series(np.where(m["surface"].notna(), "matched", None), index=m.index, dtype="string")
    ed = m.dropna(subset=["surface"]).groupby("edition_id")["surface"].agg(lambda x: x.mode().iat[0])
    fill = m["surface"].isna() & m["edition_id"].isin(ed.index)
    m.loc[fill, "surface"] = m.loc[fill, "edition_id"].map(ed)
    m.loc[fill, "surface_source"] = "same edition"
    # same tournament (ESPN event number is stable across years), nearest season
    m["event_no"] = m["event_id"].str.split("-").str[0]
    ev = (m[m["surface_source"].isin(["matched", "same edition"])]
          .groupby(["event_no", "season"])["surface"].agg(lambda x: x.mode().iat[0]).reset_index())
    need = m["surface"].isna()
    if need.any():
        q = m.loc[need, ["event_no", "season"]].reset_index().merge(ev, on="event_no", suffixes=("", "_e"))
        q["gap"] = (q["season"].astype(int) - q["season_e"].astype(int)).abs()
        q = q.sort_values(["gap", "season_e"], ascending=[True, False]).drop_duplicates("index").set_index("index")
        m.loc[q.index, "surface"] = q["surface"]
        m.loc[q.index, "surface_source"] = "same tournament, season " + q["season_e"].astype(str)
    # name rules for the rest
    need = m["surface"].isna()
    nm = m["tournament"].str.lower()
    for pat, surf in NAME_RULES:
        hitr = need & nm.str.contains(pat, regex=True, na=False)
        m.loc[hitr, ["surface", "surface_source"]] = [surf, "name rule"]
        need &= ~hitr
    m.loc[need, "surface_source"] = "unknown"  # new events with no history: leave surface blank rather than guess
    m["surface"] = m["surface"].astype("string")
    m["surface_source"] = m["surface_source"].astype("string")

    # ---------- 4. player ids for unmatched rows + bio ----------
    pl["key"] = (pl["name_first"].fillna("") + " " + pl["name_last"].fillna("")).map(norm_name)
    uniq = pl.groupby(["tour", "key"])["player_id"].transform("nunique") == 1  # skip ambiguous names
    name2id = pl[uniq].drop_duplicates(["tour", "key"]).set_index(["tour", "key"])["player_id"]
    # ESPN id -> Sackmann id learned from matched matches (most frequent)
    learned = {}
    for side in ("p1", "p2"):
        x = m.loc[m[f"{side}_sack_id"].notna(), [f"{side}_id", f"{side}_sack_id"]]
        learned.update(x.groupby(f"{side}_id")[f"{side}_sack_id"].agg(lambda v: v.mode().iat[0]).to_dict())
    bio = pl.drop_duplicates(["tour", "player_id"]).set_index(["tour", "player_id"])
    for side in ("p1", "p2"):
        sid = m[f"{side}_sack_id"].astype("float")
        sid = sid.fillna(m[f"{side}_id"].map(learned).astype("float"))
        byname = pd.Series([name2id.get((g, k), np.nan) for g, k in zip(m["gender"], m[f"k{side[1]}"])], index=m.index)
        sid = sid.fillna(byname).where(~m["is_doubles"].fillna(False) & m["gender"].notna())
        m[f"{side}_sack_id"] = pd.array(sid, dtype="Int64")
        b = bio.reindex(list(zip(m["gender"], sid)))
        b.index = m.index
        m[f"{side}_hand"] = b["hand"].astype("string")
        m[f"{side}_height_cm"] = pd.to_numeric(b["height"], errors="coerce").astype("Int16")
        dob = pd.to_datetime(b["dob"].astype("Int64").astype("string"), format="%Y%m%d", errors="coerce")
        m[f"{side}_age"] = ((m["match_date"] - dob).dt.days / 365.25).round(2)

    # ---------- 5. pre-match ranking (latest list published on/before match day) ----------
    rk["rdate"] = pd.to_datetime(rk["ranking_date"].astype(str), format="%Y%m%d")
    rk = rk.sort_values("rdate")
    last_rank_date = rk.groupby("tour")["rdate"].max()
    m = m.sort_values("match_date")
    for side in ("p1", "p2"):
        left = m[["match_order", "match_date", "gender", f"{side}_sack_id"]].dropna().rename(
            columns={f"{side}_sack_id": "player", "gender": "tour"})
        left["player"] = left["player"].astype("int64")
        right = rk[["tour", "player", "rdate", "rank", "points"]].copy()
        right["player"] = right["player"].astype("int64")
        j = pd.merge_asof(left.sort_values("match_date"), right, left_on="match_date", right_on="rdate",
                          by=["tour", "player"], direction="backward", tolerance=pd.Timedelta(days=60))
        # a list older than the last published list just means "unranked by then" - keep; but beyond
        # the end of the ranking files we don't know, so blank those out
        stale = j["match_date"] > j["tour"].map(last_rank_date) + pd.Timedelta(days=13)
        j.loc[stale, ["rank", "points", "rdate"]] = np.nan
        j = j.set_index("match_order")
        m[f"{side}_rank"] = m["match_order"].map(j["rank"]).astype("Int16")
        m[f"{side}_rank_points"] = m["match_order"].map(j["points"]).astype("Int32")
        m[f"{side}_rank_date"] = m["match_order"].map(j["rdate"])
    m = m.sort_values("match_order").reset_index(drop=True)
    m = m.drop(columns=["k1", "k2", "sack_idx", "event_no"])
    m["gender"] = m["gender"].astype("string")

    # ---------- report ----------
    sg = m[~m["is_doubles"].fillna(False) & m["gender"].notna() & m["completed"]]
    print("\nCoverage on completed singles matches (by season):")
    rep = sg.groupby("season").agg(matches=("match_id", "size"),
                                   matched=("tourney_level", lambda x: x.notna().mean()),
                                   rank=("p1_rank", lambda x: x.notna().mean()),
                                   stats=("p1_svpt", lambda x: x.notna().mean()))
    print(rep.to_string(float_format=lambda v: f"{v:.0%}"))
    print("\nSurface source (all rows):", m["surface_source"].str.replace(r", season \d+", "", regex=True)
          .value_counts().to_dict())
    print("Surface:", m["surface"].value_counts().to_dict())
    print("Result conflicts ESPN vs Sackmann:", int(m["result_conflict"].sum()))
    m.to_parquet(D / "matches_enriched.parquet", index=False)
    m.to_csv(D / "matches_enriched.csv", index=False)
    print(f"\nWrote {len(m)} rows x {m.shape[1]} cols -> matches_enriched.parquet / .csv")


if __name__ == "__main__":
    main()
