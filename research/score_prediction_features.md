# Predicting a tennis match: result *and* score

> The winner model was upgraded on 24 Dec 2026. See [match_prediction_upgrade.md](match_prediction_upgrade.md) for
> the current method and results; the "yours" figures below describe the earlier version.

What features and stats you need, how the models in the literature use them, and how this project's
current predictor (`predict_elo.py` + `predict_model.py`) compares.

---

## 1. Two different targets

| Target | What you predict | Standard approach |
|---|---|---|
| **Match result** | P(A beats B) | Elo / rating model, then logistic or GBM on pre-match features |
| **Score** | Set score (2–0, 2–1, 3–1 …), each set's games (6–4, 7–6), total games, tiebreak chance | **Point-based hierarchical Markov model**: P(A wins a point on serve), P(B wins a point on serve) → game → tiebreak → set → match |

The key idea for the score: **the match-win probability alone can't give you the score.** Two matches can
both be 65/35 and still produce very different scores:

- Two big servers (each wins ~70% of service points) → close sets, many 7–6s, high total games.
- Two baseliners (each wins ~58% on serve) → more breaks, more 6–3 / 6–2 sets, fewer tiebreaks.

So for the score you need **two numbers per match**, `p_A` = P(A wins a point on serve) and `p_B` = P(B wins
a point on serve). The *gap* (`p_A − p_B`) decides who wins. The *level* (`(p_A + p_B)/2`) decides how tight
the sets are and how many games are played.

> **Current project:** `predict-core.js` turns the match probability into one per-set probability
> (`setFromMatch`) and treats sets as coin flips. That gets the 2–0 / 2–1 split roughly right, but it can't
> produce game scores, tiebreaks or total games, and it gives the same set-score spread to big servers and
> grinders. Moving to a `p_A`, `p_B` point model is the main upgrade for score prediction.

### How the point model works
1. **Point → game:** P(server holds), worked out exactly from `p` (the deuce formula).
2. **Game → set:** recursion over game scores, with serve alternating, plus a tiebreak at 6–6 (and the
   final-set rules: 10-point tiebreak at 6–6 in all four Slams since 2022).
3. **Set → match:** best of 3 or best of 5.
4. The recursion gives the full distribution: P(6–0)…P(7–6) for each set, P(2–0 / 2–1 / 3–0 / 3–1 / 3–2), the
   total-games distribution, and P(at least one tiebreak). Or simulate 10k–100k matches (Monte Carlo) for the
   same answers.

References: Klaassen & Magnus (points are close enough to i.i.d.); Barnett & Clarke 2005 (combining serve
and return stats for a match-specific `p`); Ingram 2019 (Bayesian point-based model).

### Getting `p_A` for a specific matchup (Barnett–Clarke)
```
p_A = tour_avg_serve_pct + (A_serve_pct − tour_avg_serve_pct) − (B_return_pct − tour_avg_return_pct)
```
Here `A_serve_pct` is the % of service points A wins, and `B_return_pct` is the % of return points B wins.
Use surface-specific, opponent-adjusted, recency-weighted values, shrunk toward the average when there are
few matches (the project already does the shrinking with `SHRINK_PTS = 300`). Then **calibrate**: tune `p_A`
and `p_B` so the point model's match-win probability equals your Elo/logistic probability, keeping the
serve level from the stats. That combines your strongest winner model with the scoring structure.

### Known weakness to correct
Real matches have **fewer games and sets than the i.i.d. model predicts**: favourites close sets out more
efficiently, and break points don't behave like ordinary points (Swinburne research). Fix it empirically:
backtest the predicted total-games and set-score distributions, then add a small "favourite boost" or a
break-point/clutch adjustment fitted on held-out seasons.

---

## 2. The feature list

★ = high value, ☆ = useful, · = marginal. "Have?" shows whether the data is already in this project.

### A. Player strength (most of the signal)
| Feature | Why | Have? |
|---|---|---|
| ★ Overall Elo + **surface Elo** blend | Best single predictor; surface Elo beats rank | ✅ `predict_elo.py` |
| ★ **Betting odds** (closing, no-vig implied probability) | The market already prices in injuries, conditions and news; it's the hardest benchmark to beat and the best extra feature | ❌ **missing** |
| ☆ ATP rank and points (log) | Weaker than Elo, adds a little | ✅ |
| ☆ Rank/Elo trend (change over the last 3–6 months) | Catches rising players and declining veterans | partial (`form_resid`) |

### B. Serve & return (what drives the score)
| Feature | Why | Have? |
|---|---|---|
| ★ Serve points won % (surface-specific, opponent-adjusted) | Main input to `p_A` | raw only (`srv`) |
| ★ Return points won % (same) | Second input to `p_A` | raw only (`ret`) |
| ★ 1st-serve in %, 1st-serve won %, 2nd-serve won % | Splits serve quality, more stable than the total | ✅ in Sackmann (`w_1stIn`, `w_1stWon`, `w_2ndWon`) |
| ★ Ace % and double-fault % | Ace rate predicts holds and tiebreaks | ✅ in Sackmann |
| ☆ Hold % and break % | Game-level, easier to read | derivable (`SvGms`, `bpFaced`, `bpSaved`) |
| ☆ Break points saved / converted (vs expected) | "Clutch"; noisy, so shrink it hard | ✅ `bps` |
| ☆ Tiebreak win % (vs expected from serve stats) | Small edge in the set-score model | derivable from scores |
| · Rally-length, shot-type stats | Style matchups | partial (`external/charting`, limited coverage) |

**Opponent adjustment matters:** 68% of serve points won against top-20 returners is worth more than 68%
against qualifiers. Either regress each match's serve % on the opponent's return strength, or keep a
serve-Elo and a return-Elo per player.

### C. Form & fitness
| Feature | Have? |
|---|---|
| ★ Recent results vs expected (last 10–20) | ✅ `form10`, `form20`, `form_resid` |
| ☆ Days since last match / rest | ✅ `rest` |
| ☆ Workload: matches in the last 7 days, sets in the last 14 days | ✅ `m7`, `sets14` |
| ☆ **Minutes played** in recent days (better than sets) | ❌ but `minutes` is in Sackmann |
| ☆ Long match in the previous round (≥ 3 h / five sets) | ❌ derivable |
| ☆ Recent retirement/walkover (injury flag) | ❌ derivable from `score` ("RET", "W/O") |
| ☆ Time-zone / continent change since last event | ❌ |

### D. Match context
| Feature | Have? |
|---|---|
| ★ Surface | ✅ |
| ★ Best of 3 vs best of 5 (the stronger player wins best-of-5 more often) | ✅ `elo_x_bo5` |
| ☆ **Court speed** of that tournament (ace-based rating, Tennis Abstract; or the official CPI) | ❌ |
| ☆ Indoor vs outdoor | ❌ |
| ☆ Altitude (Madrid, Bogotá, Gstaad play fast) | ❌ |
| ☆ Tournament level and round | partial |
| ☆ Home crowd (player country = tournament country) | ❌ easy to add |
| · Weather (heat, wind, humidity) for outdoor matches | ❌ |
| · Ball brand | ❌ |

Court speed interacts with serve: on fast courts, multiply the serve edge (`srv × court_speed`). This
mostly changes **tiebreak and total-games** predictions, not the winner.

### E. Player profile & matchup
| Feature | Have? |
|---|---|
| ☆ Age (and age²), experience (career matches, matches on this surface) | ✅ |
| ☆ Height (ace rate), handedness (lefty vs righty) | ✅ |
| ☆ Head-to-head (shrunk; small effect once Elo is in) | ✅ `h2h` |
| · Style matchup (big server vs good returner, lefty vs one-handed backhand) | ❌ needs charting data |

---

## 3. Where the data comes from

| Source | Gives you | In project? |
|---|---|---|
| Jeff Sackmann ATP/WTA CSVs | Results, scores, serve stats, minutes, rank, age, height, hand | ✅ `external/sackmann` |
| Sackmann Slam point-by-point (2011–2024) | Point sequences, for testing i.i.d. / clutch / momentum | ❌ not downloaded (an earlier version of this table wrongly said it was) |
| Match Charting Project | Shot types, rally length | ✅ `external/charting` |
| **tennis-data.co.uk** | **Bookmaker odds (Pinnacle, Bet365, avg/max)** for ATP and WTA main-tour matches since 2001 | ❌ add this |
| Tennis Abstract surface-speed ratings | Ace-based court-speed rating per tournament per year | ❌ |
| ESPN / API-Tennis | Live scores and points | ✅ (dashboard) |

---

## 4. What accuracy to expect

| Model | Typical winner accuracy |
|---|---|
| Higher rank wins | ~63% (yours: 63.2%) |
| Surface Elo | ~65–67% (yours: 65.2%) |
| Elo + features (logistic/GBM) | ~66–68% (yours: 66.2%, log-loss 0.605) |
| Bayesian point-based model (Ingram, ATP 2014) | ~68.8% |
| Closing betting odds | ~69–72% on main-tour matches |

Be careful with papers claiming 80%+ accuracy: they almost always leak information by using **the match's
own** serve stats as inputs. Every feature must be computed **before** the match, which your walk-forward
pipeline already does correctly. Judge models by **log-loss / Brier** and calibration, not only accuracy.

For **score** predictions, use these metrics:
- Set-score distribution: log-loss over {2–0, 2–1, 1–2, 0–2} (and the 5 outcomes for best of 5).
- Total games: mean absolute error, and calibration of over/under lines (e.g. P(> 22.5 games)).
- Tiebreaks: Brier score on "at least one tiebreak."

---

## 5. Suggested next steps for this project (in order of payoff)

1. **Add the point-based score model.** Build `p_A` and `p_B` with Barnett–Clarke from opponent-adjusted,
   surface-specific serve and return %. Calibrate them to the logistic win probability. Run the
   point → game → tiebreak → set → match recursion and output set-score, game-score, total-games and
   tiebreak distributions. Replace `setScores()` in `predict-core.js`.
2. **Backtest scores** on 2024–26 with the metrics above, then fit the "fewer games than i.i.d." correction.
3. **Add closing odds** from tennis-data.co.uk, both as a benchmark and as a feature.
4. **Add cheap features:** minutes played, previous-match length, retirement flag, home country, indoor
   flag, court-speed rating.
5. **Optional, later:** live in-play updating. Update `p_A` and `p_B` during the match from the live points
   (beta-binomial, as in Gollub / Kovalchik & Reid), using your existing live point feed.

---

## Sources
- Klaassen & Magnus / Barnett & Clarke / Gollub summarised in: [Harvard DASH thesis](https://dash.harvard.edu/server/api/core/bitstreams/dc501d43-9be0-4c8a-8066-480bd5ff5be5/content), [Harvard DASH thesis 2](https://dash.harvard.edu/server/api/core/bitstreams/f57707be-416f-4021-8e0a-ed203b004cb8/content)
- Ingram, [A point-based Bayesian hierarchical model to predict the outcome of tennis matches](https://martiningram.github.io/papers/bayes_point_based.pdf)
- [Hierarchical Markov models for winner, exact score and totals (AMCS 2021)](https://reference-global.com/pdf/10.34768/amcs-2021-0036)
- [Imperial College: in-play tennis forecasting with Markov models](https://www.doc.ic.ac.uk/~wjk/publications/DumitrescuHuangKnottenbeltSpaniasWozniak.pdf), [Madurska set-by-set thesis](https://www.doc.ic.ac.uk/teaching/distinguished-projects/2012/a.madurska%20.pdf)
- [Swinburne: fewer games/sets than the i.i.d. model predicts](https://researchbank.swinburne.edu.au/file/e2452bdc-effc-46f3-af0e-db259274cf98/1/PDF%20(11%20p).pdf)
- [Odds vs rankings vs Elo vs surface Elo](https://core.ac.uk/download/372707696.pdf)
- [TU Dortmund thesis: classical vs ML tennis models](https://eldorado.tu-dortmund.de/bitstreams/275d201f-a185-4176-96c7-ac2e74b2fdbe/download)
- [Random forest / serve strength (arXiv 1910.03203)](https://arxiv.org/pdf/1910.03203)
- [Systematic review of ML in sports betting](https://arxiv.org/pdf/2410.21484)
- [Tennis Abstract: surface speed ratings](https://www.tennisabstract.com/cgi-bin/surface-speed.cgi?year=2025), [method](https://www.tennisabstract.com/blog/2019/11/27/the-speed-of-every-surface-2019-edition)
