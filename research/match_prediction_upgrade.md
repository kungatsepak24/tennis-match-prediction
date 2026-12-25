# Making the match predictor better (24 Dec 2026)

What the predictor did before, what the research says works, what was tested on this project's own data,
and what is still worth doing.

## Result

Test seasons 2024-2026, 11,838 matches the model never trained on. Log-loss and Brier score how good the
percentages are (lower is better); accuracy is how often the favourite won.

| Model | Accuracy | Log-loss | Brier |
|---|---|---|---|
| Higher rank wins | 63.5% | - | - |
| Elo only | 65.1% | 0.6160 | 0.2141 |
| Previous model (24 features) | 66.3% | 0.6050 | 0.2097 |
| **Current model (21 features)** | **66.8%** | **0.6004** | **0.2076** |

All rows use the filled 2026 data (next section).

- Log-loss gain 0.0046, 95% interval 0.0027 to 0.0065 (resampling whole weeks): a real improvement.
- Accuracy gain 0.5 points, 95% interval 0.05 to 1.0: probably real, but small.
- Grand Slam main draws (1,514 matches): log-loss 0.5291 -> 0.5198, accuracy 72.6% -> 73.7%.
- The percentages are honest: favourites given 70-80% (75% on average) won 75%.

The test seasons have been scored several times: with 23 features, with the final 21, and again while the 2026 data was
being filled. Features and settings were not changed because of a test score, but the data repairs were found partly by
looking at late-2026 results, so treat the late-2026 numbers as a little optimistic.

## Filling the 2026 gap (TennisMyLife files, 24 Dec 2026)

The Sackmann files stop in early June 2026. `predict_tml.py` fills what was missing, without overwriting anything:

| After 7 June 2026 | Before | After |
|---|---|---|
| Tour matches without serve stats | 99.9% | 2.8% |
| Player 1 rank missing | 21% | 0.5% |
| Tournament level / best-of | missing | filled (Slams had counted as ordinary best-of-3 events) |
| Challenger matches | none | about 4,700 added (main draws only, no Challenger qualifying) |

| 1,893 matches after 7 June 2026 | Accuracy | Log-loss |
|---|---|---|
| Current model, with the gap | 64.9% | 0.6184 |
| **Current model, gap filled** | **66.0%** | **0.6131** |
| Previous model, gap filled | 65.6% | 0.6155 |

The log-loss gain of 0.0053 is about what the simulation below predicted (0.006), but on this few matches it is not proven
(95% interval -0.0017 to 0.0125). Matches before 8 June are unchanged (0.5979).

Players were matched by name, then by birth date plus a shared name; the birth-date matches were checked by hand and
three wrong ones blocked. Where both sources cover the same match, scores agree in 98% of cases.
Two bugs were fixed on the way: the last Wimbledon qualifying round is best of 5, and rest days could go negative.

## How it worked before

Surface Elo (who beat whom) plus 23 other factors in a logistic model. Weak points:
1. Serve and return percentages were raw: 68% against a top returner counted the same as 68% against a qualifier.
2. Elo learned only from the result and the games margin, and treated surfaces separately.
3. No idea of uncertainty: a player with 5 matches was trusted like one with 500.
4. A match from 2009 counted as much in training as one from last season.

## What the research says

| Finding | Source | Used here |
|---|---|---|
| Ratings that use margin of victory and linked surfaces beat plain Elo: 65.8% vs 63.7%, log-loss 0.615 vs 0.632 (ATP 2018-19) | Extended Elo, JQAS 2021 (figures from the abstract) | yes |
| Surfaces are 72-81% correlated, so a clay result should move the hard rating too; tracking time and uncertainty beats Elo on log-loss (0.631 vs 0.638, ATP 2018) | Ingram 2019 | yes |
| Weighted Elo (share of games won) is the best simple rating: 66.4% vs Elo 65.8% | Angelini et al. 2022, as re-tested by Clegg & Cartlidge 2025 | yes, via points won |
| A graph neural network did not beat Elo overall (65.7% vs 65.8%) | Clegg & Cartlidge 2025 | not worth it |
| Players win about 5.5 points less often in the match after retiring hurt | umbertolonardo (unreviewed project) | tested, no gain here |
| Pinnacle's odds are still clearly best: 69.0% and Brier 0.196 (men and women); log-loss 0.5889 (ATP 2022-25) | Clegg & Cartlidge 2025; umbertolonardo | not yet, see below |

**How close is this to the best?** On main-draw matches 2022-2025 (trained only to 2021) this model scores 0.5935;
the previous one scored 0.5987. A comparable open project reports 0.5959, and Pinnacle 0.5889, on 10,375 matches
from the same years. The match lists are not identical, so treat this as a rough guide.

## What changed

- **Serve/return ratings** (`predict_rating.py`): each player has a serve and a return strength on each surface,
  updated after every match by a Kalman filter. Adjusted for the opponent, linked across surfaces, and carrying an
  uncertainty that grows with time away. Used alone it scored 0.5802 on 2011-2021 against 0.5859 for Elo. This is
  most of the improvement.
- **Uncertainty** pulls predictions toward 50/50 when a player is little known.
- **Fast version of the same rating** for current form.
- **Home crowd** (host country, inferred from who gets wildcards) and **court speed** (how far serving beats
  expectation at each tournament; Gstaad and Madrid come out fast, Monte Carlo slow).
- **Games played the day before**, for fatigue.
- **Recent seasons weigh more** in training (weight halves every 3 seasons).
- **Score model**: the serve level now comes from the new ratings. It explains 28% of the variation in a match's
  serve level instead of 19% (2022-23). Compared with the old serve level under the same winner model, tiebreak Brier
  is 0.2302 -> 0.2282, games log-loss 3.0723 -> 3.0677, set score unchanged (measured before the 2026 data was filled).

## Tested and left out

| Idea | Why |
|---|---|
| Gradient boosting | Tied or slightly worse than the logistic model (validation 0.5963 vs 0.5943, test 0.6008 vs 0.6004) |
| Head-to-head | No gain once ratings are known |
| Retired hurt recently, tournament history, rank trend, left-handedness | No measurable gain |
| Number of matches in the last 45 days, back from a layoff | No real gain on full data; the first one hurts when recent data is missing |
| A second rating based only on wins | Adds nothing on top of the serve/return rating |

**Data-gap test.** Serve stats and Challenger results were removed from 8 June onward in 2021, 2022 and 2023, copying
what happened in 2026. The gap costs about 0.006 log-loss, more than this whole upgrade gains. With the gap, the new
approach still beat the previous model in all three years (average 0.6019 vs 0.6062).

## How it was tested

Rating settings tuned on 2011-2021. Features chosen on three periods (2018-19, 2020-21, 2022-23), each time training
only on earlier seasons. 2024-2026 kept for the final test. Every feature uses only what was known before the match.

## What to do next, in order

1. **Keep the data fresh.** Download the 2026 files again when they are updated, and the 2027 files once the season starts.
   `predict_tml.py` only reads 2026 files, so 2027 needs a small change. Source:
   [TennisMyLife](https://stats.tennismylife.org/tennis-match-database), personal, educational and non-commercial use
   only, no redistribution.
2. **Add bookmaker odds**, the strongest known signal (injuries, news). Historical files are at tennis-data.co.uk, which
   blocks automated reading, so they need downloading by hand. Live use needs a live odds source.
3. **Backtest the in-play forecast.** Needs point-by-point data, which is not in the project yet.

## Rebuild

`python3 predict_model.py`, then `python3 predict_score.py --cached` (several minutes). `numba` makes the ratings fast;
without it they still work, slowly.

Dashboard page: `python3 build_dashboard_data.py --asof 2026-11-27` (about a minute). It uses the same TennisMyLife fill for
2026 serve stats. `--asof` is the day the results were pulled; leave it out after pulling new results.

## Sources

- [Extended Elo with margin of victory and surfaces (JQAS)](https://www.degruyterbrill.com/document/doi/10.1515/jqas-2020-0066/pdf)
- [Ingram: Gaussian process paired comparison](https://ar5iv.labs.arxiv.org/html/1902.07378)
- [Clegg & Cartlidge: graph neural network, with Elo, Weighted Elo and Pinnacle](https://arxiv.org/pdf/2510.20454v1)
- [Angelini et al.: Weighted Elo](https://cris.unibo.it/handle/11585/821483)
- [umbertolonardo/tennis-prediction-model](https://github.com/umbertolonardo/tennis-prediction-model)
