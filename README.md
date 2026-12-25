# Predicting ATP tennis matches

How well can we predict who wins a men's professional tennis match before it starts, and what matters most?

This project collects 20 seasons of ATP results, explores them, builds a prediction model, and puts the predictions on a website with live scores.

**[Open the website](https://kungatsepak24.github.io/tennis-match-prediction/)** (public version, with data to 7 June 2026)

**Short answer:** the model picks **66.8%** of winners on 11,837 matches from 2024 to 2026 that it did not learn from. Always picking the better-ranked player gets 63.5%. When the model says 75%, the favourite wins about 75% of the time.

<img src="docs/accuracy.png" alt="Matches predicted correctly from 2024 to 2026: better-ranked player 63.5%, Elo rating 64.5%, Elo with surface and format 65.2%, full model 66.8%, gradient boosting 66.8%" width="760">

## What I found

- **Current strength matters most.** A rating that updates after every match beats the official ranking. Learning from points won on serve and return, not only from wins, improves it again.
- **Ranking is slow to notice form.** When the better-ranked player has much worse recent results, ranking is about 12 points too optimistic about them. The model cuts that error to about 1.
- **Best of five protects favourites.** In the biggest mismatches they win 94% of the time, against 86% in best of three.
- **A more complex model didn't help.** Gradient boosting ties with a much simpler logistic regression.
- **Some good ideas added nothing.** Home advantage is real compared with ranking, but doesn't improve predictions once the ratings are in.
- **About 67% is close to the limit for this data.** Even if every percentage were exactly right, the model would pick 66.8% of winners. Many matches really are that close.

<img src="docs/form.png" alt="Prediction error by recent form, for ranking, Elo and the full model. Ranking is 12 points too optimistic about players in much worse form; the full model is close to zero" width="620">

## The notebooks

Both are saved with their charts, so they can be read without running anything.

| Notebook | What it does |
|---|---|
| [01_exploration.ipynb](notebooks/01_exploration.ipynb) | Asks 11 questions of the data, from upsets to home advantage, each with a chart |
| [02_modelling.ipynb](notebooks/02_modelling.ipynb) | Starts from ranking, adds one idea at a time, tests the result and studies the mistakes |

## How the model works

1. **Walk through every match in date order.** Each match is described using only what was known before it, and only then used to update the players.
2. **Rate the players.** There are two ratings: Elo, which learns from results, and a serve and return rating for each surface, which learns from the share of points won and adjusts for the opponent.
3. **Combine 21 features** in a logistic regression. Besides the ratings, these cover form, age, height, rest, fatigue, home country, court speed and match length. Recent seasons count more.
4. **Predict the score.** A second model turns the win chance into set scores. It works from each player's chance of winning a point on serve.

### How it was tested

- The final model learned from 2009 to 2023 and was tested on 2024 to 2026.
- Every score has a 95% interval, made by resampling whole tournaments. The gain over ranking is 3.3 points, with an interval of 2.4 to 4.2.
- As a check for leaks from the future, all features were rebuilt with every match from 2024 onwards deleted. The model's score on earlier seasons did not change.

<img src="docs/calibration.png" alt="Predicted chance against how often the favourite won, in five groups. All five are close to the diagonal line" width="420">

## The website

Player profiles, tournament draws, live scores with predictions, and a page to predict any match-up.

There are two versions:

- **[The public site](https://kungatsepak24.github.io/tennis-match-prediction/)** uses only data and photos with open licences. That data ends on 7 June 2026, match dates are estimates, and there are no live scores. Its model was retrained on this data and picks 67.4% of winners on 6,758 matches from 2024 to June 2026, against 64.2% for ranking. These are different matches from the ones above, so the two results can't be compared directly.
- **The full site** runs on your own computer and adds live scores and newer results.

<img src="docs/website.png" alt="The Roland Garros page, showing the 2026 draw from the quarter-finals, past finals and best records" width="760">

## Run it

Use Python 3.13, the version the project was built and tested with. Older versions may not work.

```bash
pip install -r requirements.txt
```

The next two steps need the data files, which are not included with the code (see [Data](#data)).

**Open the notebooks.** Each runs in about a minute or less.

```bash
jupyter lab notebooks
```

**Start the website**, then go to http://127.0.0.1:8000.

```bash
python3 dashboard/serve.py
```

Live scores need an internet connection. Point-by-point scores (15, 30, 40) also need a key from Apify or API-Tennis, set as `APIFY_TOKEN` or `API_TENNIS_KEY`. Everything else works without one. Never commit a key.

### Rebuild everything from the raw data

Run these from the project folder, in this order.

| Step | Command | What it does |
|---|---|---|
| 1 | `python3 espn_tennis_scraper.py` | Downloads results from ESPN |
| 2 | `python3 remove_duplicates.py` | Removes matches that ESPN lists twice |
| 3 | `python3 build_clean_dataset.py` | Checks, types and sorts the matches |
| 4 | `python3 enrich_with_sackmann.py` | Adds surface, rankings and match statistics |
| 5 | `python3 pack_espn_cache.py` | Collects ESPN rankings and player details |
| 6 | `python3 atp_mens_singles.py` | Builds the men's singles table that everything else uses |
| 7 | `python3 predict_elo.py` | Tunes and tests the Elo rating |
| 8 | `python3 predict_model.py` | Builds the features, then trains and tests the model |
| 9 | `python3 predict_score.py --cached` | Trains and tests the score model |
| 10 | `python3 download_headshots.py` | Downloads player photos for the website |
| 11 | `python3 build_dashboard_data.py` | Prepares the website's data |

Step 2 removes 1,910 of 153,045 matches and lists each one in `espn_data/duplicates_removed.csv`. To confirm that it gives the same cleaned files as the ones you already have, without changing anything, run:

```bash
python3 remove_duplicates.py --check
```

### Build the public site

This needs the Tennis Abstract and Match Charting Project files, and the Wikimedia photos. It takes about six minutes and writes the finished pages to `site` inside the folder you name.

```bash
python3 build_public_site.py --work ../tennis-public
```

The result is published from the `gh-pages` branch.

## Data

The main table has 59,078 men's singles matches from 2007 to 2026. The data files are not part of the code because of their size and licences.

| Source | Used for | Terms | Folder |
|---|---|---|---|
| ESPN public scoreboard | Results, rankings, player details, live scores | No open licence | `espn_data/` |
| Jeff Sackmann / [Tennis Abstract](https://www.tennisabstract.com/), from [this archive](https://huggingface.co/datasets/Aneeshers/tennis-sackmann-archive) (the original `tennis_atp` repository is no longer online) | Surface, match statistics, rankings, Challenger results | CC BY-NC-SA 4.0 | `external/sackmann/` |
| [Match Charting Project](https://github.com/JeffSackmann/tennis_MatchChartingProject) | Shot types on player pages | CC BY-NC-SA 4.0 | `external/charting/` |
| [TennisMyLife](https://stats.tennismylife.org/tennis-match-database) | Matches after early June 2026 | Personal, educational and non-commercial research only. **The files may not be redistributed.** | `external/tennismylife/` |

Player photos come from ESPN and Wikimedia Commons, and are not included either. The website's credits page lists the Wikimedia photographers and licences.

This is a non-commercial, educational project. It is not betting advice.

## Limits

- **No injury news and no betting odds.** Favourites win about 13 points less often than predicted when a player retires, which hints that fitness information is missing.
- **The test years were scored more than once** while the project was being built. No feature or setting was changed because of a test score, but some 2026 data was repaired along the way. New matches in 2027 will be the cleanest test.
- **Men's tour singles only.** The live page shows women's scores, but the model does not predict them.

## Next steps

1. Compare the model with betting odds on the same matches.
2. Score the predictions that the live page logs before each match.

## Project layout

```text
notebooks/            exploration and modelling
research/             notes on methods, with sources
docs/                 images used in this README
dashboard/            the website and its small server
espn_data/            match data and saved model results
external/             data from other sources
predict_*.py          ratings, win model and score model
match_results.py      corrects wrong winners in the source data
build_public_site.py  builds the public site from open data
public_pages.py       prepares the pages for the public site
```

## Licence

The code is under the [MIT licence](LICENSE), so you can reuse it if you keep the copyright notice. The match data and player photos are not covered, including those on the `gh-pages` branch. They belong to their owners and keep the terms listed under [Data](#data).
