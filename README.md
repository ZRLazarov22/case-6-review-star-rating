# IMDb review star rating

The Flask app offers two model choices for English movie reviews: a suggested
rating from 1 to 10, or TextCNN binary sentiment classification (positive or
negative, with an uncertainty band for ambiguous predictions).

## Run locally

Use Python 3.12. Download the trained artifacts from the Drive link below and
extract `rating_artifacts/`, `sentiment_artifacts/` and `word2vec_artifacts/`
into the repository root. No retraining or additional model build is required.
The app offers the available bundles: `C` (Word2Vec star rating) from
`rating_artifacts/deployment/` and `textcnn` from `sentiment_artifacts/deployment/`.
Each deployment needs `model.keras`, `preprocessing.json` and `architecture.png`.
Missing models are omitted; C is the default when both are installed.

```sh
python -m pip install -r requirements.txt
python app.py
```

Open [http://127.0.0.1:8081/](http://127.0.0.1:8081/). To run with Waitress, use
`waitress-serve --listen=127.0.0.1:8081 --call app:create_app`.

Select a model and enter a review. Predictions update while typing, or turn off
"Update while I type" and submit manually. The page includes model cards, a
confidence meter, an editable personal star rating and automatic dark styling
based on the browser preference. Switching models preserves the review and
updates the architecture diagram.

`POST /predict` accepts `{"review": "...", "model": "C"}` or
`{"review": "...", "model": "textcnn"}`. Omitting `model` uses the first available
model. Responses include `model` and `kind`. `GET /models` lists the choices;
`GET /architecture/<key>.png` serves their diagrams. TextCNN returns `status`,
`sentiment`, and `positive_score`; an uncertain result has `sentiment: null`.
The score is not calibrated.

The rating confidence keeps its existing probability-mass or residual-interval
method. A separate historical subtitle reports how often validation suggestions
of the same star score were within one star of the reviewer rating, with the
sample count. This aggregate statistic never changes the current confidence or
warning. Older bundles without this statistic still work, without the subtitle.

Optional configuration: `RATING_MODELS=C,textcnn` restricts the models loaded.
`RATING_ARTIFACTS=<directory>` serves only a custom rating bundle with API key
`custom`. The model picker is limited to C and TextCNN by default.

`python -m deployment.build_rating_variant --name B --seed 43` can package an
existing experiment checkpoint without retraining (requires the training dependencies,
including `pandas`, `matplotlib`, `scipy` and `scikit-learn`). This utility supports all
trained rating variants; it does not add them to the normal picker. To try the
result, set `RATING_ARTIFACTS` to its `rating_artifacts/deployment_B/` directory.

To verify model selection, prediction parity, input validation and the desktop
and mobile UI, install Playwright (`python -m pip install playwright`) and run
`python -m tests.verify_model_choices`. This uses Microsoft Edge and starts its
own temporary local server. Both deployment bundles are required.

## Repository layout

- `app.py` creates the Flask app. `rating_app/` contains its routes, prediction logic, and preprocessing. `templates/` and `static/` contain the UI.
- `shared/` contains the tokenizer used by both studies. `sentiment_app/` contains the separate binary baseline app.
- `training/` contains data preparation, training, and evaluation. `deployment/` contains the export scripts.
- `docs/` contains notebooks, report and visualization scripts, and error analysis. `tests/` contains browser and export verification scripts.

Run batch commands as modules from the repository root, for example
`python -m training.train_ratings`, `python -m deployment.export_ratings`, or
`python -m tests.verify_ratings_browser`. For a fresh rating run, train Word2Vec,
run `training.prepare_sentiment` and `training.prepare_ratings`, then run
`training.train_ratings`, `training.evaluate_ratings`, and `docs.rating_figures`
before exporting. The source IMDb dataset belongs in `dataset/`.

Training saves one best-epoch checkpoint per experiment. Rating evaluation
records the winning checkpoint in `rating_artifacts/rating_selection.json`,
and export writes the app model to `rating_artifacts/deployment/model.keras`.
The TensorFlow.js model is in `rating_artifacts/review_star_rating.zip`.
The Node verification script reads that archive by default.

See the [executed rating notebook](docs/imdb_star_rating_results.ipynb) and the
[binary sentiment notebook](docs/sentiment_bilstm_results.ipynb) for results.

## Custom review datasets

`movie_reviews_numeric.csv` contains 24 English review examples covering every
rating from 1 to 10, including mixed opinions, irony and four neutral reviews
rated 5 or 6. `movie_reviews_binary.csv` contains the same 20 non-neutral reviews,
with 10 negative labels (1–4) and 10 positive labels (7–10). Neutral reviews are
excluded from the binary set to match the IMDb polarity convention. Both files
retain the `review,rating` columns.

## Link to trained models
https://drive.google.com/drive/folders/1g9x4ozKY1PPi0WTSwroEj3nOxLoY64np?usp=sharing