# IMDb review star rating

The Flask app suggests a rating from 1 to 10 from an English movie review.

## Run locally

Use Python 3.12. The app expects the exported model and preprocessing files in
`rating_artifacts/deployment/`. Set `RATING_ARTIFACTS` to use another directory.

```sh
python -m pip install -r requirements.txt
python app.py
```

Open [http://127.0.0.1:8081/](http://127.0.0.1:8081/). To run with Waitress, use
`waitress-serve --listen=127.0.0.1:8081 --call app:create_app`.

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

See the [executed rating notebook](docs/imdb_star_rating_results.ipynb) and the
[binary sentiment notebook](docs/sentiment_bilstm_results.ipynb) for results.

## Link to trained models
https://drive.google.com/drive/folders/1g9x4ozKY1PPi0WTSwroEj3nOxLoY64np?usp=sharing