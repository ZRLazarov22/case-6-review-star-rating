# IMDb review star rating

The Flask app suggests a rating from 1 to 10 from an English movie review.

## Run locally

Use Python 3.12. Training takes a long time, so download the trained models instead:

1. Download `models.zip` from the [shared Drive folder](https://drive.google.com/drive/folders/1g9x4ozKY1PPi0WTSwroEj3nOxLoY64np?usp=sharing)
   (`pip install gdown && gdown <folder link>` works too) and unzip it in the repository root.
   It creates `rating_artifacts/`, `sentiment_artifacts/` and `word2vec_artifacts/`, which git ignores.
2. Build the bundle for model A (TF-IDF unigram/bigram MLP) from its saved checkpoint. No training runs:

```sh
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt pandas matplotlib scipy scikit-learn
python -m deployment.build_rating_variant --name A
python app.py
```

Open [http://127.0.0.1:8081/](http://127.0.0.1:8081/). The page offers every model whose files are present:

| Key | Model | Output | Artifacts |
| --- | --- | --- | --- |
| `A` (default) | TF-IDF unigram/bigram MLP | 1–10 stars, test MAE ≈ 1.3 | `rating_artifacts/deployment_A/` |
| `C` | Word2Vec residual ordinal MLP | 1–10 stars | `rating_artifacts/deployment/` |
| `textcnn` | Word2Vec TextCNN | positive / negative, test accuracy ≈ 90% | `sentiment_artifacts/deployment/` |

`POST /predict` takes `{"review": "...", "model": "A"}`; `model` is optional. `RATING_MODELS=A,textcnn`
limits which models load, and `RATING_ARTIFACTS=<dir>` serves a single rating bundle as before. To run with Waitress, use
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