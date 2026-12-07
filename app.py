import os
from pathlib import Path

from flask import Flask
from werkzeug.exceptions import RequestEntityTooLarge

from rating_app.inference import RatingPredictor
from rating_app.routes import create_blueprint, request_too_large

ROOT = Path(__file__).resolve().parent

# key -> (kind, artifact directory, short label, one-line description). The first available entry is the default.
MODELS = {
    'A': ('rating', ROOT / 'rating_artifacts' / 'deployment_A', 'Star rating · TF-IDF MLP',
          'TF-IDF unigrams and bigrams into a two-layer MLP that regresses a 1–10 score.'),
    'C': ('rating', ROOT / 'rating_artifacts' / 'deployment', 'Star rating · Word2Vec MLP',
          'Averaged Word2Vec vectors, a residual MLP block and an 8-way ordinal softmax.'),
    'textcnn': ('sentiment', ROOT / 'sentiment_artifacts' / 'deployment', 'Positive / negative · TextCNN',
                'Word2Vec embeddings with parallel 3-, 5- and 7-word convolutions; predicts polarity only.'),
}


class SentimentAdapter:
    """Gives the TextCNN binary classifier the same predict() contract as RatingPredictor."""

    def __init__(self, directory):
        from sentiment_app.inference import SentimentInference
        self.inference = SentimentInference(directory)
        self.config = self.inference.config

    def predict(self, review):
        result = self.inference.app_logic(review)
        if result['status'] == 'invalid':
            raise ValueError(result['message'])
        return result


def load_models(selected=None):
    loaded = {}
    for key, (kind, directory, label, description) in MODELS.items():
        if selected and key not in selected:
            continue
        if not (directory / 'model.keras').is_file():
            continue
        predictor = RatingPredictor(directory) if kind == 'rating' else SentimentAdapter(directory)
        loaded[key] = {'key': key, 'kind': kind, 'label': label, 'description': description,
                       'directory': directory, 'predictor': predictor}
    if not loaded:
        raise RuntimeError('No model artifacts found. Download them as described in README.md.')
    return loaded


def create_app(artifacts=None):
    if artifacts or os.getenv('RATING_ARTIFACTS'):
        directory = Path(artifacts or os.environ['RATING_ARTIFACTS']).resolve()
        predictor = RatingPredictor(directory)
        models = {'custom': {'key': 'custom', 'kind': 'rating', 'label': predictor.config['model_name'],
                             'description': '', 'directory': directory, 'predictor': predictor}}
    else:
        selected = os.getenv('RATING_MODELS')
        models = load_models(selected.split(',') if selected else None)

    app = Flask(__name__)
    app.config['MAX_CONTENT_LENGTH'] = 400_000
    app.register_blueprint(create_blueprint(models))
    app.register_error_handler(RequestEntityTooLarge, request_too_large)
    return app


if __name__ == '__main__':
    create_app().run(port=8081)
