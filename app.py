import os
from pathlib import Path

from flask import Flask
from werkzeug.exceptions import RequestEntityTooLarge

from rating_app.inference import RatingPredictor
from rating_app.routes import create_blueprint, request_too_large


def create_app(artifacts=None):
    root = Path(__file__).resolve().parent
    default = root / 'rating_artifacts' / 'deployment'
    directory = Path(artifacts or os.getenv('RATING_ARTIFACTS', default)).resolve()
    predictor = RatingPredictor(directory)

    app = Flask(__name__)
    app.config['MAX_CONTENT_LENGTH'] = predictor.config['max_request_bytes']
    app.register_blueprint(create_blueprint(predictor, directory))
    app.register_error_handler(RequestEntityTooLarge, request_too_large)
    return app


if __name__ == '__main__':
    create_app().run(port=8081)
