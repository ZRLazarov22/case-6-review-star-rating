import os
from pathlib import Path

import tensorflow as tf
from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge

from rating_app.inference import RatingPredictor


def create_app(artifacts=None):
    base = Path(__file__).resolve().parent.parent
    directory = Path(artifacts or os.getenv('RATING_ARTIFACTS', base / 'rating_artifacts' / 'deployment')).resolve()
    predictor = RatingPredictor(directory)
    app = Flask(__name__)
    app.config['MAX_CONTENT_LENGTH'] = predictor.config['max_request_bytes']

    @app.get('/')
    def index():
        return render_template('index.html', config=predictor.config)

    @app.get('/architecture.png')
    def architecture():
        return send_from_directory(directory, 'architecture.png')

    @app.errorhandler(RequestEntityTooLarge)
    def request_too_large(_error):
        return jsonify(error='This request is too large. Shorten the review and try again.'), 413

    @app.post('/predict')
    def predict():
        if not request.is_json:
            return jsonify(error='Send a JSON object with a review string.'), 415
        try:
            payload = request.get_json()
        except BadRequest:
            return jsonify(error='The request contains malformed JSON.'), 400
        if not isinstance(payload, dict) or 'review' not in payload:
            return jsonify(error='Send a JSON object with a review string.'), 400
        try:
            return jsonify(predictor.predict(payload['review']))
        except ValueError as error:
            return jsonify(error=str(error)), 400
        except (RuntimeError, tf.errors.OpError):
            app.logger.error('Rating inference failed.')
            return jsonify(error='The rating model is temporarily unavailable.'), 503

    return app
