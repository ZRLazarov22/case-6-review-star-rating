import tensorflow as tf
from flask import Blueprint, current_app, jsonify, render_template, request, send_from_directory
from werkzeug.exceptions import BadRequest


def request_too_large(_error):
    return jsonify(error='This request is too large. Shorten the review and try again.'), 413


def create_blueprint(predictor, directory):
    routes = Blueprint('ratings', __name__)

    @routes.get('/')
    def index():
        return render_template('index.html', config=predictor.config)

    @routes.get('/architecture.png')
    def architecture():
        return send_from_directory(directory, 'architecture.png')

    @routes.post('/predict')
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
            current_app.logger.error('Rating inference failed.')
            return jsonify(error='The rating model is temporarily unavailable.'), 503

    return routes
