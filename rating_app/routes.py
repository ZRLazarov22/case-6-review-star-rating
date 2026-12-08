import tensorflow as tf
from flask import Blueprint, abort, current_app, jsonify, render_template, request, send_from_directory
from werkzeug.exceptions import BadRequest


def request_too_large(_error):
    return jsonify(error='This request is too large. Shorten the review and try again.'), 413


def create_blueprint(models):
    routes = Blueprint('ratings', __name__)
    default = next(iter(models))
    catalog = [{key: entry[key] for key in ('key', 'kind', 'label', 'description')} |
               {'name': entry['predictor'].config.get('model_name', entry['label']),
                'max_characters': entry['predictor'].config['input_quality']['max_characters']}
               for entry in models.values()]

    @routes.get('/')
    def index():
        return render_template('index.html', models=catalog, default=default)

    @routes.get('/models')
    def model_list():
        return jsonify(default=default, models=catalog)

    @routes.get('/architecture.png')
    @routes.get('/architecture/<key>.png')
    def architecture(key=None):
        entry = models.get(key or default) or abort(404)
        return send_from_directory(entry['directory'], 'architecture.png')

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
        key = payload.get('model', default)
        if not isinstance(key, str) or key not in models:
            return jsonify(error=f'Unknown model. Choose one of: {", ".join(models)}.'), 400
        entry = models[key]
        try:
            result = entry['predictor'].predict(payload['review'])
        except ValueError as error:
            return jsonify(error=str(error), model=key), 400
        except (RuntimeError, tf.errors.OpError):
            current_app.logger.error('Inference failed for model %s.', key)
            return jsonify(error='The model is temporarily unavailable.'), 503
        return jsonify(result | {'model': key, 'kind': entry['kind']})

    return routes
