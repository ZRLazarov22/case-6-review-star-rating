import json
import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory

from .inference import SentimentInference


def create_app(artifact_dir=None):
    package_dir = Path(__file__).resolve().parent
    bundled = package_dir / 'artifacts'
    default = bundled if bundled.is_dir() else package_dir.parent / 'sentiment_artifacts' / 'deployment'
    artifacts = Path(artifact_dir or os.environ.get('SENTIMENT_ARTIFACT_DIR', default))
    inference = SentimentInference(artifacts)
    card = json.loads((artifacts / 'model_card.json').read_text(encoding='utf-8'))
    app = Flask(__name__)
    app.config['MAX_CONTENT_LENGTH'] = 1_000_000

    @app.get('/')
    def index():
        return render_template('index.html', card=card, max_characters=inference.config['input_quality']['max_characters'])

    @app.get('/about/architecture.png')
    def architecture():
        return send_from_directory(artifacts, 'architecture.png')

    @app.post('/predict')
    def predict():
        payload = request.get_json(silent=True)
        result = inference.app_logic(payload.get('text') if isinstance(payload, dict) else None)
        return jsonify(result), 400 if result['status'] == 'invalid' else 200

    @app.errorhandler(413)
    def too_large(_error):
        return jsonify(status='invalid', message='The request is too large.'), 413

    return app
