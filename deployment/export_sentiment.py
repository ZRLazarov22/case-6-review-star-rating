import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ['KERAS_BACKEND'] = 'tensorflow'

import numpy as np
import tensorflow as tf

from sentiment_app.app import create_app
from sentiment_app.models import keras
from shared.tokenizer import clean, encode_tokens, review_tokens

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'sentiment_artifacts'
DEPLOYMENT = OUT / 'deployment'
TOLERANCE = 1e-4


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    tf.config.set_visible_devices([], 'GPU')
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    assert not tf.config.list_logical_devices('GPU')
    config = load_json(DEPLOYMENT / 'preprocessing.json')
    fixtures = load_json(DEPLOYMENT / 'golden_examples.json')
    checkpoint = load_json(OUT / 'model_selection.json')['selected']
    original = keras.models.load_model(OUT / 'experiments' / checkpoint / f'best_{checkpoint}.keras', compile=False)
    reloaded = keras.models.load_model(DEPLOYMENT / 'model.keras', compile=False)
    heldout = fixtures['heldout']
    cases = heldout + [fixtures['unicode_html_punctuation']]
    for example in cases:
        tokens = review_tokens(clean(example['raw_text']))
        assert tokens == example['tokens']
        ids, _ = encode_tokens(tokens, config['word_to_id'], config['sequence_length'])
        np.testing.assert_array_equal(ids, example['input_ids'])
    features = np.asarray([example['input_ids'] for example in cases], dtype=np.float32)
    reference = original({'token_ids': features}, training=False).numpy().ravel()
    reloaded_scores = reloaded({'token_ids': features}, training=False).numpy().ravel()
    np.testing.assert_allclose(reference[:3], [example['expected_score'] for example in heldout], rtol=0, atol=TOLERANCE)
    np.testing.assert_allclose(reference, reloaded_scores, rtol=0, atol=TOLERANCE)

    saved_path = DEPLOYMENT / 'saved_model'
    original.export(str(saved_path), input_signature=[tf.TensorSpec((None, 512), tf.float32, name='token_ids')])
    saved = tf.saved_model.load(str(saved_path))
    saved_scores = saved.serve(tf.constant(features)).numpy().ravel()
    np.testing.assert_allclose(reference, saved_scores, rtol=0, atol=TOLERANCE)

    app = create_app(DEPLOYMENT)
    differences = []
    with app.test_client() as client:
        homepage = client.get('/')
        assert homepage.status_code == 200 and b'About the model' in homepage.data
        assert client.get('/about/architecture.png').status_code == 200
        for example, score in zip(cases, reference):
            response = client.post('/predict', json={'text': example['raw_text']})
            assert response.status_code == 200, response.json
            data = response.json
            differences.append(abs(data['positive_score'] - score))
            band = config['uncertainty']
            if band['lower'] <= score <= band['upper']:
                assert data['status'] == 'uncertain' and data['sentiment'] is None
            else:
                assert data['status'] == 'ok' and data['sentiment'] == config['class_mapping'][str(int(score >= 0.5))]
        for invalid in ({}, {'text': 20}, {'text': ''}, {'text': 'Good film!'},
                        {'text': 'a good movie with acting ' + 'zxqzx ' * 25},
                        {'text': 'x' * (config['input_quality']['max_characters'] + 1)}):
            response = client.post('/predict', json=invalid)
            assert response.status_code == 400 and response.json['status'] == 'invalid'
    assert max(differences) <= TOLERANCE
    parity = {
        'absolute_tolerance': TOLERANCE, 'cases': len(cases), 'host': 'CPU',
        'max_saved_model_difference': float(np.max(np.abs(reference - saved_scores))),
        'max_keras_reload_difference': float(np.max(np.abs(reference - reloaded_scores))),
        'max_original_gpu_difference': float(np.max(np.abs(reference[:3] - [example['expected_score'] for example in heldout]))),
        'max_flask_difference': float(max(differences)), 'invalid_input_checks': 6,
    }
    (DEPLOYMENT / 'parity.json').write_text(json.dumps(parity, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(parity, indent=2), flush=True)

    with TemporaryDirectory(dir=OUT, prefix='package_') as packaging:
        stage = Path(packaging)
        package = stage / 'sentiment_app'
        shutil.copytree(ROOT / 'sentiment_app', package, ignore=shutil.ignore_patterns('__pycache__', 'artifacts'))
        shutil.copytree(ROOT / 'shared', stage / 'shared', ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copytree(DEPLOYMENT, package / 'artifacts')
        shutil.copyfile(ROOT / 'requirements.txt', stage / 'requirements.txt')
        shutil.copyfile(OUT / 'requirements-runtime-lock.txt', stage / 'requirements-runtime-lock.txt')
        shutil.copyfile(package / 'README.md', stage / 'README.md')
        shutil.make_archive(str(OUT / 'sentiment_python_deployment'), 'zip', stage)


if __name__ == '__main__':
    main()
