import shutil
import tempfile
from pathlib import Path

import keras
import numpy as np

from training.evaluate_ratings import sha256
from rating_app.inference import RatingPredictor
from rating_app.preprocessing import continuous_score, prepare_text, round_stars, tokenize_review
from training.train_ratings import OUT, ROOT, configure_tensorflow, notebook_helper, read_json, write_json


def build_python_archive(deployment):
    with tempfile.TemporaryDirectory(dir=OUT, prefix='rating_runtime_') as temporary:
        stage = Path(temporary)
        shutil.copytree(ROOT / 'rating_app', stage / 'rating_app', ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copyfile(ROOT / 'app.py', stage / 'app.py')
        for folder in ('static', 'templates'):
            shutil.copytree(ROOT / folder, stage / folder)
        tokenizer = stage / 'shared'
        tokenizer.mkdir()
        (tokenizer / '__init__.py').touch()
        shutil.copyfile(ROOT / 'shared' / 'tokenizer.py', tokenizer / 'tokenizer.py')
        shutil.copytree(deployment, stage / 'rating_artifacts' / 'deployment')
        shutil.copyfile(ROOT / 'requirements.txt', stage / 'requirements.txt')
        shutil.copyfile(ROOT / 'sentiment_artifacts' / 'requirements-runtime-lock.txt', stage / 'requirements-lock.txt')
        (stage / 'README.md').write_text(
            '# IMDb star-rating app\n\n'
            'Use Python 3.12 and run these commands from the extracted directory.\n\n'
            '```sh\npython -m pip install -r requirements-lock.txt\n'
            'waitress-serve --listen=127.0.0.1:8081 --call app:create_app\n```\n\n'
            'Open http://127.0.0.1:8081/. POST a JSON object with a `review` string to `/predict`. '
            'The service logs no raw review content by default. Keep the saved model, tokenizer and '
            'preprocessing configuration together when moving or updating the deployment.\n', encoding='utf-8')
        shutil.make_archive(str(OUT / 'rating_python_deployment'), 'zip', stage)


def main():
    configure_tensorflow(cpu_only=True)
    deployment = OUT / 'deployment'
    config = read_json(OUT / 'rating_preprocessing.json')
    fixture = config['tokenizer_fixture']
    assert tokenize_review(fixture['raw']) == fixture['tokens']
    selection = read_json(OUT / 'rating_selection.json')
    checkpoint = OUT / 'rating_model.keras'
    assert sha256(checkpoint) == selection['checkpoint_sha256']
    raw_model = keras.models.load_model(checkpoint, compile=False)
    examples = config['golden_examples']
    sample = np.stack([prepare_text(x['raw_review'], config)[0] for x in examples])
    np.testing.assert_array_equal(sample, np.asarray([x['input'] for x in examples], dtype='float32'))
    expected = np.asarray([x['output'] for x in examples])
    original = raw_model(sample, training=False).numpy()
    np.testing.assert_allclose(original, expected, rtol=0, atol=1e-5)
    np.testing.assert_array_equal(round_stars(continuous_score(original, config['classifier'])),
                                  [x['displayed_stars'] for x in examples])
    converter = notebook_helper('export_for_web')
    with tempfile.TemporaryDirectory(dir=OUT, prefix='rating_web_') as temporary:
        stage = Path(temporary) / 'review_star_rating'
        try:
            converter['export_for_web'](raw_model, config, sample, name=str(stage))
        except Exception as error:
            write_json(OUT / 'rating_tfjs_status.json', {'status': 'conversion_failed', 'type': type(error).__name__,
                                                        'error': str(error)})
            raise
        assert (stage / 'web' / 'model.json').is_file() and any((stage / 'web').glob('*.bin'))
        saved_model = keras.layers.TFSMLayer(stage / 'saved_model', call_endpoint='serve')(sample)
        if isinstance(saved_model, dict):
            saved_model = next(iter(saved_model.values()))
        np.testing.assert_allclose(original, saved_model, rtol=0, atol=1e-5)
        reloaded = keras.models.load_model(stage / 'model.keras', compile=False)(sample, training=False).numpy()
        np.testing.assert_allclose(original, reloaded, rtol=0, atol=1e-5)
        shutil.copyfile(ROOT / 'shared' / 'tokenizer.py', stage / 'web' / 'tokenizer.py')
        versioned_export = OUT / 'review_star_rating'
        shutil.copytree(stage, versioned_export, dirs_exist_ok=True)
        shutil.make_archive(str(OUT / 'review_star_rating'), 'zip', versioned_export)
    shutil.copyfile(OUT / 'review_star_rating' / 'model.keras', deployment / 'model.keras')
    shutil.copytree(OUT / 'review_star_rating' / 'saved_model', deployment / 'saved_model', dirs_exist_ok=True)
    shutil.copyfile(OUT / 'rating_preprocessing.json', deployment / 'preprocessing.json')
    write_json(deployment / 'checksums.json', {
        'model.keras': sha256(deployment / 'model.keras'),
        'preprocessing.json': sha256(deployment / 'preprocessing.json'),
        'tokenizer.py': sha256(ROOT / 'shared' / 'tokenizer.py'),
    })
    predictor = RatingPredictor(deployment)
    served = [predictor.predict(item['raw_review']) for item in examples]
    np.testing.assert_array_equal([r['suggested_stars'] for r in served], [x['displayed_stars'] for x in examples])
    np.testing.assert_allclose([r['continuous_score'] for r in served],
                               [x['continuous_score'] for x in examples], atol=1e-5, rtol=0)
    write_json(deployment / 'parity.json',
               {'fixture_count': len(examples), 'tolerance': 1e-5, 'identical_displayed_stars': True,
                'max_checkpoint_to_cached_test_difference': float(np.max(np.abs(original - expected))),
                'max_saved_model_difference': float(np.max(np.abs(original - saved_model))),
                'max_keras_reload_difference': float(np.max(np.abs(original - reloaded))),
                'max_predictor_score_difference': float(np.max(np.abs(
                    [r['continuous_score'] - x['continuous_score'] for r, x in zip(served, examples)])))})
    write_json(OUT / 'rating_tfjs_status.json', {'status': 'converted_awaiting_inference_verification',
                                                'archive': 'review_star_rating.zip'})
    build_python_archive(deployment)


if __name__ == '__main__':
    main()
