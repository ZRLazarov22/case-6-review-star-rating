"""Build a servable bundle for any trained rating experiment without retraining.

Example: python -m deployment.build_rating_variant --name A --seed 43
writes rating_artifacts/deployment_A/ with model.keras, preprocessing.json and architecture.png.
"""
import argparse
import shutil

import keras
import numpy as np

from rating_app.inference import RatingPredictor
from rating_app.preprocessing import prepare_text
from training.evaluate_ratings import calibrate
from training.train_ratings import EXPERIMENTS, OUT, decode_with_fallback, load_split, measure, read_json, write_json


def build(name, seed):
    run = OUT / 'experiments' / f'{name}_{seed}'
    result = read_json(run / 'result.json')
    is_tfidf = name == 'A'
    config = dict(read_json(OUT / 'rating_preprocessing_base.json'),
                  representation='tfidf' if is_tfidf else 'word2vec', classifier=name in ('B', 'C', 'E'))
    if is_tfidf:
        config['tfidf'] = read_json(OUT / 'tfidf.json')
    validation = load_split('validation')
    outputs = np.load(run / 'validation_outputs.npy')
    scores = decode_with_fallback(outputs, config['classifier'], validation['stats'], config['training_median'])
    assert abs(measure(validation['ratings'], scores)['mae'] - result['mae']) < 1e-6
    config.update(uncertainty=calibrate(outputs, scores, validation, config),
                  input_shape=[len(config['tfidf']['idf']) if is_tfidf else config['sequence_length']],
                  output_shape=[outputs.shape[1]], max_request_bytes=400000,
                  model_name=EXPERIMENTS[name][0], experiment=f'{name}_{seed}', validation_mae=result['mae'])

    target = OUT / f'deployment_{name}'
    target.mkdir(exist_ok=True)
    shutil.copyfile(run / 'checkpoint.keras', target / 'model.keras')
    shutil.copyfile(OUT / 'figures' / f'architecture_{name}.png', target / 'architecture.png')
    write_json(target / 'preprocessing.json', config)

    # Parity: the served predictor must reproduce the cached validation outputs.
    model = keras.models.load_model(target / 'model.keras', compile=False)
    predictor = RatingPredictor(target)
    reviews = read_json(OUT / 'rating_preprocessing.json')['golden_examples']
    for example in reviews:
        features = prepare_text(example['raw_review'], predictor.config)[0][None, :]
        direct = model(features, training=False).numpy()
        served = predictor.predict(example['raw_review'])
        assert np.isclose(served['continuous_score'], float(direct.reshape(-1)[0]) if not config['classifier']
                          else float(direct @ np.array([1, 2, 3, 4, 7, 8, 9, 10])), atol=1e-5)
        print(f"{example['displayed_stars']:>2} (deployed C) -> {served['suggested_stars']:>2} ({name})  "
              f"{example['raw_review'][:70]!r}")
    print(f'Wrote {target} (validation MAE {result["mae"]:.4f})')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='A', choices=sorted(EXPERIMENTS))
    parser.add_argument('--seed', type=int)
    args = parser.parse_args()
    seed = args.seed or min((read_json(OUT / 'experiments' / f'{args.name}_{s}' / 'result.json')['mae'], s)
                            for s in (42, 43, 44))[1]
    build(args.name, seed)
