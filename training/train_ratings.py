import argparse
import hashlib
import json
import os
import platform
import tempfile
import time
from importlib.metadata import distributions
from pathlib import Path

import keras
import matplotlib
import numpy as np
import pandas as pd
import sklearn
import tensorflow as tf
from scipy.sparse import load_npz
from sklearn.metrics import confusion_matrix

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from rating_app.inference import inference_function
from rating_app.models import build_model, ordinal_loss
from rating_app.preprocessing import RATINGS, continuous_score, prepare_text, round_stars

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'rating_artifacts'
BATCH = 64
EPOCHS = 30
SEEDS = (42, 43, 44)
EXPERIMENTS = {
    'A': ('TF-IDF unigram/bigram MLP regression', 'Lexical bigrams should recover some local context, with sparse text features and a direct MAE objective.'),
    'B': ('Word2Vec masked-mean ordinal MLP', 'Gap-weighted loss should reduce expensive cross-polarity errors relative to plain CE.'),
    'C': ('Word2Vec residual ordinal MLP', 'The residual block may improve nonlinear interactions between the pooled embedding features.'),
    'D': ('Word2Vec masked-mean MLP regression', 'Direct MAE training may help integer MAE, while losing access to a distribution over stars.'),
    'E': ('Word2Vec masked-mean plain CE MLP', 'Ordinary CE should learn class probabilities but may allow more large errors than B.'),
}


def write_json(path, value):
    stage = path.with_suffix(path.suffix + '.tmp')
    stage.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    stage.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_split(name):
    with np.load(OUT / f'{name}.npz') as arrays:
        return {key: arrays[key] for key in arrays.files}


def measure(y, scores, detailed=False):
    predictions = round_stars(scores)
    err = np.abs(y - predictions)
    continuous_err = y - scores
    result = dict(mae=float(np.mean(err)), rmse=float(np.sqrt(np.mean(err**2))),
                  within_one=float(np.mean(err <= 1)), exact_accuracy=float(np.mean(err == 0)),
                  large_error_rate=float(np.mean(err >= 4)), continuous_mae=float(np.mean(np.abs(continuous_err))),
                  continuous_rmse=float(np.sqrt(np.mean(continuous_err**2))))
    if detailed:
        result['matrix'] = confusion_matrix(y, predictions, labels=np.arange(1, 11)).tolist()
        result['per_rating'] = {str(r): {'support': int(np.sum(y == r)), 'mae': float(np.mean(err[y == r])) if np.any(y == r) else None,
                                        'predicted': int(np.sum(predictions == r))} for r in range(1, 11)}
    return result


def notebook_helper(name):
    notebook = read_json(ROOT / 'docs' / 'kazus_6_review_star_rating.ipynb')
    source = next(''.join(cell['source']) for cell in notebook['cells']
                  if cell['cell_type'] == 'code' and f'def {name}(' in ''.join(cell['source']))
    import shutil
    namespace = dict(keras=keras, tf=tf, np=np, os=os, tempfile=tempfile, pd=pd, plt=plt, time=time,
                     json=json, shutil=shutil)
    exec(compile(source, f'notebook helper {name}', 'exec'), namespace)
    return namespace


def configure_tensorflow(cpu_only=False):
    if cpu_only:
        tf.config.set_visible_devices([], 'GPU')
    else:
        for device in tf.config.list_physical_devices('GPU'):
            tf.config.experimental.set_memory_growth(device, True)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)


def batch_inputs(features, indices):
    batch = features[indices]
    return batch.toarray() if hasattr(batch, 'toarray') else batch


class ShuffledBatches(keras.utils.PyDataset):
    def __init__(self, x, y, seed):
        super().__init__(workers=2, max_queue_size=3)
        self.x, self.y = x, y
        self.rng = np.random.default_rng(seed)
        self.indices = self.rng.permutation(len(y))

    def __len__(self):
        return (len(self.y) + BATCH - 1) // BATCH

    def __getitem__(self, index):
        indices = self.indices[index * BATCH:(index + 1) * BATCH]
        return batch_inputs(self.x, indices), self.y[indices]

    def on_epoch_end(self):
        self.indices = self.rng.permutation(len(self.y))


def predict(forward, features):
    return np.concatenate([forward(batch_inputs(features, slice(i, i + BATCH))).numpy()
                           for i in range(0, features.shape[0], BATCH)])


def decode_with_fallback(outputs, classifier, stats, median):
    empty = stats[:, 0] == 0
    valid = outputs[~empty]
    assert np.isfinite(valid).all()
    if classifier:
        np.testing.assert_allclose(valid.sum(axis=1), 1, atol=1e-6)
        assert np.all((valid >= 0) & (valid <= 1))
    else:
        assert np.all((valid >= 1) & (valid <= 10))
    return np.where(empty, median, continuous_score(outputs, classifier))


class ValidationStars(keras.callbacks.Callback):
    def __init__(self, features, stars, targets, stats, median, classifier):
        self.stars, self.targets = stars, targets
        self.stats, self.median, self.classifier = stats, median, classifier
        self.nonempty = stats[:, 0] > 0
        self.valid_features = features if self.nonempty.all() else features[self.nonempty]

    def on_train_begin(self, logs=None):
        self.forward = inference_function(self.model)

    def on_epoch_end(self, epoch, logs=None):
        valid_outputs = predict(self.forward, self.valid_features)
        outputs = np.zeros((len(self.stars), valid_outputs.shape[1]), dtype=np.float32)
        outputs[self.nonempty] = valid_outputs
        scores = decode_with_fallback(outputs, self.classifier, self.stats, self.median)
        results = measure(self.stars, scores)
        logs.update(val_star_mae=results['mae'], val_star_rmse=results['rmse'],
                    val_continuous_mae=results['continuous_mae'], val_continuous_rmse=results['continuous_rmse'])
        loss = keras.losses.get(self.model.loss)
        logs['val_loss'] = float(tf.reduce_mean(loss(self.targets[self.nonempty], valid_outputs)))


class EpochProgress(keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        print(f'Epoch {epoch + 1} loss {logs["loss"]:.5f}, val loss {logs["val_loss"]:.5f}, '
              f'val MAE {logs["val_star_mae"]:.5f}', flush=True)


def validate_embeddings(model, embedding, row):
    layer = model.get_layer('word2vec')
    np.testing.assert_array_equal(layer.get_weights()[0], embedding)
    np.testing.assert_array_equal(layer.compute_mask(row), row != 0)
    pooled = keras.Model(model.input, model.get_layer('masked_mean').output)
    active = row[row != 0].astype(int)
    np.testing.assert_allclose(pooled(row).numpy()[0], embedding[active].mean(axis=0), atol=1e-6)
    np.testing.assert_allclose(model(row), model(np.roll(row, 2, axis=1)), atol=1e-6)


def benchmark(checkpoint, samples, config):
    with tf.device('/CPU:0'):
        model = keras.models.load_model(checkpoint, compile=False)
        forward = inference_function(model)
        sample = prepare_text(samples[0], config)[0][None, :]
        for _ in range(20):
            forward(sample).numpy()
        preprocess_times, predict_times = [], []
        for text in samples:
            t = time.perf_counter()
            sample = prepare_text(text, config)[0][None, :]
            preprocess_times.append((time.perf_counter() - t) * 1000)
            t = time.perf_counter()
            forward(sample).numpy()
            predict_times.append((time.perf_counter() - t) * 1000)
    return {f'{key}_{name}_ms': float(value) for key, times in
            [('predict', predict_times), ('preprocessing', preprocess_times)] for name, value in
            [('median', np.median(times)), ('p95', np.percentile(times, 95))]}


def run(name, seed, embedding, x, v, train, val, config, samples, helpers):
    folder = OUT / 'experiments' / f'{name}_{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'result.json').is_file():
        return read_json(folder / 'result.json')
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    description, expectation = EXPERIMENTS[name]
    write_json(folder / 'expectation.json', {'architecture': description, 'seed': seed, 'expectation': expectation})
    print(f'{name} seed {seed} · {expectation}', flush=True)
    classifier = name in ('B', 'C', 'E')
    model = build_model(name, embedding, x.shape[1])
    summary = []
    model.summary(print_fn=summary.append, line_length=105)
    (folder / 'model_summary.txt').write_text('\n'.join(summary) + '\n', encoding='utf-8')
    write_json(folder / 'model_config.json', json.loads(model.to_json()))
    initial = hashlib.sha256()
    for array in model.get_weights():
        initial.update(array.tobytes())
    if name != 'A':
        validate_embeddings(model, embedding, x[:1])
    if classifier:
        y, vy = [np.eye(8, dtype=np.float32)[np.searchsorted(RATINGS, split['ratings'])] for split in (train, val)]
    else:
        y, vy = [split['ratings'][:, None].astype(np.float32) for split in (train, val)]
    loss = ordinal_loss if name in ('B', 'C') else 'categorical_crossentropy' if classifier else 'mean_absolute_error'
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=3e-4, clipnorm=1.0), loss=loss, jit_compile=False)
    weights = folder / 'best.weights.h5'
    callbacks = [
        ValidationStars(v, val['ratings'], vy, val['stats'], config['training_median'], classifier),
        keras.callbacks.ModelCheckpoint(weights, save_weights_only=True, monitor='val_star_mae', mode='min', save_best_only=True),
        keras.callbacks.EarlyStopping(monitor='val_star_mae', mode='min', patience=5, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor='val_star_mae', mode='min', patience=2, factor=.5, min_lr=1e-5),
        keras.callbacks.CSVLogger(folder / 'history.csv'),
        keras.callbacks.TerminateOnNaN(), EpochProgress(),
    ]
    batches = ShuffledBatches(x, y, seed)
    before = time.perf_counter()
    history = model.fit(batches, epochs=EPOCHS, shuffle=False, verbose=0, callbacks=callbacks)
    elapsed = time.perf_counter() - before
    assert np.isfinite(history.history['loss']).all()
    model.load_weights(weights)
    nonempty = val['stats'][:, 0] > 0
    outputs = np.zeros((len(nonempty), model.output_shape[1]), dtype=np.float32)
    outputs[nonempty] = predict(inference_function(model), v[nonempty])
    scores = decode_with_fallback(outputs, classifier, val['stats'], config['training_median'])
    results = measure(val['ratings'], scores, detailed=True)
    np.testing.assert_allclose(results['mae'], min(history.history['val_star_mae']), atol=1e-10)
    if name != 'A':
        trained_vectors = model.get_layer('word2vec').get_weights()[0]
        assert not np.array_equal(trained_vectors[2:], embedding[2:])
        np.testing.assert_array_equal(trained_vectors[0], embedding[0])
    np.save(folder / 'validation_outputs.npy', outputs)
    checkpoint = folder / 'checkpoint.keras'
    clean_model = build_model(name, embedding, x.shape[1])
    clean_model.set_weights(model.get_weights())
    clean_model.save(checkpoint)
    np.testing.assert_allclose(clean_model(batch_inputs(v, slice(0, 3))), outputs[:3], atol=1e-6)
    before_logs = len(helpers['results'])
    helpers['log_experiment'](f'{name}_{seed}', description, expectation, clean_model, history, elapsed,
                              validation_integer_mae=results['mae'])
    assert len(helpers['results']) == before_logs + 1
    write_json(folder / 'notebook_experiment_log.json', helpers['results'][-1])
    result = dict(name=name, seed=seed, description=description, expectation=expectation, **results,
                  initial_weights_sha256=initial.hexdigest(), epochs=len(history.epoch),
                  best_epoch=int(np.argmin(history.history['val_star_mae'])) + 1,
                  parameters=model.count_params(), trainable_parameters=int(sum(np.prod(w.shape) for w in model.trainable_weights)),
                  checkpoint=str(checkpoint.relative_to(OUT)), bytes=checkpoint.stat().st_size, train_seconds=elapsed,
                  **benchmark(checkpoint, samples, config))
    write_json(folder / 'result.json', result)
    weights.unlink()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--models', nargs='+', choices=list(EXPERIMENTS), default=['B', 'E', 'A', 'C', 'D'])
    args = parser.parse_args()
    configure_tensorflow()
    write_json(OUT / 'training_protocol.json', {
        'planned_seeds': list(SEEDS), 'models': EXPERIMENTS, 'max_epochs': EPOCHS,
        'selection': 'Rank architectures by mean validation integer MAE. Among architectures less than 0.01 stars above the minimum, prefer lower median single-review CPU inference latency, then smaller average checkpoint. Deploy lowest validation MAE checkpoint within the chosen architecture.',
        'validation': 'Fixed manifest, MAE after rounding half up. Early stopping patience 5. LR factor 0.5 and patience 2, minimum 1e-5.',
        'optimizer': 'Adam, learning rate 3e-4, clipnorm=1', 'batch_size': BATCH,
        'prefit_input_policy': {'min_tokens': 5, 'max_unknown_token_fraction': .5},
        'classifier_initial_mass_threshold': .6, 'regression_interval_quantile': .8,
        'large_error': 'absolute integer error >= 4 stars',
        'latency': 'WSL CPU, 20 warmups and identical 100 validation reviews in manifest order, batch size 1; preprocessing separately.',
        'environment': {'platform': platform.platform(), 'python': platform.python_version(),
                        'tensorflow': tf.__version__, 'keras': keras.__version__, 'numpy': np.__version__,
                        'sklearn': sklearn.__version__, 'gpu': [tf.config.experimental.get_device_details(x)
                                                              for x in tf.config.list_physical_devices('GPU')]}})
    dependencies = sorted({f'{d.metadata["Name"]}=={d.version}' for d in distributions()}, key=str.lower)
    (OUT / 'requirements-training-lock.txt').write_text('\n'.join(dependencies) + '\n', encoding='utf-8')
    train, val = [load_split(split) for split in ('train', 'validation')]
    base = read_json(OUT / 'rating_preprocessing_base.json')
    paths = read_json(OUT / 'rating_split_audit.json')['files']['validation'][:100]
    samples = [(ROOT / 'dataset' / path).read_text(encoding='utf-8') for path in paths]
    embedding = np.load(OUT / 'embedding_matrix.npy')
    helpers = notebook_helper('log_experiment')
    for seed in args.seeds:
        for name in args.models:
            config = dict(base, representation='tfidf' if name == 'A' else 'word2vec')
            x, v = train['x'], val['x']
            if name == 'A':
                config['tfidf'] = read_json(OUT / 'tfidf.json')
                x, v = [load_npz(OUT / f'{split}_tfidf.npz') for split in ('train', 'validation')]
            try:
                run(name, seed, embedding, x, v, train, val, config, samples, helpers)
            except Exception as error:
                folder = OUT / 'experiments' / f'{name}_{seed}'
                folder.mkdir(parents=True, exist_ok=True)
                write_json(folder / f'failed_{time.time_ns()}.json', {'type': type(error).__name__, 'error': str(error)})
                raise


if __name__ == '__main__':
    main()
