import csv
import json
import os
import platform
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

os.environ['KERAS_BACKEND'] = 'tensorflow'

import keras
import matplotlib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss, precision_score, recall_score, roc_auc_score

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sentiment_app.models import build_model

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'sentiment_artifacts'
SEED = 42
BATCH = 64
EPOCHS = 20
RUNS = {
    'bilstm': ('bilstm', 'trainable', 'Word2Vec + BiLSTM (64 per direction)',
               'Sequence context and fine-tuning should improve validation F1; recurrence will cost latency.'),
    'average': ('average', 'trainable', 'Word2Vec + masked mean + MLP',
                'The order-insensitive baseline should be fastest and should miss some contextual sentiment cues.'),
    'textcnn': ('textcnn', 'trainable', 'Word2Vec + parallel Conv1D (3, 5, 7)',
                'Local patterns should capture short negations and perform between mean pooling and recurrence.'),
    'bilstm_random': ('bilstm', 'random', 'Random embedding + BiLSTM',
                      'Learning word representations from 20,000 reviews should converge more slowly.'),
    'bilstm_frozen': ('bilstm', 'frozen', 'Frozen Word2Vec + BiLSTM',
                      'Frozen representations should be competitive; trainable embeddings may adapt better to polarity.'),
}


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def read_split(name):
    with np.load(OUT / f'{name}.npz') as arrays:
        return arrays['x'], arrays['y']


def metrics(y, scores):
    predictions = scores >= 0.5
    return {
        'accuracy': accuracy_score(y, predictions),
        'precision': precision_score(y, predictions, zero_division=0),
        'recall': recall_score(y, predictions, zero_division=0),
        'f1': f1_score(y, predictions, zero_division=0),
        'macro_f1': f1_score(y, predictions, average='macro', zero_division=0),
        'roc_auc': roc_auc_score(y, scores),
        'binary_cross_entropy': log_loss(y, scores, labels=[0, 1]),
        'confusion_matrix': confusion_matrix(y, predictions, labels=[0, 1]).tolist(),
    }


def compile_model(model):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=3e-4), loss='binary_crossentropy',
        metrics=[keras.metrics.BinaryAccuracy(name='accuracy'), keras.metrics.AUC(name='auc'),
                 keras.metrics.Precision(name='precision'), keras.metrics.Recall(name='recall')],
        jit_compile=False,
    )


def configure_tensorflow():
    if os.environ.get('SENTIMENT_CPU_ONLY') == '1':
        tf.config.set_visible_devices([], 'GPU')
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    devices = tf.config.list_physical_devices('GPU') if os.environ.get('SENTIMENT_CPU_ONLY') != '1' else []
    for device in devices:
        tf.config.experimental.set_memory_growth(device, True)
    gpu_info = [tf.config.experimental.get_device_details(device) for device in devices]
    print(f'TensorFlow {tf.__version__}, Keras {keras.__version__}, GPU: {gpu_info}', flush=True)
    return {'platform': platform.platform(), 'python': platform.python_version(),
            'tensorflow': tf.__version__, 'keras': keras.__version__, 'numpy': np.__version__,
            'gpu': gpu_info, 'seed': SEED, 'pythonhashseed': os.environ.get('PYTHONHASHSEED'),
            'batch_size': BATCH, 'max_epochs': EPOCHS, 'jit_compile': False,
            'learning_rate': 0.0003, 'early_stopping_patience': 3, 'reduce_lr_patience': 2}


class StopWhenMemorized(keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        if logs and logs['accuracy'] >= 0.98:
            self.model.stop_training = True


def sanity_probe(embedding, train_x, train_y):
    path = OUT / 'sanity_probe.json'
    if path.exists():
        return
    keras.utils.set_random_seed(SEED)
    indices = np.concatenate([np.flatnonzero(train_y[:, 0] == label)[:16] for label in (0, 1)])
    model = build_model('bilstm', embedding)
    mask = model.get_layer('word2vec').compute_mask(train_x[indices])
    np.testing.assert_array_equal(mask.numpy(), train_x[indices] != 0)
    assert model.get_layer('spatial_dropout').compute_mask(train_x[indices], mask) is mask
    compile_model(model)
    run = model.fit(train_x[indices], train_y[indices], batch_size=16, epochs=60, verbose=0,
                    callbacks=[StopWhenMemorized(), keras.callbacks.TerminateOnNaN()])
    check = model.evaluate(train_x[indices], train_y[indices], verbose=0, return_dict=True)
    if check['accuracy'] < 0.98 or not np.isfinite(check['loss']):
        raise RuntimeError(f'Small-subset memorization failed: {check}')
    write_json(path, {'reviews': len(indices), 'epochs': len(run.history['loss']),
                      'first_loss': run.history['loss'][0], 'restored_training_metrics': check,
                      'embedding_mask_verified': True})
    print(f'Memorization check passed: {check}', flush=True)
    keras.backend.clear_session()


def notebook_helpers():
    notebook = json.loads((ROOT / 'docs' / 'kazus_6_review_star_rating.ipynb').read_text(encoding='utf-8'))
    helpers = next(''.join(cell['source']) for cell in notebook['cells']
                   if cell['cell_type'] == 'code' and 'def log_experiment(' in ''.join(cell['source']))
    namespace = {'np': np, 'pd': pd, 'plt': plt, 'time': time, 'os': os, 'tempfile': tempfile}
    exec(compile(helpers, 'notebook experiment helpers', 'exec'), namespace)
    return namespace


class EpochProgress(keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        print(f'Epoch {epoch + 1}: ' + ', '.join(f'{key}={value:.5f}' for key, value in (logs or {}).items()), flush=True)


def run_experiment(name, spec, embedding, train_x, train_y, val_x, val_y, helpers, coverage):
    folder = OUT / 'experiments' / name
    folder.mkdir(parents=True, exist_ok=True)
    result_path = folder / 'result.json'
    if result_path.exists():
        return json.loads(result_path.read_text(encoding='utf-8'))
    architecture, mode, description, expectation = spec
    checkpoint = folder / f'best_{name}.keras'
    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED)
    model = build_model(architecture, embedding, mode=mode)
    summary = []
    model.summary(print_fn=summary.append, line_length=105)
    (folder / 'model_summary.txt').write_text('\n'.join(summary) + '\n', encoding='utf-8')
    compile_model(model)
    callbacks = [
        keras.callbacks.ModelCheckpoint(checkpoint, monitor='val_loss', save_best_only=True),
        keras.callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-5),
        keras.callbacks.CSVLogger(folder / f'{name}_history.csv'),
        keras.callbacks.TerminateOnNaN(), EpochProgress(),
    ]
    print(f'Fitting {name}: {description}. Expected: {expectation}', flush=True)
    start = time.perf_counter()
    history = model.fit(train_x, train_y, validation_data=(val_x, val_y), epochs=EPOCHS,
                        batch_size=BATCH, shuffle=True, callbacks=callbacks, verbose=0)
    train_seconds = time.perf_counter() - start
    if not np.isfinite(history.history['loss']).all() or not np.isfinite(history.history['val_loss']).all():
        raise RuntimeError(f'{name} produced non-finite loss')
    model = keras.models.load_model(checkpoint, compile=False)
    scores = model.predict(val_x, batch_size=BATCH, verbose=0).ravel()
    if not np.isfinite(scores).all() or np.ptp(scores) < 1e-5:
        raise RuntimeError(f'{name} produced non-finite or constant validation predictions')
    if architecture == 'textcnn':
        restored = keras.models.load_model(checkpoint, compile=False)
        np.testing.assert_allclose(model(val_x[:3], training=False), restored(val_x[:3], training=False), atol=1e-6)
        np.testing.assert_allclose(restored(np.zeros((1, val_x.shape[1]), dtype=np.float32), training=False),
                                   restored.get_layer('positive_score')(restored.get_layer('dense_relu')(
                                       np.zeros((1, 384), dtype=np.float32))), atol=1e-6)
    if name == 'bilstm':
        trained = model.get_layer('word2vec').get_weights()[0]
        assert np.any(trained[2:] != embedding[2:])
        np.testing.assert_array_equal(trained[0], embedding[0])
    np.save(folder / 'validation_scores.npy', scores)
    helper_history = SimpleNamespace(history={k: v for k, v in history.history.items() if k != 'learning_rate'})
    helpers['model_size_kb'] = lambda _: round(checkpoint.stat().st_size / 1024, 1)
    latency = helpers['predict_latency_ms'](model, val_x[0])
    helpers['log_experiment'](name, description, expectation, model, helper_history, train_seconds,
                              latency_ms=latency, embedding_coverage=coverage)
    historical = helpers['results'][-1]
    helpers['plot_history'](helper_history, title=name)
    plt.gcf().savefig(folder / 'learning_curves.png', dpi=140, bbox_inches='tight')
    plt.close('all')
    result = {
        'name': name, 'architecture': architecture, 'embedding_mode': mode, 'description': description,
        'expectation': expectation, 'checkpoint': str(checkpoint.relative_to(OUT)),
        'parameters': model.count_params(), 'trainable_parameters': sum(np.prod(w.shape).item() for w in model.trainable_weights),
        'checkpoint_bytes': checkpoint.stat().st_size, 'latency_ms': latency, 'training_seconds': train_seconds,
        'epochs': len(history.history['loss']), 'best_epoch': int(np.argmin(history.history['val_loss'])) + 1,
        'validation': metrics(val_y.ravel(), scores), 'historical_extrema': historical,
        'training_embedding_coverage': coverage,
    }
    write_json(result_path, result)
    print(f'{name} restored validation metrics: {result["validation"]}', flush=True)
    return result


def write_comparison(results):
    if not results:
        return
    fields = ['name', 'description', 'expectation', 'parameters', 'trainable_parameters', 'checkpoint_bytes',
              'epochs', 'best_epoch', 'training_seconds', 'latency_ms', 'training_embedding_coverage']
    quality = ['accuracy', 'f1', 'macro_f1', 'precision', 'recall', 'roc_auc', 'binary_cross_entropy']
    with (OUT / 'experiment_comparison.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=fields + [f'validation_{key}' for key in quality])
        writer.writeheader()
        for result in results:
            writer.writerow({**{key: result[key] for key in fields},
                             **{f'validation_{key}': result['validation'][key] for key in quality}})
    fig, axis = plt.subplots(figsize=(8, 5))
    for item in results:
        axis.scatter(item['latency_ms'], item['validation']['f1'], label=item['name'])
    axis.set(xlabel='Single-review inference latency (ms)', ylabel='Validation F1', title='Restored validation checkpoints')
    axis.legend()
    fig.tight_layout()
    fig.savefig(OUT / 'validation_comparison.png', dpi=160)
    plt.close(fig)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--experiments', nargs='+', choices=RUNS, default=list(RUNS))
    args = parser.parse_args()
    environment = configure_tensorflow()
    write_json(OUT / 'training_environment.json', environment)
    write_json(OUT / 'experiment_expectations.json', {key: spec[-1] for key, spec in RUNS.items()})
    embedding = np.load(OUT / 'embedding_matrix.npy')
    train_x, train_y = read_split('train')
    val_x, val_y = read_split('validation')
    audit = json.loads((OUT / 'split_audit.json').read_text(encoding='utf-8'))
    coverage = 1 - audit['split_statistics']['train']['oov_token_rate']
    sanity_probe(embedding, train_x, train_y)
    helpers = notebook_helpers()
    for name in args.experiments:
        run_experiment(name, RUNS[name], embedding, train_x, train_y, val_x, val_y, helpers, coverage)
        rows = [json.loads(path.read_text(encoding='utf-8')) for path in sorted((OUT / 'experiments').glob('*/result.json'))]
        write_comparison(rows)


if __name__ == '__main__':
    main()
