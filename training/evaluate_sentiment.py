import csv
import hashlib
import json
import shutil
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from shared.tokenizer import clean, encode_tokens, review_tokens
from training.train_sentiment import OUT, ROOT, RUNS, BATCH, configure_tensorflow, keras, metrics, plt, write_json
from docs.sentiment_diagrams import architecture_diagram, product_diagram

DATASET = ROOT / 'dataset'
DEPLOYMENT = OUT / 'deployment'


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha256(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def choose_model(results):
    highest_f1 = max(run['validation']['f1'] for run in results)
    close = [run for run in results if highest_f1 - run['validation']['f1'] <= 0.0025]
    highest_accuracy = max(run['validation']['accuracy'] for run in close)
    competitive = [run for run in close if highest_accuracy - run['validation']['accuracy'] <= 0.0025]
    return min(competitive, key=lambda run: (run['validation']['binary_cross_entropy'],
                                              run['latency_ms'], run['checkpoint_bytes']))


def confidence_stats(labels, scores, stats, quality, band):
    word_count, known = stats[:, 2], stats[:, 3]
    unknown = np.divide(word_count - known, word_count, out=np.ones(len(known)), where=word_count > 0)
    valid = (known >= quality['min_known_word_tokens']) & (unknown <= quality['max_unknown_word_fraction'])
    decisive = valid & ((scores < band['lower']) | (scores > band['upper']))
    return {'coverage': float(decisive.mean()), 'valid_fraction': float(valid.mean()),
            'selective_accuracy': float(np.mean((scores[decisive] >= 0.5) == labels[decisive])) if decisive.any() else None,
            'decisive': int(decisive.sum()), 'invalid': int((~valid).sum()), 'uncertain': int((valid & ~decisive).sum())}


def tune_confidence(config, labels, scores, stats):
    starting = {'input_quality': config['input_quality'].copy(), 'uncertainty': config['uncertainty'].copy()}
    trials = []
    for known, unknown, lower in product((5, 8, 12), (0.50, 0.35, 0.20), (0.30, 0.35, 0.40, 0.45)):
        quality = {**starting['input_quality'], 'min_known_word_tokens': known, 'max_unknown_word_fraction': unknown}
        band = {'lower': lower, 'upper': round(1 - lower, 2)}
        trials.append({'input_quality': quality, 'uncertainty': band,
                       **confidence_stats(labels, scores, stats, quality, band)})
    eligible = [row for row in trials if row['coverage'] >= 0.80]
    if not eligible:
        eligible = trials
    best = max(eligible, key=lambda row: (row['selective_accuracy'] or 0, row['coverage'],
                                          row['input_quality'] == starting['input_quality'],
                                          row['uncertainty'] == starting['uncertainty']))
    config.update(input_quality=best['input_quality'], uncertainty=best['uncertainty'])
    baseline = confidence_stats(labels, scores, stats, starting['input_quality'], starting['uncertainty'])
    return {'starting_rules': {**starting, **baseline}, 'selected_rules': best,
            'minimum_validation_coverage': 0.80, 'searched': trials}


def cohort(labels, scores, where):
    count = int(where.sum())
    correct = int(np.sum((scores[where] >= 0.5) == labels[where]))
    return {'count': count, 'correct': correct, 'accuracy': correct / count if count else None,
            'error_rate': (count - correct) / count if count else None}


def evaluate_test(model, config, audit):
    predictions_path = OUT / 'test_predictions.csv'
    paths = audit['split_paths']['test']
    with np.load(OUT / 'test.npz') as data:
        features, labels, ratings, stats = data['x'], data['y'].ravel(), data['ratings'], data['stats']
    if predictions_path.exists():
        with predictions_path.open(newline='', encoding='utf-8') as file:
            rows = list(csv.DictReader(file))
        if [row['path'] for row in rows] != paths:
            raise ValueError('Saved predictions do not match the test split')
        scores = np.asarray([float(row['positive_score']) for row in rows], dtype=np.float32)
    else:
        print(f'Evaluating final checkpoint once on {len(labels):,} official reviews', flush=True)
        scores = model.predict(features, batch_size=BATCH, verbose=0).ravel()
    assert np.isfinite(scores).all() and len(scores) == len(labels) == 25000

    majority = int(int(audit['split_statistics']['train']['classes']['1']) >= int(audit['split_statistics']['train']['classes']['0']))
    baseline = np.full_like(labels, majority)
    length, oov = stats[:, 0], stats[:, 1]
    oov_rate = np.divide(oov, length, out=np.zeros(len(length)), where=length > 0)
    errors = np.flatnonzero((scores >= 0.5) != labels)
    errors = errors[np.argsort(-np.abs(scores[errors] - 0.5), kind='stable')[:10]]
    errors_list = [{'path': paths[i], 'rating': int(ratings[i]), 'label': int(labels[i]),
                    'score': float(scores[i]), 'length': int(length[i]), 'oov_rate': float(oov_rate[i]),
                    'truncated': bool(length[i] > 512)} for i in errors]

    if not predictions_path.exists():
        with TemporaryDirectory(dir=OUT, prefix='test_predictions_') as temporary:
            pending = Path(temporary) / predictions_path.name
            with pending.open('w', newline='', encoding='utf-8') as file:
                writer = csv.writer(file)
                writer.writerow(['path', 'rating', 'label', 'positive_score', 'token_count', 'oov_rate', 'truncated'])
                writer.writerows((paths[i], int(ratings[i]), int(labels[i]), float(scores[i]), int(length[i]),
                                  float(oov_rate[i]), int(length[i] > 512)) for i in range(len(labels)))
            pending.replace(predictions_path)
    test = {
        **metrics(labels, scores),
        'class_support': {str(i): int(np.sum(labels == i)) for i in (0, 1)},
        'majority_baseline': {'label': majority, 'accuracy': accuracy_score(labels, baseline),
                              'macro_f1': f1_score(labels, baseline, average='macro', zero_division=0)},
        'by_rating': {str(i): {**cohort(labels, scores, ratings == i),
                              'median_tokens': float(np.median(length[ratings == i])),
                              'p90_tokens': float(np.percentile(length[ratings == i], 90))}
                      for i in (1, 2, 3, 4, 7, 8, 9, 10)},
        'by_length': {name: cohort(labels, scores, group) for name, group in {
            '0–128': length <= 128, '129–256': (length > 128) & (length <= 256),
            '257–512': (length > 256) & (length <= 512), 'over 512': length > 512,
        }.items()},
        'by_oov_rate': {name: cohort(labels, scores, group) for name, group in {
            '0%': oov_rate == 0, '0–1%': (oov_rate > 0) & (oov_rate <= 0.01),
            '1–5%': (oov_rate > 0.01) & (oov_rate <= 0.05), 'over 5%': oov_rate > 0.05,
        }.items()},
        'input_statistics': {'empty': int((length == 0).sum()), 'truncated': int((length > 512).sum()),
                             'original_length_percentiles': np.percentile(length, [50, 90, 95, 99]).tolist(),
                             'oov_token_rate': float(oov.sum() / length.sum()),
                             'padding_fraction': float(1 - np.minimum(length, 512).sum() / features.size)},
        'confidence_policy': confidence_stats(labels, scores, stats, config['input_quality'], config['uncertainty']),
        'validation_overlap': {
            'count': len(audit['heldout_overlap_paths']['test']),
            'sensitivity_excluding_overlaps': cohort(labels, scores, ~np.isin(paths, audit['heldout_overlap_paths']['test'])),
        },
        'movie_overlap': {
            'ids': list(audit['train_test_movie_overlap']),
            'sensitivity_excluding_overlaps': cohort(labels, scores, ~np.isin(paths, [
                path for groups in audit['train_test_movie_overlap'].values() for path in groups['test']
            ])),
        },
        'highest_confidence_errors': errors_list,
    }
    return test, features, scores


def encode(text, config):
    tokens = review_tokens(clean(text))
    features, stats = encode_tokens(tokens, config['word_to_id'], config['sequence_length'])
    return tokens, features, stats


def evaluate_original_examples(model, config):
    examples = load_json(ROOT / 'docs' / 'sentiment_review_examples.json')
    encodings = [encode(review['text'], config) for review in examples]
    features = np.stack([item[1] for item in encodings])
    scores = model(features, training=False).numpy().ravel()
    for review, score in zip(examples, scores):
        review['score'] = float(score)
        review['binary_prediction'] = int(score >= 0.5)
        band = config['uncertainty']
        review['ui_result'] = ('uncertain' if band['lower'] <= score <= band['upper'] else
                               config['class_mapping'][str(review['binary_prediction'])])
    labeled = [item for item in examples if item['label'] is not None]
    return {'authorship': 'AI-written fictional reviews prepared independently of IMDb for this experiment',
            'labeled': len(labeled), 'neutral': len(examples) - len(labeled),
            'labeled_accuracy': sum(item['label'] == item['binary_prediction'] for item in labeled) / len(labeled),
            'examples': examples}


def save_fixtures(config, audit, features, scores):
    paths = audit['split_paths']['test']
    examples = []
    for checked, start in ((lambda s: '<br' in s and '&' in s, 0),
                           (lambda s: any(ord(c) > 127 for c in s), 12500),
                           (lambda s: '?' in s and '!' in s, 1000)):
        for i in range(start, min(start + 300, len(paths))):
            raw = (DATASET / paths[i]).read_text(encoding='utf-8')
            if checked(raw) and paths[i] not in {record['path'] for record in examples}:
                tokens, actual, _ = encode(raw, config)
                np.testing.assert_array_equal(features[i], actual)
                examples.append({'path': paths[i], 'raw_text': raw, 'tokens': tokens,
                                 'input_ids': actual.astype(int).tolist(), 'expected_score': float(scores[i])})
                break
    assert len(examples) == 3
    unicode_text = 'This movie wasn\u2019t good!<br />I liked the actors &amp; the music. Caf\u00e9 scenes were fine.'
    tokens, features, _ = encode(unicode_text, config)
    assert "wasn't" in tokens and 'caf\u00e9' in tokens and '!' in tokens and 'br' not in tokens
    write_json(DEPLOYMENT / 'golden_examples.json', {'heldout': examples, 'unicode_html_punctuation': {
        'raw_text': unicode_text, 'tokens': tokens, 'input_ids': features.astype(int).tolist(),
    }})


def main():
    configure_tensorflow()
    DEPLOYMENT.mkdir(exist_ok=True)
    audit = load_json(OUT / 'split_audit.json')
    config = load_json(OUT / 'preprocessing.json')
    results = [load_json(OUT / 'experiments' / name / 'result.json') for name in RUNS]
    selection_path = OUT / 'model_selection.json'
    if selection_path.exists():
        selection = load_json(selection_path)
        chosen = next(row for row in results if row['name'] == selection['selected'])
        if selection['checkpoint_sha256'] != sha256(OUT / chosen['checkpoint']):
            raise ValueError('The selected checkpoint changed after model selection')
        config.update(**{key: selection['confidence']['selected_rules'][key] for key in ('input_quality', 'uncertainty')})
    else:
        selected = choose_model(results)
        val_scores = np.load(OUT / 'experiments' / selected['name'] / 'validation_scores.npy')
        with np.load(OUT / 'validation.npz') as val:
            y_val = val['y'].ravel()
            confidence = tune_confidence(config, y_val, val_scores, val['stats'])
        majority = int(int(audit['split_statistics']['train']['classes']['1']) >= int(audit['split_statistics']['train']['classes']['0']))
        baseline = np.full_like(y_val, majority)
        selection = {
            'selected': selected['name'],
            'checkpoint_sha256': sha256(OUT / selected['checkpoint']),
            'rule': 'Keep models within 0.0025 of highest validation F1, then within 0.0025 of best eligible accuracy; rank by validation cross-entropy, latency, and checkpoint size.',
            'validation': selected['validation'], 'confidence': confidence,
            'validation_majority_baseline': {'label': majority, 'accuracy': accuracy_score(y_val, baseline),
                                             'macro_f1': f1_score(y_val, baseline, average='macro', zero_division=0)},
        }
        write_json(selection_path, selection)
        chosen = selected

    model = keras.models.load_model(OUT / chosen['checkpoint'], compile=False)
    model.save(DEPLOYMENT / 'model.keras')
    write_json(OUT / 'preprocessing.json', config)
    write_json(DEPLOYMENT / 'preprocessing.json', config)
    diagrams = OUT / 'diagrams'
    diagrams.mkdir(exist_ok=True)
    documented = ('average', 'bilstm', 'textcnn')
    for run in results:
        if run['name'] not in documented:
            continue
        diagram_model = model if run['name'] == chosen['name'] else keras.models.load_model(OUT / run['checkpoint'], compile=False)
        architecture_diagram(diagram_model, diagrams / f'{run["name"]}.png', run['architecture'], run['description'])
    if chosen['name'] in documented:
        shutil.copyfile(diagrams / f'{chosen["name"]}.png', DEPLOYMENT / 'architecture.png')
    else:
        architecture_diagram(model, DEPLOYMENT / 'architecture.png', chosen['architecture'], chosen['description'])
    product_diagram(diagrams / 'product_flow.png')
    test, features, scores = evaluate_test(model, config, audit)
    write_json(OUT / 'test_evaluation.json', test)
    save_fixtures(config, audit, features, scores)
    write_json(OUT / 'independent_review_results.json', evaluate_original_examples(model, config))
    write_json(DEPLOYMENT / 'model_card.json', {'description': chosen['description'], 'model': chosen['name'],
               'test_accuracy': test['accuracy'], 'training_reviews': audit['split_statistics']['train']['count'],
               'architecture_alt': f'{chosen["description"]} layer diagram with input and output shapes and parameter counts'})
    plt.figure(figsize=(5, 4))
    matrix = np.asarray(test['confusion_matrix'])
    plt.imshow(matrix, cmap='Greens')
    for (row, column), value in np.ndenumerate(matrix):
        plt.text(column, row, f'{value:,}', ha='center', va='center', color='white' if value > matrix.max() / 2 else '#243c32')
    plt.xticks([0, 1], ['Negative', 'Positive'])
    plt.yticks([0, 1], ['Negative', 'Positive'])
    plt.xlabel('Predicted class')
    plt.ylabel('Actual class')
    plt.tight_layout()
    plt.savefig(OUT / 'test_confusion_matrix.png', dpi=160)
    plt.close()
    print(f'Selected {chosen["name"]} on validation. Test accuracy {test["accuracy"]:.4f}, F1 {test["f1"]:.4f}.', flush=True)


if __name__ == '__main__':
    main()
