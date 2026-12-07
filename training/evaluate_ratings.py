import hashlib
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import keras
import numpy as np
import pandas as pd

from rating_app.inference import inference_function
from rating_app.preprocessing import prepare_text, quality_mask, round_stars, tfidf_features, tokenize_review, within_one_mass
from training.train_ratings import (EXPERIMENTS, OUT, ROOT, SEEDS, configure_tensorflow, decode_with_fallback,
                           load_split, measure, predict, read_json, write_json)


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def baselines(stars, config):
    return {f'training_{name}': {'constant': config[f'training_{name}'],
                                 **measure(stars, np.full(len(stars), config[f'training_{name}']))}
            for name in ('mean', 'median')}


def benchmark_checkpoints(runs, config):
    """Interleave the same CPU workload so clock changes affect every model."""
    audit = read_json(OUT / 'rating_split_audit.json')
    reviews = [(ROOT / 'dataset' / path).read_text(encoding='utf-8')
               for path in audit['files']['validation'][:100]]
    configs = {'word2vec': dict(config, representation='word2vec'),
               'tfidf': dict(config, representation='tfidf', tfidf=read_json(OUT / 'tfidf.json'))}
    configs['tfidf']['tfidf']['idf'] = np.asarray(configs['tfidf']['tfidf']['idf'], dtype=np.float32)
    representatives = [configs['tfidf' if run['name'] == 'A' else 'word2vec'] for run in runs]
    forwards = [inference_function(keras.models.load_model(OUT / run['checkpoint'], compile=False)) for run in runs]
    for forward, representation in zip(forwards, representatives):
        x = prepare_text(reviews[0], representation)[0][None, :]
        for _ in range(20):
            forward(x).numpy()
    rng = np.random.default_rng(42)
    samples = np.zeros((len(runs), len(reviews), 2))
    for j, review in enumerate(reviews):
        for i in rng.permutation(len(runs)):
            before = time.perf_counter()
            x = prepare_text(review, representatives[i])[0][None, :]
            start = time.perf_counter()
            forwards[i](x).numpy()
            end = time.perf_counter()
            samples[i, j] = [(start - before) * 1000, (end - start) * 1000]
    summaries = {}
    for i, run in enumerate(runs):
        timing = {f'{kind}_{stat}_ms': float(value) for k, kind in enumerate(('preprocessing', 'predict'))
                  for stat, value in zip(('median', 'p95'), np.percentile(samples[i, :, k], [50, 95]))}
        run.update(timing)
        summaries[f"{run['name']}_{run['seed']}"] = timing
    write_json(OUT / 'rating_latency_interleaved.json',
               {'repeat_count': len(reviews), 'warmup_count': 20, 'model_order_seed': 42, 'runs': summaries})


def calibrate(outputs, scores, validation, config):
    eligible = quality_mask(validation['stats'], config['input_quality'])
    predictions = round_stars(scores)
    errors = np.abs(predictions - validation['ratings'])
    summary = {'input_coverage': float(eligible.mean()), 'covered': int(eligible.sum()),
               'all_review_count': len(scores), 'quality_policy': config['input_quality'],
               'threshold_rationale': 'Retained the prespecified 5-token and 50%-OOV gates after validation coverage checks.'}
    if config['classifier']:
        mass = within_one_mass(outputs, predictions)
        bands = np.linspace(0, 1, 6)
        bins = []
        for i, (low, high) in enumerate(zip(bands, bands[1:])):
            selected = eligible & (mass >= low) & ((mass < high) if i < 4 else (mass <= high + 1e-6))
            if selected.any():
                bins.append(dict(low=float(low), high=float(high), count=int(selected.sum()),
                                 average_mass=float(mass[selected].mean()),
                                 observed_within_one=float(np.mean(errors[selected] <= 1))))
        confident = eligible & (mass >= .6)
        summary.update(kind='within_one_mass', low_confidence_threshold=.6, reliability_bins=bins,
                       warning_fraction_among_eligible=float(np.mean(mass[eligible] < .6)),
                       within_one_among_confident=float(np.mean(errors[confident] <= 1)) if confident.any() else None)
    else:
        radius = float(np.quantile(np.abs(scores[eligible] - validation['ratings'][eligible]), .8, method='higher'))
        low_bound, high_bound = np.clip(scores - radius, 1, 10), np.clip(scores + radius, 1, 10)
        covered = (validation['ratings'] >= low_bound) & (validation['ratings'] <= high_bound)
        summary.update(kind='validation_residual_interval', quantile=.8, absolute_error_radius=radius,
                       application_warning='Warn if the approximate interval spans more than two stars.',
                       observed_interval_coverage=float(covered[eligible].mean()),
                       average_interval_width=float((high_bound[eligible] - low_bound[eligible]).mean()),
                       # The fixed radius is wider than two stars, so it cannot separate confident from
                       # unsure suggestions. The share of validation reviews within one star, per suggested
                       # star, can: errors are small near 1 and 10 and large in the middle.
                       low_confidence_threshold=.6,
                       within_one_by_star={str(s): float(np.mean(errors[eligible & (predictions == s)] <= 1))
                                           for s in range(1, 11) if (eligible & (predictions == s)).any()})
    return summary


def lock_selection():
    if (OUT / 'rating_selection.json').exists():
        return read_json(OUT / 'rating_selection.json')
    runs = [read_json(OUT / 'experiments' / f'{name}_{seed}' / 'result.json')
            for name in EXPERIMENTS for seed in SEEDS]
    base = read_json(OUT / 'rating_preprocessing_base.json')
    benchmark_checkpoints(runs, base)
    pd.DataFrame(runs).drop(columns=['matrix', 'per_rating']).to_csv(OUT / 'rating_experiments.csv', index=False)
    metrics = ('mae', 'rmse', 'within_one', 'exact_accuracy', 'large_error_rate', 'continuous_mae',
               'predict_median_ms', 'predict_p95_ms', 'preprocessing_median_ms', 'preprocessing_p95_ms',
               'parameters', 'trainable_parameters', 'bytes', 'train_seconds')
    groups = {name: [r for r in runs if r['name'] == name] for name in EXPERIMENTS}
    comparison = [{'name': name, 'description': EXPERIMENTS[name][0],
                   **{key: float(np.mean([r[key] for r in items])) for key in metrics},
                   'mae_sd': float(np.std([r['mae'] for r in items], ddof=1)),
                   'predict_median_across_seeds_ms': float(np.median([r['predict_median_ms'] for r in items]))}
                  for name, items in groups.items()]
    pd.DataFrame(comparison).sort_values('mae').to_csv(OUT / 'rating_architectures.csv', index=False)
    minimum = min(r['mae'] for r in comparison)
    eligible = [r for r in comparison if r['mae'] - minimum < .01]
    winner = min(eligible, key=lambda r: (r['predict_median_across_seeds_ms'], r['bytes'], r['name']))
    best = min(groups[winner['name']], key=lambda r: (r['mae'], r['seed']))
    checks = []
    for b, e in zip(groups['B'], groups['E']):
        assert b['initial_weights_sha256'] == e['initial_weights_sha256'] and b['seed'] == e['seed']
        checks.append({'seed': b['seed'], 'initial_weights_sha256': b['initial_weights_sha256'],
                       'B_mae': b['mae'], 'E_mae': e['mae'], 'mae_difference': b['mae'] - e['mae'],
                       'B_large': b['large_error_rate'], 'E_large': e['large_error_rate'],
                       'large_error_difference': b['large_error_rate'] - e['large_error_rate']})
    research = {'paired_seeds': checks, 'difference_order': 'ordinal B minus plain CE E'}
    for key in ('mae_difference', 'large_error_difference'):
        values = [r[key] for r in checks]
        research[key] = {'mean': float(np.mean(values)), 'sample_sd': float(np.std(values, ddof=1))}
    write_json(OUT / 'ordinal_loss_research.json', research)
    is_tfidf = best['name'] == 'A'
    config = dict(base, representation='tfidf' if is_tfidf else 'word2vec',
                  classifier=best['name'] in ('B', 'C', 'E'))
    if is_tfidf:
        config['tfidf'] = read_json(OUT / 'tfidf.json')
    validation = load_split('validation')
    outputs = np.load((OUT / best['checkpoint']).with_name('validation_outputs.npy'))
    scores = decode_with_fallback(outputs, config['classifier'], validation['stats'], config['training_median'])
    policy = calibrate(outputs, scores, validation, config)
    config.update(uncertainty=policy, input_shape=[len(config['tfidf']['idf']) if is_tfidf else config['sequence_length']],
                  output_shape=[outputs.shape[1]], max_request_bytes=400000, model_name=best['description'])
    locked_config = OUT / 'rating_preprocessing_locked.json'
    write_json(locked_config, config)
    checkpoint = OUT / 'rating_model.keras'
    shutil.copyfile(OUT / best['checkpoint'], checkpoint)
    record = dict(selected=best, architectures=comparison, tie_break_pool=[r['name'] for r in eligible],
                  selection_rule=read_json(OUT / 'training_protocol.json')['selection'],
                  checkpoint_sha256=sha256(checkpoint), preprocessing_sha256=sha256(locked_config),
                  validation_baselines=baselines(validation['ratings'], config),
                  uncertainty=policy, test_predictions_used_for_selection=False)
    write_json(OUT / 'rating_selection.json', record)
    print(f'Locked {best["name"]} seed {best["seed"]}, validation MAE {best["mae"]:.5f}', flush=True)
    return record


def evaluate_test(selection):
    path = OUT / 'rating_test_metrics.json'
    if path.exists():
        return read_json(path)
    config_path = OUT / 'rating_preprocessing_locked.json'
    model_path = OUT / 'rating_model.keras'
    assert selection['checkpoint_sha256'] == sha256(model_path)
    assert selection['preprocessing_sha256'] == sha256(config_path)
    config = read_json(config_path)
    audit = read_json(OUT / 'rating_split_audit.json')
    paths = audit['files']['test']
    with np.load(ROOT / 'sentiment_artifacts' / 'test.npz') as data:
        x, stats, stars = (data[key] for key in ('x', 'stats', 'ratings'))
    assert paths == read_json(ROOT / 'sentiment_artifacts' / 'split_audit.json')['split_paths']['test']
    if config['representation'] == 'word2vec':
        for i in np.linspace(0, len(paths) - 1, 15, dtype=int):
            source = (ROOT / 'dataset' / paths[i]).read_text(encoding='utf-8')
            sample, sample_stats = prepare_text(source, config)
            np.testing.assert_array_equal(x[i], sample)
            np.testing.assert_array_equal(stats[i], sample_stats)
    else:
        # A dense 25,000 x 20,000 matrix exceeds the per-batch feature budget.
        from scipy.sparse import csr_matrix, vstack
        dataset_paths = [ROOT / 'dataset' / p for p in paths]
        vocab = config['tfidf']['vocabulary']
        idf = np.asarray(config['tfidf']['idf'], dtype=np.float32)

        def feature_row(path):
            tokens = tokenize_review(path.read_text(encoding='utf-8'))
            return csr_matrix(tfidf_features(tokens, vocab, idf)[None, :])

        with ThreadPoolExecutor(max_workers=8) as pool:
            x = vstack(list(pool.map(feature_row, dataset_paths)), format='csr')
    assert len(stars) == 25000 and all(int(Path(p).stem.split('_')[1]) == y for p, y in zip(paths, stars))
    model = keras.models.load_model(model_path, compile=False)
    nonempty = stats[:, 0] > 0
    outputs = np.zeros((len(stars), model.output_shape[1]), dtype=np.float32)
    outputs[nonempty] = predict(inference_function(model), x[nonempty])
    scores = decode_with_fallback(outputs, config['classifier'], stats, config['training_median'])
    integer = round_stars(scores)
    eligible = quality_mask(stats, config['input_quality'])
    errors = np.abs(stars - integer)
    results = measure(stars, scores, detailed=True)
    results.update(test_count=len(stars), success=results['mae'] < 2, empty_reviews=int(np.sum(~nonempty)),
                   benchmark='Official split, previously used for the binary experiment. Rating model selected before rating evaluation.',
                   predicted_5_or_6={str(r): int(np.sum(integer == r)) for r in (5, 6)},
                   train_mean_and_median_baselines=baselines(stars, config),
                   cross_polarity={'true_1_to_4_predicted_7_to_10': int(np.sum((stars <= 4) & (integer >= 7))),
                                   'true_7_to_10_predicted_1_to_4': int(np.sum((stars >= 7) & (integer <= 4)))},
                   quality_policy={'coverage': float(eligible.mean()), 'covered': int(eligible.sum()),
                                   **measure(stars[eligible], scores[eligible])},
                   test_oov_fraction=float(stats[:, 1].sum() / stats[:, 0].sum()),
                   test_truncated_fraction=float(np.mean(stats[:, 0] > 512)),
                   own_reviews={'status': 'Deferred at user request. Official test results reported in this run.'})
    sensitivity = {}
    for name, exclusions in [
        ('exclude_validation_fingerprint_matches', audit['overlap_ids']['test']),
        ('exclude_train_movie_matches', [p for movie in audit['train_test_movie_overlap'].values() for p in movie['test']]),
    ]:
        keep = ~np.isin(paths, exclusions)
        sensitivity[name] = dict(count=int(keep.sum()), **measure(stars[keep], scores[keep]))
    results['overlap_sensitivity'] = sensitivity
    frame = pd.DataFrame(dict(path=paths, rating=stars, suggested=integer, continuous=scores, abs_error=errors,
                              quality_eligible=eligible, raw_tokens=stats[:, 0], unknown_tokens=stats[:, 1]))
    frame.to_csv(OUT / 'rating_predictions.csv', index=False)
    np.save(OUT / 'rating_test_outputs.npy', outputs)
    errors_frame = frame.nlargest(10, ['abs_error'], keep='first')
    entries = []
    for row in errors_frame.itertuples(index=False):
        source = (ROOT / 'dataset' / row.path).read_text(encoding='utf-8')
        entries.append(dict(path=row.path, rating=row.rating, predicted=row.suggested, continuous=row.continuous,
                            error=row.abs_error, tokens=row.raw_tokens, unknown=row.unknown_tokens,
                            truncated=config['representation'] == 'word2vec' and row.raw_tokens > 512,
                            review=source))
    write_json(OUT / 'rating_worst_errors_raw.json', entries)
    candidates = [np.flatnonzero((stars == r) & eligible)[0] for r in (1, 4, 10)]
    examples = []
    for i in candidates:
        source = (ROOT / 'dataset' / paths[i]).read_text(encoding='utf-8')
        features, _ = prepare_text(source, config)
        expected = outputs[i]
        np.testing.assert_allclose(model(features[None, :], training=False).numpy()[0], expected, atol=1e-5)
        examples.append(dict(path=paths[i], raw_review=source, input=features.tolist(), output=expected.tolist(),
                             displayed_stars=int(integer[i]), continuous_score=float(scores[i])))
    tokenizer_fixture = {'raw': 'I DIDN’T expect Ｃａｆé<br /> scenes &amp; pauses to work. They did!',
                         'tokens': ['i', "didn't", 'expect', 'café', 'scenes', 'pauses', 'to', 'work', '.',
                                    'they', 'did', '!']}
    assert tokenize_review(tokenizer_fixture['raw']) == tokenizer_fixture['tokens']
    write_json(OUT / 'rating_preprocessing.json', dict(config, golden_examples=examples,
                                                      tokenizer_fixture=tokenizer_fixture))
    write_json(path, results)
    print(f'Test MAE {results["mae"]:.5f}, RMSE {results["rmse"]:.5f}, within one {results["within_one"]:.2%}', flush=True)
    return results


if __name__ == '__main__':
    configure_tensorflow(cpu_only=True)
    evaluate_test(lock_selection())
