import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from gensim.models import KeyedVectors

from shared.tokenizer import TOKENIZER_VERSION, encode_tokens, review_tokens, tokenize
from training.train_word2vec import OUT as WORD2VEC_OUT, ROOT, SEED, fingerprint, read_reviews

OUT = ROOT.parent / 'sentiment_artifacts'
LENGTH = 512


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def rating_and_label(path):
    review_id, rating = map(int, path.stem.split('_'))
    if rating in range(1, 5) and path.parent.name == 'neg':
        return review_id, rating, 0
    if rating in range(7, 11) and path.parent.name == 'pos':
        return review_id, rating, 1
    raise ValueError(f'Unexpected IMDb sentiment label: {path}')


def load_split(paths, vocabulary):
    features = np.zeros((len(paths), LENGTH), dtype=np.float32)
    stats = np.zeros((len(paths), 4), dtype=np.int32)
    ratings = np.zeros(len(paths), dtype=np.int8)
    labels = np.zeros((len(paths), 1), dtype=np.float32)
    fingerprints = []
    for i, (path, cleaned) in enumerate(read_reviews(paths)):
        _, ratings[i], labels[i, 0] = rating_and_label(path)
        tokens = review_tokens(cleaned)
        features[i], stats[i] = encode_tokens(tokens, vocabulary, LENGTH)
        fingerprints.append(fingerprint(tokenize(cleaned)))
    assert features.shape == (len(paths), LENGTH) and np.isfinite(features).all()
    assert features.min() >= 0 and features.max() < len(vocabulary)
    assert np.array_equal(features, features.astype(np.int32))
    assert not np.any((features[:, :-1] == 0) & (features[:, 1:] != 0))
    return dict(x=features, y=labels, ratings=ratings, stats=stats), fingerprints


def relative(path):
    return path.relative_to(ROOT).as_posix()


def split_summary(data):
    length, oov, words, known = data['stats'].T
    used = np.minimum(length, LENGTH)
    return dict(
        count=len(length), classes={str(int(k)): int(v) for k, v in Counter(data['y'].ravel()).items()},
        length_percentiles=dict(zip(('50', '90', '95', '99'), np.percentile(length, [50, 90, 95, 99]).tolist())),
        truncated=int(np.sum(length > LENGTH)), truncated_fraction=float(np.mean(length > LENGTH)),
        empty=int(np.sum(length == 0)), oov_token_rate=float(oov.sum() / max(1, length.sum())),
        unknown_word_rate=float(1 - known.sum() / max(1, words.sum())),
        padding_fraction=float(1 - used.sum() / (LENGTH * len(length))),
        rating_counts={str(int(k)): int(v) for k, v in sorted(Counter(data['ratings']).items())},
    )


def movie_reviews(paths):
    urls = {}
    movies = defaultdict(list)
    for path in paths:
        source = path.parent.parent / f'urls_{path.parent.name}.txt'
        if source not in urls:
            urls[source] = source.read_text(encoding='utf-8').splitlines()
        index, _, _ = rating_and_label(path)
        match = re.search(r'/title/(tt\d+)', urls[source][index])
        if not match:
            raise ValueError(f'Missing movie ID for {path}')
        movies[match[1]].append(relative(path))
    return dict(movies)


def movie_summary(paths):
    movies = {split: movie_reviews(files) for split, files in paths.items()}
    pairs = [('train', 'validation'), ('train', 'test'), ('validation', 'test')]
    overlaps = {f'{a}/{b}': sorted(movies[a].keys() & movies[b].keys()) for a, b in pairs}
    return {
        'movie_counts': {split: len(groups) for split, groups in movies.items()},
        'movie_overlap_counts': {pair: len(ids) for pair, ids in overlaps.items()},
        'train_test_movie_overlap': {movie: {split: movies[split][movie] for split in ('train', 'test')}
                                     for movie in overlaps['train/test']},
    }


def main():
    OUT.mkdir(exist_ok=True)
    metadata_file = WORD2VEC_OUT / 'training_metadata.json'
    meta = json.loads(metadata_file.read_text(encoding='utf-8'))
    kv_path = WORD2VEC_OUT / 'imdb_vectors.kv'
    kv = KeyedVectors.load(str(kv_path))
    assert len(kv) == 48724 and kv.vectors.shape == (48724, 128) and np.isfinite(kv.vectors).all()
    vocab = {word: i + 2 for i, word in enumerate(kv.index_to_key)}
    assert '<PAD>' not in vocab and '<UNK>' not in vocab
    vocab.update({'<PAD>': 0, '<UNK>': 1})
    embedding = np.zeros((len(vocab), 128), dtype=np.float32)
    embedding[1] = np.random.default_rng(SEED).normal(0, 0.05, 128)
    embedding[2:] = kv.vectors
    assert np.array_equal(embedding[2:], kv.vectors)
    np.save(OUT / 'embedding_matrix.npy', embedding)

    paths = {
        'train': [ROOT / path for path in meta['train_paths']],
        'validation': [ROOT / path for path in meta['validation_paths']],
        'test': sorted((ROOT / 'test/pos').glob('*.txt')) + sorted((ROOT / 'test/neg').glob('*.txt')),
    }
    assert [len(paths[split]) for split in paths] == [20000, 5000, 25000]
    assert len(set(paths['train'] + paths['validation'] + paths['test'])) == 50000
    assert set(paths['train'] + paths['validation']) == set((ROOT / 'train').glob('pos/*.txt')) | set((ROOT / 'train').glob('neg/*.txt'))
    arrays = {}
    hashes = {}
    for split, files in paths.items():
        print(f'Encoding {len(files):,} {split} reviews', flush=True)
        arrays[split], hashes[split] = load_split(files, vocab)
        counts = Counter(arrays[split]['y'].ravel())
        assert counts[0] == counts[1] == len(files) // 2

    heldout = set(hashes['validation']) | set(hashes['test'])
    old_removed = defaultdict(dict)
    candidates = defaultdict(list)
    for i, key in enumerate(hashes['train']):
        if arrays['train']['stats'][i, 0] == 0:
            old_removed['train'][i] = 'empty'
        elif key in heldout:
            old_removed['train'][i] = 'held_out_overlap'
        else:
            if candidates[key]:
                old_removed['train'][i] = 'duplicate'
            candidates[key].append(i)
    old_accepted = set(meta['accepted_corpus_paths'])
    assert {relative(p) for i, p in enumerate(paths['train']) if i not in old_removed['train']} == {
        path for path in old_accepted if not path.startswith('train/unsup/')}
    rejected_unsup = [p for p in (ROOT / 'train/unsup').glob('*.txt') if relative(p) not in old_accepted]
    unsup_removed = {}
    for path, text in read_reviews(rejected_unsup):
        tokens = tokenize(text)
        unsup_removed[relative(path)] = ('empty' if not tokens else
                                        'held_out_overlap' if fingerprint(tokens) in heldout else 'duplicate')
    combined = Counter(old_removed['train'].values()) + Counter(unsup_removed.values())
    assert all(combined[reason] == count for reason, count in meta['removed'].items())

    excluded = dict(old_removed['train'])
    conflicts = []
    for group in candidates.values():
        if len(set(arrays['train']['y'][group].ravel())) > 1:
            conflicts.append([relative(paths['train'][i]) for i in group])
            excluded.update(dict.fromkeys(group, 'conflicting_label_duplicate'))
    kept = [i for i in range(len(paths['train'])) if i not in excluded]
    effective_hashes = {hashes['train'][i] for i in kept}
    assert len(effective_hashes) == len(kept) and not (heldout & effective_hashes)
    kept_paths = [paths['train'][i] for i in kept]
    arrays['train'] = {name: values[kept] for name, values in arrays['train'].items()}
    val_test_overlap = set(hashes['validation']) & set(hashes['test'])
    overlaps = {
        split: [relative(p) for p, fp in zip(paths[split], hashes[split]) if fp in val_test_overlap]
        for split in ('validation', 'test')
    }
    for split, features in arrays.items():
        np.savez_compressed(OUT / f'{split}.npz', **features)

    train_stats = split_summary(arrays['train'])
    for split in ('validation', 'test'):
        if (arrays[split]['stats'][:, 0] == 0).any():
            print(f'{split} has zero-token reviews; report using a zero input.', flush=True)
    summary = {
        'source_metadata_sha256': file_hash(metadata_file), 'keyed_vectors_sha256': file_hash(kv_path),
        'original_counts': {split: len(files) for split, files in paths.items()},
        'split_paths': {split: list(map(relative, files)) for split, files in {**paths, 'train': kept_paths}.items()},
        'training_exclusions': {relative(paths['train'][i]): reason for i, reason in excluded.items()},
        'training_exclusion_counts': dict(Counter(excluded.values())),
        'conflicting_label_groups': conflicts,
        'word2vec_removals_by_source': {'labeled': dict(Counter(old_removed['train'].values())),
                                       'unlabeled': dict(Counter(unsup_removed.values()))},
        'heldout_overlap_unique_fingerprints': len(val_test_overlap), 'heldout_overlap_paths': overlaps,
        'within_heldout_duplicate_counts': {split: len(hashes[split]) - len(set(hashes[split]))
                                            for split in ('validation', 'test')},
        'training_overlap_with_heldout': 0,
        **movie_summary({**paths, 'train': kept_paths}),
        'split_statistics': {'train': train_stats, 'validation': split_summary(arrays['validation'])},
    }
    summary['split_sha256'] = {
        split: hashlib.sha256('\n'.join(files).encode()).hexdigest()
        for split, files in summary['split_paths'].items()
    }
    config = {
        'tokenizer_version': TOKENIZER_VERSION,
        'rules': {'normalization': 'HTML unescape, replace HTML tags with spaces, Unicode NFKC, replace U+2019 with ASCII apostrophe, lowercase, collapse whitespace',
                  'sentence_pattern': r'(?<=[.!?])\s+', 'token_pattern': r"\b\w+(?:'\w+)*\b|[!?.,;:]",
                  'order': 'Flatten nonempty sentences in review order'},
        'word_to_id': vocab, 'padding_id': 0, 'unknown_id': 1, 'sequence_length': LENGTH,
        'padding': 'right', 'truncation': 'first 256 and last 256 tokens',
        'class_mapping': {'0': 'negative', '1': 'positive'}, 'decision_threshold': 0.5,
        'input_shape': [LENGTH], 'input_dtype': 'float32', 'output_shape': [1], 'output_dtype': 'float32',
        'input_quality': {'min_known_word_tokens': 5, 'max_unknown_word_fraction': 0.5, 'max_characters': 50000},
        'uncertainty': {'lower': 0.35, 'upper': 0.65},
        'keyed_vectors_sha256': summary['keyed_vectors_sha256'],
    }
    write_json(OUT / 'preprocessing.json', config)
    write_json(OUT / 'split_audit.json', summary)
    print(json.dumps({key: value for key, value in summary.items() if key not in ('split_paths', 'training_exclusions')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
