import hashlib
import json
from collections import Counter, defaultdict

import numpy as np
from gensim.models import KeyedVectors
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer

from training.prepare_sentiment import file_hash, movie_summary, rating_and_label, relative, write_json
from rating_app.preprocessing import RATINGS, tfidf_features
from shared.tokenizer import encode_tokens, review_tokens, tokenize
from training.train_word2vec import OUT as WORD2VEC_OUT, ROOT, SEED, fingerprint, read_reviews

OUT = ROOT.parent / 'rating_artifacts'
BINARY = ROOT.parent / 'sentiment_artifacts'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    OUT.mkdir(exist_ok=True)
    metadata_file = WORD2VEC_OUT / 'training_metadata.json'
    vectors_file = WORD2VEC_OUT / 'imdb_vectors.kv'
    meta = read_json(metadata_file)
    audit = read_json(BINARY / 'split_audit.json')
    config = read_json(BINARY / 'preprocessing.json')
    assert file_hash(metadata_file) == audit['source_metadata_sha256']
    assert file_hash(vectors_file) == audit['keyed_vectors_sha256']
    vocabulary = config['word_to_id']
    embedding = np.load(BINARY / 'embedding_matrix.npy')
    kv = KeyedVectors.load(str(vectors_file))
    assert embedding.shape == (48726, 128) and embedding.dtype == np.float32
    assert [vocabulary[word] for word in kv.index_to_key] == list(range(2, 48726))
    np.testing.assert_array_equal(embedding[0], np.zeros(128))
    np.testing.assert_array_equal(embedding[1], np.random.default_rng(SEED).normal(0, .05, 128).astype('float32'))
    np.testing.assert_array_equal(embedding[2:], kv.vectors)
    np.save(OUT / 'embedding_matrix.npy', embedding)

    manifests = {split: [ROOT / path for path in audit['split_paths'][split]] for split in ('validation', 'test')}
    manifests['original_train'] = [ROOT / path for path in meta['train_paths']]
    assert audit['split_paths']['validation'] == meta['validation_paths']
    assert len(set.union(*(set(paths) for paths in manifests.values()))) == 50000
    hashes = {}
    for split in ('validation', 'test'):
        print(f'Checking {split} fingerprints for leakage', flush=True)
        hashes[split] = [fingerprint(tokenize(text)) for _, text in read_reviews(manifests[split])]
    heldout = set(hashes['validation']) | set(hashes['test'])
    reviews = {}
    groups = defaultdict(list)
    exclusions = {}
    for path, text in read_reviews(manifests['original_train']):
        _, rating, _ = rating_and_label(path)
        tokens = tokenize(text)
        key = fingerprint(tokens)
        if not tokens or key in heldout:
            exclusions[relative(path)] = 'empty' if not tokens else 'held_out_overlap'
            continue
        groups[key].append((path, rating))
        if len(groups[key]) == 1:
            reviews[path] = text
    conflicts = []
    for group in groups.values():
        if len({rating for _, rating in group}) > 1:
            conflicts.append({relative(path): rating for path, rating in group})
            reviews.pop(group[0][0])
            exclusions.update({relative(path): 'conflicting_rating_duplicate' for path, _ in group})
        else:
            exclusions.update({relative(path): 'duplicate' for path, _ in group[1:]})
    manifests['train'] = [path for path in manifests['original_train'] if path in reviews]
    assert len(manifests['train']) + len(exclusions) == 20000
    assert set(audit['training_exclusions']).issubset(exclusions)
    assert set(map(relative, manifests['train'])).issubset(audit['split_paths']['train'])
    val_reviews = dict(read_reviews(manifests['validation']))
    arrays = {}
    for split, raw in (('train', reviews), ('validation', val_reviews)):
        paths = manifests[split]
        x = np.empty((len(paths), 512), dtype=np.float32)
        stats = np.empty((len(paths), 4), dtype=np.int32)
        ratings = np.array([rating_and_label(path)[1] for path in paths], dtype=np.int8)
        for i, path in enumerate(paths):
            x[i], stats[i] = encode_tokens(review_tokens(raw[path]), vocabulary, 512)
        assert np.array_equal(x, x.astype(np.int32)) and x.min() >= 0 and x.max() < len(vocabulary)
        assert not np.any((x[:, :-1] == 0) & (x[:, 1:] != 0))
        arrays[split] = {'x': x, 'stats': stats, 'ratings': ratings}
        np.savez(OUT / f'{split}.npz', **arrays[split])
    print('Fitting training-only TF-IDF', flush=True)
    vectorizer = TfidfVectorizer(tokenizer=review_tokens, token_pattern=None, lowercase=False,
                                 ngram_range=(1, 2), min_df=3, max_features=20000,
                                 sublinear_tf=True, norm='l2', dtype=np.float32)
    train_matrix = vectorizer.fit_transform([reviews[path] for path in manifests['train']])
    val_matrix = vectorizer.transform([val_reviews[path] for path in manifests['validation']])
    tfidf = {'vocabulary': {term: int(index) for term, index in vectorizer.vocabulary_.items()}, 'idf': vectorizer.idf_.tolist(),
             'feature_names': vectorizer.get_feature_names_out().tolist(), 'ngram_range': [1, 2],
             'min_df': 3, 'max_features': 20000, 'norm': 'l2', 'sublinear_tf': True,
             'smooth_idf': True, 'formula': '(1 + ln(tf)) * (1 + ln((1+n)/(1+df))), then L2 normalization'}
    checks = np.linspace(0, len(val_reviews) - 1, 30, dtype=int)
    for i in checks:
        manual = tfidf_features(review_tokens(val_reviews[manifests['validation'][i]]),
                                tfidf['vocabulary'], tfidf['idf'])
        np.testing.assert_allclose(manual, val_matrix[i].toarray()[0], atol=2e-7)
    save_npz(OUT / 'train_tfidf.npz', train_matrix)
    save_npz(OUT / 'validation_tfidf.npz', val_matrix)
    write_json(OUT / 'tfidf.json', tfidf)
    config = {k: config[k] for k in ('tokenizer_version', 'rules', 'word_to_id', 'padding_id', 'unknown_id',
                                      'sequence_length', 'padding', 'truncation', 'keyed_vectors_sha256')}
    config.update(observed_ratings=RATINGS.astype(int).tolist(), input_dtype='float32', output_dtype='float32',
                  training_median=float(np.median(arrays['train']['ratings'])),
                  training_mean=float(np.mean(arrays['train']['ratings'])),
                  decoder='Expected actual rating for softmax, scalar for regression, then floor(score + 0.5) clipped to [1, 10]',
                  input_quality=dict(min_tokens=5, max_unknown_token_fraction=.5, max_characters=50000))
    split_paths = {split: list(map(relative, paths)) for split, paths in manifests.items()}
    overlap = set(hashes['test']) & set(hashes['validation'])
    stats = {}
    for split, data in arrays.items():
        lengths, oov, _, _ = data['stats'].T
        stats[split] = {'counts': {str(i): int(np.sum(data['ratings'] == i)) for i in range(1, 11)},
                        'oov_fraction': float(oov.sum() / lengths.sum()),
                        'truncated_fraction': float(np.mean(lengths > 512)),
                        'empty': int(np.sum(lengths == 0))}
    result = dict(seed=SEED, files=split_paths, stats=stats, exclusions=exclusions,
                  exclusion_counts=dict(Counter(exclusions.values())), conflicting_rating_groups=conflicts,
                  overlap_unique_fingerprints=len(overlap),
                  overlap_ids={split: [p for p, key in zip(split_paths[split], hashes[split]) if key in overlap]
                               for split in ('validation', 'test')},
                  within_heldout_duplicate_counts={split: len(keys) - len(set(keys)) for split, keys in hashes.items()},
                  train_heldout_fingerprint_overlap=0,
                  word2vec_policy='Labeled fitting reviews precede unlabeled reviews. Neither held-out split was used for Word2Vec.',
                  word2vec_accepted=len(meta['accepted_corpus_paths']), word2vec_removals=meta['removed'],
                  checksums={name: file_hash(path) for name, path in
                             [('metadata', metadata_file), ('vectors', vectors_file),
                              ('embedding', OUT / 'embedding_matrix.npy'),
                              ('tokenizer', ROOT.parent / 'shared' / 'tokenizer.py')]},
                  split_sha256={split: hashlib.sha256('\n'.join(paths).encode()).hexdigest()
                                for split, paths in split_paths.items()},
                  **movie_summary({split: manifests[split] for split in ('train', 'validation', 'test')}))
    write_json(OUT / 'rating_preprocessing_base.json', config)
    write_json(OUT / 'rating_split_audit.json', result)
    print(result['exclusion_counts'], stats, flush=True)


if __name__ == '__main__':
    main()
