import hashlib
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import gensim
import numpy as np
import sklearn
from gensim.models import Word2Vec
from sklearn.model_selection import train_test_split

from shared.tokenizer import clean, sentences, tokenize

ROOT = Path(__file__).resolve().parents[1] / 'dataset'
OUT = ROOT.parent / 'word2vec_artifacts'
SEED = 42


def read_review(path):
    return clean(path.read_text(encoding='utf-8'))


def read_reviews(paths):
    # Read files concurrently while preserving the original review order.
    batch_size = 512
    with ThreadPoolExecutor(max_workers=16) as readers:
        for start in range(0, len(paths), batch_size):
            batch = paths[start:start + batch_size]
            yield from zip(batch, readers.map(read_review, batch))


def fingerprint(tokens):
    # Compare normalized token sequences, ignoring whitespace differences.
    return hashlib.sha256(' '.join(tokens).encode('utf-8')).digest()


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    OUT.mkdir(exist_ok=True)

    pos = sorted((ROOT / 'train/pos').glob('*.txt'))
    neg = sorted((ROOT / 'train/neg').glob('*.txt'))
    unsup = sorted((ROOT / 'train/unsup').glob('*.txt'))
    test_pos = sorted((ROOT / 'test/pos').glob('*.txt'))
    test_neg = sorted((ROOT / 'test/neg').glob('*.txt'))
    counts = tuple(map(len, (pos, neg, unsup, test_pos, test_neg)))
    if counts != (12500, 12500, 50000, 12500, 12500):
        raise ValueError(f'Unexpected IMDb review counts in {ROOT}: {counts}')

    train, val = train_test_split(
        pos + neg, test_size=0.2, random_state=SEED,
        stratify=[1] * len(pos) + [0] * len(neg),
    )

    logging.info('Fingerprinting %d held-out reviews', len(val) + len(test_pos) + len(test_neg))
    held_out = {fingerprint(tokenize(text)) for _, text in read_reviews(val + test_pos + test_neg)}
    seen = set()
    accepted = []
    removed = {'held_out_overlap': 0, 'duplicate': 0, 'empty': 0}

    with TemporaryDirectory(prefix='imdb-word2vec-') as temporary:
        corpus_path = Path(temporary) / 'corpus.txt'
        logging.info('Preparing the corpus from %d candidate reviews', len(train) + len(unsup))
        with corpus_path.open('w', encoding='utf-8', newline='\n') as corpus:
            for path, text in read_reviews(train + unsup):
                tokens = tokenize(text)
                if not tokens:
                    removed['empty'] += 1
                    continue
                key = fingerprint(tokens)
                if key in held_out:
                    removed['held_out_overlap'] += 1
                    continue
                if key in seen:
                    removed['duplicate'] += 1
                    continue
                seen.add(key)
                accepted.append(path.relative_to(ROOT).as_posix())
                for sentence_tokens in sentences(text):
                    corpus.write(' '.join(sentence_tokens) + '\n')
        logging.info('Accepted %d reviews and removed %s', len(accepted), removed)

        params = dict(
            sg=1, vector_size=128, window=5, shrink_windows=True,
            min_count=5, negative=10, ns_exponent=0.75, hs=0,
            sample=1e-3, epochs=15, alpha=0.025, min_alpha=0.0001,
            seed=SEED, workers=1, sorted_vocab=1,
        )

        model = Word2Vec(**params)
        model.build_vocab(corpus_file=str(corpus_path))
        if not len(model.wv):
            raise ValueError('Word2Vec built an empty vocabulary')

        output_seed = np.random.SeedSequence(SEED).spawn(1)[0]
        output_rng = np.random.default_rng(output_seed)
        output_weights = model.syn1neg
        output_rng.random(output_weights.shape, dtype=output_weights.dtype, out=output_weights)
        output_weights *= 2.0
        output_weights -= 1.0
        output_weights /= model.vector_size

        model.train(
            corpus_file=str(corpus_path),
            total_examples=model.corpus_count,
            total_words=model.corpus_total_words,
            epochs=model.epochs,
            report_delay=60,
        )

    if model.wv.vectors.shape != (len(model.wv), 128) or not np.isfinite(model.wv.vectors).all():
        raise ValueError('Expected 128 finite values for every word vector')
    model.save(str(OUT / 'imdb_word2vec.model'))
    model.wv.save(str(OUT / 'imdb_vectors.kv'))

    neighbors = {
        word: model.wv.most_similar(word, topn=5)
        for word in ('movie', 'film', 'excellent', 'terrible', 'boring')
        if word in model.wv
    }
    metadata = {
        'parameters': params,
        'weight_initialization': {'input': 'Gensim seeded uniform',
                                  'output': 'independently seeded uniform'},
        'versions': {'gensim': gensim.__version__, 'numpy': np.__version__,
                     'scikit-learn': sklearn.__version__},
        'train_paths': [p.relative_to(ROOT).as_posix() for p in train],
        'validation_paths': [p.relative_to(ROOT).as_posix() for p in val],
        'accepted_corpus_paths': accepted,
        'removed': removed,
        'review_count': len(accepted),
        'sentence_count': model.corpus_count,
        'raw_token_count': model.corpus_total_words,
        'vocabulary_size': len(model.wv),
        'nearest_neighbors': neighbors,
    }
    (OUT / 'training_metadata.json').write_text(
        json.dumps(metadata, indent=2) + '\n', encoding='utf-8',
    )
    print({key: metadata[key] for key in ('review_count', 'sentence_count',
           'raw_token_count', 'vocabulary_size', 'removed')})
    for word, similar in neighbors.items():
        print(word, similar)


if __name__ == '__main__':
    main()
