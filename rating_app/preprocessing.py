from collections import Counter

import numpy as np

# The deployment archive includes this same shared tokenizer module.
from sentiment_app.tokenizer import clean, encode_tokens, review_tokens

RATINGS = np.array([1, 2, 3, 4, 7, 8, 9, 10], dtype=np.float64)


def tokenize_review(text):
    return review_tokens(clean(text))


def round_stars(score):
    return np.clip(np.floor(np.asarray(score) + 0.5), 1, 10).astype(int)


def continuous_score(outputs, classifier):
    outputs = np.asarray(outputs)
    return outputs @ RATINGS if classifier else outputs.reshape(-1)


def within_one_mass(outputs, stars):
    return np.sum(outputs * (np.abs(RATINGS - np.asarray(stars)[..., None]) <= 1), axis=-1)


def quality_mask(stats, policy):
    stats = np.asarray(stats)
    tokens, unknown = stats[..., 0], stats[..., 1]
    return ((tokens >= policy['min_tokens']) & (stats[..., 2] > 0) &
            (unknown <= tokens * policy['max_unknown_token_fraction']))


def tfidf_features(tokens, vocabulary, idf):
    counts = Counter(vocabulary[term] for term in tokens if term in vocabulary)
    counts.update(vocabulary[term] for term in (a + ' ' + b for a, b in zip(tokens, tokens[1:]))
                  if term in vocabulary)
    features = np.zeros(len(idf), dtype=np.float32)
    if counts:
        indices = list(counts)
        features[indices] = (1 + np.log(list(counts.values()))) * np.asarray(idf)[indices]
        features /= np.linalg.norm(features)
    return features


def prepare_text(text, config):
    tokens = tokenize_review(text)
    inputs, stats = encode_tokens(tokens, config['word_to_id'], config['sequence_length'])
    if config['representation'] == 'tfidf':
        inputs = tfidf_features(tokens, config['tfidf']['vocabulary'], config['tfidf']['idf'])
    return inputs, stats
