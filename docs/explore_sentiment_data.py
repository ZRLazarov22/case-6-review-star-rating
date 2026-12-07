import json
from collections import Counter

import numpy as np

from training.prepare_sentiment import OUT, ROOT, relative, write_json
from shared.tokenizer import review_tokens
from training.train_word2vec import read_reviews


def rate_summary(ratings, lengths):
    return {str(rating): {'count': int(np.sum(ratings == rating)),
                          'median_tokens': float(np.median(lengths[ratings == rating])),
                          'p90_tokens': float(np.percentile(lengths[ratings == rating], 90))}
            for rating in sorted(set(ratings))}


def lexical_markers(groups):
    pooled = sum(groups.values(), Counter())
    markers = {}
    for band, counts in groups.items():
        others = pooled - counts
        n_group, n_other = counts.total(), others.total()
        scores = []
        for token, count in counts.items():
            if pooled[token] < 100:
                continue
            other = others[token]
            log_odds = np.log((count + .5) / (n_group - count + .5)) - np.log((other + .5) / (n_other - other + .5))
            z_score = log_odds / np.sqrt(1 / (count + .5) + 1 / (other + .5))
            scores.append((float(z_score), token))
        markers[band] = [word for _, word in sorted(scores, reverse=True)[:12]]
    return markers


def main():
    audit = json.loads((OUT / 'split_audit.json').read_text(encoding='utf-8'))
    groups = {band: Counter() for band in ('1–4', '7–8', '9–10')}
    rated = {}
    for split in ('train', 'validation'):
        with np.load(OUT / f'{split}.npz') as arrays:
            rated[split] = rate_summary(arrays['ratings'], arrays['stats'][:, 0])
    examples = {}
    paths = [ROOT / path for path in audit['split_paths']['train']]
    for path, text in read_reviews(paths):
        rating = int(path.stem.split('_')[1])
        tokens = review_tokens(text)
        band = '1–4' if rating <= 4 else '7–8' if rating <= 8 else '9–10'
        groups[band].update(token for token in tokens if token.isalpha() and len(token) >= 3)
        if rating not in examples and 90 <= len(tokens) <= 210:
            examples[rating] = {'path': relative(path), 'length': len(tokens)}
    write_json(OUT / 'data_exploration.json', {'lengths_by_rating': rated, 'training_lexical_markers': lexical_markers(groups),
                                              'training_rating_examples': examples})


if __name__ == '__main__':
    main()
