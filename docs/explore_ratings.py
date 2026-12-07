import re
from collections import Counter

import numpy as np

from training.prepare_ratings import OUT, ROOT, read_json
from training.prepare_sentiment import write_json
from shared.tokenizer import review_tokens
from training.train_word2vec import read_reviews


def main():
    audit = read_json(OUT / 'rating_split_audit.json')
    with np.load(OUT / 'train.npz') as data:
        ratings, lengths = data['ratings'], data['stats'][:, 0]
    paths = [ROOT / path for path in audit['files']['train']]
    rating_lengths, example_indices, terms = {}, {}, {}
    for r in sorted(set(ratings)):
        indices = np.flatnonzero(ratings == r)
        quantiles = np.percentile(lengths[indices], [10, 25, 50, 75, 90])
        rating_lengths[str(r)] = dict(zip(('p10', 'p25', 'median', 'p75', 'p90'), quantiles.tolist()))
        example_indices[indices[np.argmin(np.abs(lengths[indices] - quantiles[2]))]] = str(r)
        terms[int(r)] = Counter()
    examples = {}
    for i, (path, text) in enumerate(read_reviews(paths)):
        words = review_tokens(text)
        vocabulary = {word for word in words if word.isalpha()}
        vocabulary.update(f'{a} {b}' for a, b in zip(words, words[1:]) if a.isalpha() and b.isalpha())
        terms[int(ratings[i])].update(vocabulary)
        if i in example_indices:
            excerpt = re.sub(r'\s+\S*$', '', text[:220]) + '…' if len(text) > 220 else text
            examples[example_indices[i]] = {'path': path.relative_to(ROOT).as_posix(), 'excerpt': excerpt}

    def markers(target, reference):
        a = sum((terms[r] for r in target), Counter())
        b = sum((terms[r] for r in reference), Counter())
        n1, n2 = [int(np.sum(np.isin(ratings, band))) for band in (target, reference)]
        scored = [(np.log((count + .5) / (n1 - count + .5)) -
                   np.log((b[term] + .5) / (n2 - b[term] + .5)), term)
                  for term, count in a.items() if count >= 45 and count + b[term] >= 100]
        # Standardize by count so a handful of film-specific terms do not dominate.
        scored = [(difference / np.sqrt(1 / (a[term] + .5) + 1 / (b[term] + .5)), term)
                  for difference, term in scored]
        return {kind: [term for _, term in sorted(scored, reverse=True) if (' ' in term) == phrase][:8]
                for kind, phrase in [('words', False), ('bigrams', True)]}

    comparisons = {'1–2 vs others': ([1, 2], [3, 4, 7, 8, 9, 10]),
                   '3–4 vs others': ([3, 4], [1, 2, 7, 8, 9, 10]),
                   '7–8 vs others': ([7, 8], [1, 2, 3, 4, 9, 10]),
                   '9–10 vs others': ([9, 10], [1, 2, 3, 4, 7, 8]),
                   '7 vs 10': ([7], [10]), '10 vs 7': ([10], [7])}
    write_json(OUT / 'rating_exploration.json',
               {'quantiles': rating_lengths, 'examples': examples,
                'markers': {name: markers(*bands) for name, bands in comparisons.items()}})


if __name__ == '__main__':
    main()
