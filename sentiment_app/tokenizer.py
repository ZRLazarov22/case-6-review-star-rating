import html
import re
import unicodedata

import numpy as np

TOKENIZER_VERSION = 1


def clean(text):
    text = html.unescape(text)
    text = re.sub(r'<[^>]+>', ' ', text)
    text = unicodedata.normalize('NFKC', text).replace('\u2019', "'")
    return re.sub(r'\s+', ' ', text.lower()).strip()


def tokenize(text):
    return re.findall(r"\b\w+(?:'\w+)*\b|[!?.,;:]", text)


def sentences(text):
    for sentence in re.split(r'(?<=[.!?])\s+', text):
        tokens = tokenize(sentence)
        if tokens:
            yield tokens


def review_tokens(cleaned):
    return [token for sentence in sentences(cleaned) for token in sentence]


def encode_tokens(tokens, vocabulary, length):
    ids = [vocabulary.get(token, 1) for token in tokens]
    words = [token for token in tokens if token[0].isalnum() or token[0] == '_']
    known = sum(token in vocabulary for token in words)
    split = length // 2
    kept = ids if len(ids) <= length else ids[:split] + ids[-(length - split):]
    vector = np.zeros(length, dtype=np.float32)
    vector[:len(kept)] = kept
    return vector, (len(ids), ids.count(1), len(words), known)
