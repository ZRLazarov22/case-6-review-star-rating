import json
import math
from pathlib import Path

from .models import keras
from shared.tokenizer import TOKENIZER_VERSION, clean, encode_tokens, review_tokens


class SentimentInference:
    def __init__(self, artifact_dir):
        root = Path(artifact_dir)
        self.config = json.loads((root / 'preprocessing.json').read_text(encoding='utf-8'))
        if self.config['tokenizer_version'] != TOKENIZER_VERSION:
            raise ValueError('Tokenizer version and preprocessing configuration differ')
        self.model = keras.models.load_model(root / 'model.keras', compile=False)
        if (list(self.model.input_shape[1:]) != self.config['input_shape'] or
                self.model.input_dtype != self.config['input_dtype'] or
                list(self.model.output_shape[1:]) != self.config['output_shape']):
            raise ValueError('Model shape or dtype differs from the inference contract')

    def app_logic(self, raw_input):
        quality = self.config['input_quality']
        if not isinstance(raw_input, str) or not raw_input.strip():
            return {'status': 'invalid', 'message': 'Enter the text of an English movie review.'}
        if len(raw_input) > quality['max_characters']:
            return {'status': 'invalid', 'message': f'Use at most {quality["max_characters"]:,} characters.'}
        tokens = review_tokens(clean(raw_input))
        features, stats = encode_tokens(tokens, self.config['word_to_id'], self.config['sequence_length'])
        _, _, word_count, known = stats
        if known < quality['min_known_word_tokens']:
            return {'status': 'invalid', 'message': 'Add a few more words describing what you thought of the film.'}
        if (word_count - known) / word_count > quality['max_unknown_word_fraction']:
            return {'status': 'invalid', 'message': 'Too many words are outside the vocabulary. Try an English review with more context.'}
        score = float(self.model({'token_ids': features[None, :]}, training=False).numpy()[0, 0])
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise RuntimeError('Model produced an invalid score')
        band = self.config['uncertainty']
        if band['lower'] <= score <= band['upper']:
            return {'status': 'uncertain', 'sentiment': None, 'positive_score': score,
                    'message': 'The model is uncertain. Add more context or decide the sentiment manually.'}
        label = self.config['class_mapping'][str(int(score >= self.config['decision_threshold']))]
        return {'status': 'ok', 'sentiment': label, 'positive_score': score}
