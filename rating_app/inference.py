import json
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from rating_app.preprocessing import continuous_score, prepare_text, quality_mask, round_stars, within_one_mass

NEUTRAL_NOTICE = 'The training data had no labeled 5- or 6-star reviews.'


def inference_function(model):
    @tf.function(input_signature=[tf.TensorSpec([None, model.input_shape[1]], tf.float32)])
    def forward(data):
        return model(data, training=False)

    return forward


class RatingPredictor:
    def __init__(self, artifacts):
        artifacts = Path(artifacts)
        self.config = json.loads((artifacts / 'preprocessing.json').read_text(encoding='utf-8'))
        self.model = keras.models.load_model(artifacts / 'model.keras', compile=False)
        if self.config['representation'] == 'tfidf':
            self.config['tfidf']['idf'] = np.asarray(self.config['tfidf']['idf'], dtype=np.float32)
        if (list(self.model.input_shape[1:]) != self.config['input_shape'] or
                list(self.model.output_shape[1:]) != self.config['output_shape']):
            raise RuntimeError('Model and preprocessing shapes differ.')
        self.forward = inference_function(self.model)

    def predict(self, review):
        policy = self.config['input_quality']
        if not isinstance(review, str):
            raise ValueError('Enter an English movie review as text.')
        if len(review) > policy['max_characters']:
            raise ValueError(f'Keep the review under {policy["max_characters"]:,} characters.')
        if not review.strip():
            raise ValueError('Enter a review to get a rating suggestion.')
        features, stats = prepare_text(review, self.config)
        if stats[0] < policy['min_tokens'] or stats[2] == 0:
            raise ValueError(f'Write at least {policy["min_tokens"]} tokens and include words about the movie.')
        if not quality_mask(stats, policy):
            raise ValueError('Too many tokens are unfamiliar. Try adding detail in English.')
        output = self.forward(features[None, :]).numpy()
        if not np.isfinite(output).all():
            raise RuntimeError('Inference returned a non-finite score.')
        classifier = self.config['classifier']
        continuous = float(continuous_score(output, classifier)[0])
        stars = int(round_stars(continuous))
        uncertainty = self.config['uncertainty']
        if classifier:
            mass = float(np.clip(within_one_mass(output, [stars])[0], 0, 1))
            information = {'method': 'within_one_mass', 'mass': mass,
                           'threshold': uncertainty['low_confidence_threshold']}
            weak = mass < information['threshold']
        else:
            radius = uncertainty['absolute_error_radius']
            lower, upper = [float(x) for x in np.clip([continuous - radius, continuous + radius], 1, 10)]
            information = {'method': 'validation_residual_interval', 'lower': lower, 'upper': upper,
                           'validation_coverage': uncertainty['observed_interval_coverage']}
            by_star = uncertainty.get('within_one_by_star')
            if by_star and str(stars) in by_star:
                mass = by_star[str(stars)]
                information.update(mass=mass, threshold=uncertainty['low_confidence_threshold'],
                                   basis='validation_within_one_by_star')
                weak = mass < uncertainty['low_confidence_threshold']
            else:
                weak = upper - lower > 2
        information['weak'] = weak
        return {'suggested_stars': stars, 'continuous_score': continuous,
                **({'expected_stars': continuous} if classifier else {}),
                'uncertainty': information, 'warning': NEUTRAL_NOTICE +
                (' The estimate is uncertain. Choose or revise your own rating.' if weak else '')}
