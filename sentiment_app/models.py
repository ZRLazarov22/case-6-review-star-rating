import os

os.environ['KERAS_BACKEND'] = 'tensorflow'

import keras
import numpy as np
from keras import layers, ops


@keras.saving.register_keras_serializable(package='imdb_sentiment')
class PaddingAwareMax(layers.Layer):
    def __init__(self, kernel_size, **kwargs):
        super().__init__(**kwargs)
        self.kernel_size = kernel_size
        self.supports_masking = True

    def call(self, inputs):
        activations, ids = inputs
        present = ops.cast(ops.expand_dims(ops.not_equal(ids, 0), -1), 'float32')
        valid = ops.max_pool(present, self.kernel_size, strides=1, padding='same') > 0
        eligible = ops.where(valid, activations, ops.cast(-np.inf, activations.dtype))
        pooled = ops.max(eligible, axis=1)
        return ops.where(ops.any(valid, axis=1), pooled, ops.zeros_like(pooled))

    def compute_mask(self, inputs, previous_mask):
        return None

    def get_config(self):
        return {**super().get_config(), 'kernel_size': self.kernel_size}


def build_model(architecture, initial_matrix, length=512, mode='trainable'):
    if architecture not in ('bilstm', 'average', 'textcnn'):
        raise ValueError(f'Unknown architecture: {architecture}')
    weights = initial_matrix.copy()
    if mode == 'random':
        rng = np.random.default_rng(42)
        weights[1:] = rng.normal(0, 0.05, size=weights[1:].shape)
    masking = architecture != 'textcnn'
    embedding = layers.Embedding(
        *weights.shape, weights=[weights], trainable=(mode != 'frozen'),
        mask_zero=masking, name='word2vec',
    )
    inputs = layers.Input((length,), dtype='float32', name='token_ids')
    hidden = embedding(inputs)
    if architecture == 'bilstm':
        hidden = layers.SpatialDropout1D(0.2, name='spatial_dropout')(hidden)
        hidden = layers.Bidirectional(layers.LSTM(64), name='bilstm')(hidden)
    elif architecture == 'average':
        hidden = layers.GlobalAveragePooling1D(name='masked_average')(hidden)
    else:
        present = ops.cast(ops.expand_dims(ops.not_equal(inputs, 0), -1), hidden.dtype)
        hidden = layers.Multiply(name='zero_padding')([hidden, present])
        pooled = []
        for width in (3, 5, 7):
            features = layers.Conv1D(128, width, padding='same', activation='relu', name=f'conv_{width}')(hidden)
            pooled.append(PaddingAwareMax(width, name=f'max_{width}')([features, inputs]))
        hidden = layers.Concatenate(name='concatenate')(pooled)
    hidden = layers.Dense(64, activation='relu', name='dense_relu')(hidden)
    hidden = layers.Dropout(0.4, name='dropout')(hidden)
    outputs = layers.Dense(1, activation='sigmoid', dtype='float32', name='positive_score')(hidden)
    model = keras.Model(inputs, outputs, name=f'{architecture}_{mode}')
    np.testing.assert_array_equal(embedding.get_weights()[0], weights)
    if architecture == 'bilstm':
        assert model.count_params() == 6344065
        assert model.get_layer('spatial_dropout').supports_masking
        assert model.get_layer('bilstm').supports_masking
    return model
