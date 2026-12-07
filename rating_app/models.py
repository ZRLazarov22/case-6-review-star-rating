import keras
import tensorflow as tf
from keras import layers as L


@keras.saving.register_keras_serializable(package='imdb_ratings')
def ordinal_loss(y_true, probabilities):
    ce = keras.losses.categorical_crossentropy(y_true, probabilities)
    cumulative = tf.cumsum(y_true - probabilities, axis=-1)[..., :-1]
    return ce + 0.5 * tf.reduce_sum(tf.abs(cumulative) * [1., 1., 1., 3., 1., 1., 1.], axis=-1) / 9.


def build_model(name, embedding, n_features):
    if name == 'A':
        inputs = L.Input((n_features,), dtype='float32', name='tfidf')
        x = L.Dense(256, activation='relu')(inputs)
        x = L.Dropout(0.4)(x)
    else:
        inputs = L.Input((512,), dtype='float32', name='token_ids')
        x = L.Embedding(*embedding.shape, weights=[embedding.copy()], mask_zero=True, name='word2vec')(inputs)
        x = L.SpatialDropout1D(0.2)(x)
        x = L.GlobalAveragePooling1D(name='masked_mean')(x)
        x = L.Dense(128, activation='relu')(x)
        if name == 'C':
            residual = L.Dense(128, activation='relu')(x)
            residual = L.Dropout(0.2)(residual)
            residual = L.Dense(128)(residual)
            x = L.Activation('relu')(L.Add()([x, residual]))
        x = L.Dropout(0.3)(x)
    x = L.Dense(64, activation='relu')(x)
    x = L.Dropout(0.3)(x)
    if name in ('A', 'D'):
        x = L.Dense(1, activation='sigmoid')(x)
        outputs = L.Rescaling(9.0, offset=1.0, name='continuous_stars')(x)
    else:
        outputs = L.Dense(8, activation='softmax', name='rating_probabilities')(x)
    return keras.Model(inputs, outputs, name=f'imdb_ratings_{name}')
