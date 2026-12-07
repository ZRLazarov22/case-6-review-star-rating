# IMDb binary sentiment classification — fine-tuned Word2Vec + BiLSTM

## 1. Scope and project requirements

Implement the primary supervised experiment using the already trained 128-dimensional Skip-gram Word2Vec embeddings. Use TensorFlow/Keras with the TensorFlow backend. No external pretrained weights or tokenizers are allowed. The Word2Vec artifacts are inputs to this stage, not models to retrain.

Source: `kazus_6_review_star_rating.ipynb`, especially sections 3–6. Preserve its 20,000/5,000/25,000 split, reproducible preprocessing, architecture comparisons, experiment logging, diagrams, evaluation, and web export requirements.

Intentional adaptations: predict binary sentiment instead of a 1–10 rating. The notebook actually permits regression, eight observed rating classes or another justified formulation; it also explicitly names MLP as the required model type. The BiLSTM is a deliberate departure from that MLP requirement and needs instructor approval if the requirement is binding. Do not claim that binary accuracy satisfies the original MAE < 2 stars criterion. Replace star-rating metrics and UI with classification equivalents for the adapted project. The training-only vocabulary is extended with the already approved unlabeled training corpus; no validation/test text is used to learn it.

## 2. Inputs and data integrity

Required inputs:

- Original IMDb `aclImdb/train/pos`, `train/neg`, `test/pos`, `test/neg` directories.
- Existing split manifests from Word2Vec preparation, including review IDs/paths and duplicate screening decisions.
- The saved Gensim Word2Vec model or KeyedVectors artifact (use the verified KeyedVectors for initialization).
- The exact cleaning, sentence splitting and tokenization implementation used for Word2Vec.

| Partition | Original count | Purpose |
|---|---:|---|
| Labeled training | 20,000 | Fit classifier and update embeddings |
| Validation | 5,000 | Early stopping, model selection, threshold checks |
| Official test | 25,000 | Final evaluation only |
| Unlabeled training | 50,000 | Already used for Word2Vec; not classifier training |

Reuse the exact split, not merely the same random seed. Preserve the official movie-disjoint train/test split. If no manifest exists, recover the original split before training; otherwise regenerate the split and Word2Vec consistently. The initial validation split should be stratified by binary label (seed 42 if rebuilding); where possible group reviews by movie using URL metadata, without changing an already established split silently.

Review the 473 held-out matches and 842 within-pool duplicates removed during Word2Vec preparation. Ensure labeled training reviews matching validation/test are excluded from supervised fitting too. Deduplicate labeled training reviews using the same normalized-text fingerprint; investigate conflicting labels and exclude ambiguous duplicates. Do not remove held-out reviews merely because they are difficult; report any held-out overlap separately and document any necessary exclusions. The effective training count may be below 20,000; calculate and report actual counts rather than assuming all removed reviews were unlabeled. Verify no training/validation/test fingerprint overlap; do not use held-out ratings or text to fit transformations. Record class counts, exclusions, split hashes and provenance.

Map filename ratings 1–4 to 0 (negative), 7–10 to 1 (positive); reject unexpected ratings. Retain the original rating as metadata for error analysis, never as an input feature. Do not assign labels to `train/unsup`.

## 3. Preprocessing and embedding matrix

Reuse the exact Word2Vec tokenizer, including Unicode normalization, HTML decoding/removal, case rules, sentence boundaries, punctuation and contractions. Do not introduce a second incompatible tokenizer. Flatten the tokenized sentences into a review-level sequence in original order. Preserve negation and do not remove stop words unless the existing tokenizer already did so. No learned preprocessing may use held-out data.

Use all 48,724 verified words. Reserve ID 0 for padding and ID 1 for unknown words; assign IDs 2 onward in the saved `index_to_key` order. Save the mapping; never reconstruct it from an unordered set.

```python
import numpy as np
from gensim.models import KeyedVectors

kv = KeyedVectors.load(KEYED_VECTORS_PATH)  # use the actual artifact format
assert len(kv) == 48724 and kv.vector_size == 128
assert np.isfinite(kv.vectors).all()
word_to_id = {word: i + 2 for i, word in enumerate(kv.index_to_key)}
assert '<PAD>' not in word_to_id and '<UNK>' not in word_to_id
word_to_id.update({'<PAD>': 0, '<UNK>': 1})
E = np.zeros((len(kv) + 2, 128), dtype=np.float32)
rng = np.random.default_rng(42)
E[1] = rng.normal(0, 0.05, 128)
E[2:] = kv.vectors
assert np.array_equal(E[2:], kv.vectors)
np.save('embedding_matrix.npy', E)
```

If the artifact was saved with `save_word2vec_format`, load using the matching `load_word2vec_format` method instead. Record the original artifact checksum. Matrix shape: (48,726, 128), 6,236,928 parameters, about 23.8 MiB in float32.

Encode each token using the mapping (unknown -> 1). Use sequence length 512 initially; examine training review token-length percentiles 50/90/95/99 and percentage truncated before fixing it. For longer reviews keep the first 256 and last 256 tokens; right-pad shorter sequences with zeros. Never truncate before measuring original length/OOV rate.

```python
def encode_review(tokens, length=512):
    ids = [word_to_id.get(t, 1) for t in tokens]
    if len(ids) > length:
        half = length // 2
        ids = ids[:half] + ids[-(length-half):]
    return np.asarray(ids + [0] * (length-len(ids)), dtype=np.float32)
```

Use float32 input for compatibility with the notebook's export helper; integer-valued IDs up to 48,725 are represented exactly and Keras Embedding converts them to integer indices. Check range and integer-valuedness before calling the model. Labels: float32 shape (N, 1). Use the same input shape and preprocessing for every split and inference. Audit empty reviews (exclude from fitting with a logged reason, report held-out cases), OOV rates, padding, truncation, finite values and label counts. For each feature document its source, transformation, rationale and identical web implementation (notebook feature-engineering table).

Save `preprocessing.json` with tokenizer version and exact rules, vocabulary mapping, special IDs, sequence length, padding/truncation rules, class mapping, input/output shape and dtype, decision threshold, and input quality/uncertainty thresholds. Include tokenizer source and golden raw-text/token-ID fixtures; a description alone is not sufficient to reproduce tokenization.

## 4. Primary architecture

```python
import os
os.environ['KERAS_BACKEND'] = 'tensorflow'  # before importing keras
import keras
from keras import layers

keras.utils.set_random_seed(42)
model = keras.Sequential([
    layers.Input(shape=(512,), dtype='float32'),
    layers.Embedding(48726, 128, weights=[E.copy()],
                     trainable=True, mask_zero=True, name='word2vec'),
    layers.SpatialDropout1D(0.2),
    layers.Bidirectional(layers.LSTM(64)),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(1, activation='sigmoid'),
], name='word2vec_bilstm')
model.summary()
```

The mask excludes post-padding from recurrence. Verify mask propagation and that the embedding layer starts with the expected matrix. All trainable weights are updated by supervised backpropagation; do not freeze the embedding layer in the primary experiment. The LSTM and dense layers start from random initialization. Word2Vec itself is not called during inference.

| Layer | Output (excluding batch) | Parameters |
|---|---|---:|
| Input | 512 | 0 |
| Embedding | 512 × 128 | 6,236,928 |
| SpatialDropout1D | 512 × 128 | 0 |
| Bidirectional LSTM (64 per direction) | 128 | 98,816 |
| Dense ReLU | 64 | 8,256 |
| Dropout | 64 | 0 |
| Dense sigmoid | 1 | 65 |
| Total | | 6,344,065 |

Verify against `model.summary()`; actual model summary is authoritative. Sigmoid output is a positive-class score, not a star rating or necessarily a calibrated probability.

## 5. Training

| Setting | Initial value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.0003 |
| Loss | Binary cross-entropy |
| Batch size | 64 |
| Maximum epochs | 20 |
| Early stopping | val_loss, patience 3, restore best weights |
| LR scheduler | ReduceLROnPlateau on val_loss, factor 0.5, patience 2, min_lr 1e-5 |
| Decision threshold | 0.5 |
| Seed | 42 |

```python
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=3e-4),
    loss='binary_crossentropy',
    metrics=[keras.metrics.BinaryAccuracy(name='accuracy'),
             keras.metrics.AUC(name='auc'),
             keras.metrics.Precision(name='precision'),
             keras.metrics.Recall(name='recall')])
callbacks = [
    keras.callbacks.ModelCheckpoint('best_bilstm.keras', monitor='val_loss', save_best_only=True),
    keras.callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-5),
    keras.callbacks.CSVLogger('bilstm_history.csv')
]
import time
start = time.perf_counter()
history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                    epochs=20, batch_size=64, shuffle=True, callbacks=callbacks)
train_seconds = time.perf_counter() - start
model = keras.models.load_model('best_bilstm.keras')
```

Before the full run, overfit a small labeled training subset as a sanity check using a separate model. Reset weights and optimizer afterward. Do not introduce class weights unless observed imbalance justifies them. Record environment versions, hardware, seeds, training time and histories. Inspect training/validation loss and accuracy; tune on validation only. Check for NaNs, constant predictions, or exploding loss. If resource limits require a smaller batch, record the change. The supplied hyperparameters are starting choices, not validated optima.

## 6. Required architecture research and ablation

The notebook requires at least three substantially different architectures. Three embedding initialization settings alone do not satisfy that requirement. This document implements the primary model; the following are project-level comparison obligations, not additional primary-model instructions.

- A: Embedding + masked GlobalAveragePooling1D + Dense(64, ReLU) + Dropout(0.4) + sigmoid (MLP-style, order-insensitive).
- B: Embedding + parallel Conv1D(128 filters, kernels 3/5/7, ReLU) + padding-aware global max pooling + concatenate + Dense(64, ReLU) + Dropout(0.4) + sigmoid (TextCNN, local patterns). Exclude wholly padded windows from pooling and define an all-padding fallback. Check Keras serialization and reload parity.
- C: fine-tuned Word2Vec + BiLSTM defined above (sequence context).

Use identical split and input representation; initialize each independently from the original E. For the BiLSTM also compare random trainable embeddings, frozen Word2Vec, and trainable Word2Vec (primary). Random baseline must use the same vocabulary and architecture. This ablation isolates the value of pretrained representations; it is not the three-architecture comparison. Use fresh optimizer state and identical callbacks for each run. Where feasible repeat across seeds and report mean/std.

Record expectations BEFORE training using notebook `log_experiment`, including architecture, validation quality, number of parameters, .keras size, training time, and single-example inference latency using `predict_latency_ms` on the same hardware after warm-up. Record metrics of the restored checkpoint separately from per-metric historical maxima. Log embedding coverage and trainable parameter counts. Plot learning curves (`plot_history`) and a comparison graph (validation F1 vs latency or size). Select one final model based on validation F1/accuracy, loss, size and speed; justify the tradeoff. Use the best validation-loss checkpoint of each experiment; do not choose using test results.

Naive binary baseline: always predict the majority class from labeled training; report accuracy and macro F1 on validation. Target ~88–90% test accuracy as an aspirational project goal, not the original notebook's star MAE requirement. Suggested research question: does self-trained Word2Vec initialization improve BiLSTM generalization over random initialization? Compare validation results under controlled conditions.

Literature: use the notebook's dataset paper, Maas et al. (2011), *Learning Word Vectors for Sentiment Analysis*, https://ai.stanford.edu/~amaas/papers/wvSent_acl2011.pdf, and optionally Mikolov et al. (2013), *Distributed Representations of Words and Phrases and their Compositionality*, https://arxiv.org/abs/1310.4546. Read the papers before reporting specific results. Explain differences between their objectives and the current binary classifier; cite measured results with context, not invented numbers.

## 7. Final evaluation

After architecture, preprocessing and threshold are finalized, evaluate once on the official held-out test set. Report accuracy, precision, recall, binary F1, macro F1, ROC-AUC, binary cross-entropy, confusion matrix (labels 0 and 1), and per-class support. Compare with the majority baseline. Report accuracy/error rate by original star rating (1–4, 7–10), review length and OOV rate. This replaces star-rating MAE/RMSE and within-one-star accuracy; do not fabricate star predictions.

Read at least 10 misclassified reviews, prioritizing highest-confidence errors; discuss sarcasm, negation, mixed opinions and truncation/OOV. Write at least 20 independent movie reviews as required by the notebook, including ironic, mixed and neutral examples. Score accuracy on clearly labeled positive/negative examples separately; assess neutral examples qualitatively as out-of-scope cases. Keep these out of training. Document whether the research hypothesis is supported, limitations, and whether the adapted success target is reached.

## 8. Diagrams and deployment

Generate a diagram of each tested architecture and a detailed diagram of the selected model with shapes, activation functions and parameter counts, checked against `model.summary()`. Use notebook section 4.4 Mermaid helpers or Keras plotting. Include the final diagram in the web application's About the model section.

```mermaid
flowchart TD
  A[Raw English movie review] --> B[Exact tokenizer and normalization]
  B --> C[Lookup token IDs using preprocessing.json]
  C --> D{Enough known tokens?}
  D -- No --> E[Explain insufficient input]
  D -- Yes --> F[Head-tail truncation and right padding]
  F --> G[Float32 vector of 512 token IDs]
  G --> H[Exported sentiment model]
  H --> I[Positive score and threshold]
  I --> J[Sentiment or uncertain result]
```

### Python deployment (selected approach)

Use Flask with server-side TensorFlow/Keras inference. The browser sends raw review text to the Python backend; Python performs all preprocessing and inference. JavaScript is optional for UI interactions only. No TensorFlow.js runtime or JavaScript tokenizer is needed.

Save the final model as `model.keras` and export `saved_model/` with `final_model.export(...)`. Save `preprocessing.json`, the versioned Python tokenizer, and three held-out raw-text fixtures with encoded input and expected scores. Reload the Keras model with `compile=False` and verify prediction parity (absolute tolerance 1e-4) against the original model and SavedModel. Preserve the float32 fixed-shape input contract used during training.

The notebook separately lists the `export_for_web` archive (including TensorFlow.js JSON and BIN files) as a submission deliverable. Attempt that export separately if required; it is not a dependency of the Python application. If conversion fails or the instructor waives it, document the deviation and submit the Python deployment archive instead. Do not change the trained architecture or masking to accommodate an unused browser runtime.

Suggested application layout:

```text
app.py
inference.py
tokenizer.py
requirements.txt
artifacts/model.keras
artifacts/preprocessing.json
artifacts/golden_examples.json
templates/index.html
static/
```

Implement `app_logic(raw_input)` in `inference.py` using only the serialized model, preprocessing configuration and versioned tokenizer. Load the model and vocabulary once at application startup, not per request. Expose `GET /` for the interface and `POST /predict` accepting JSON with a `text` field and returning the sentiment, positive score, and uncertainty or invalid-input status. Validate input type and length, reject empty requests, and apply the same OOV checks, truncation and padding as training. Never fit preprocessing or load Word2Vec at inference time. Test the endpoint against the golden fixtures, including Unicode, HTML entities and punctuation. Pin the runtime dependencies to tested versions; deploy with a production WSGI server on a Python-capable host, not static-only hosting. Keep debug mode disabled in production.

UI: accept English review text and return negative/positive sentiment and model score. Reject empty/too-short or predominantly unknown input before prediction (starting rules: fewer than 5 known non-punctuation word tokens or over 50% unknown word tokens; validate on development data). Starting uncertainty band: 0.35–0.65; label as uncertain, not neutral, and ask for more context or manual selection. Outside this band show the predicted class; use score terminology unless calibrated. Tune these thresholds on validation and report coverage plus selective accuracy; the standard benchmark still uses 0.5 for all valid reviews. No promise of star-rating estimation. State English/movie-domain limitations and inability to recognize neutral sentiment reliably. Publish the app and source links, screenshots, architecture diagram and model/data/limitations information as required by section 6.

## 9. Deliverables and acceptance checklist

- [ ] Reused split manifests and documented effective class/split sizes; no held-out leakage.
- [ ] Exact tokenizer, golden fixtures, `embedding_matrix.npy`, `preprocessing.json` and input statistics.
- [ ] Verified initialized embeddings and trained primary BiLSTM checkpoint.
- [ ] Training script, pinned environment, history CSV, experiment table and learning curves.
- [ ] Three distinct architecture comparisons and Word2Vec initialization ablation.
- [ ] Final evaluation report, confusion matrix, rating-specific errors and 10 error examples.
- [ ] At least 20 independent review examples, neutral limitations and research question results.
- [ ] Literature comparison and diagrams for all models, final model and product data flow.
- [ ] Export artifacts, prediction parity checks and deployed Python app; document any notebook archive conversion blocker.
- [ ] CRISP-DM phase documentation, decision log, team contributions and AI-use disclosure in notebook; 15-minute presentation with live demo.

This specification is not an executed training run. Verify actual split counts, tokenizer implementation, artifact filenames, parameter summary and Python inference parity in your environment. The original notebook's MLP and star-rating requirements remain deviations requiring agreement; the primary architecture and binary target are the chosen project adaptation.
